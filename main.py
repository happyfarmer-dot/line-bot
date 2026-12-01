import logging
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query, Request
from google import genai
from google.cloud import firestore
from google.genai import types
from linebot.v3 import WebhookParser
from linebot.v3.exceptions import InvalidSignatureError
from linebot.v3.messaging import (
    ApiClient,
    Configuration,
    MessagingApi,
    MessagingApiBlob,
    PushMessageRequest,
    ReplyMessageRequest,
    ShowLoadingAnimationRequest,
    TextMessage,
)
from linebot.v3.webhooks import (
    GroupSource,
    ImageMessageContent,
    JoinEvent,
    MessageEvent,
    RoomSource,
    TextMessageContent,
    UserSource,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Environment Variables ---
LINE_CHANNEL_ACCESS_TOKEN = os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
LINE_CHANNEL_SECRET = os.getenv("LINE_CHANNEL_SECRET", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.0-flash").strip()
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    (
        "你是一個親切、專業且樂於助人的 LINE 官方帳號 AI 助理。"
        "請使用繁體中文回覆，語氣自然簡潔，適合在手機聊天室閱讀。"
        "請避免使用 Markdown 語法（如 **粗體**、$數學符號$、### 標題），改用純文字、換行或項目符號呈現。"
        "當使用者要求設定、查詢或刪除定時排程訊息時，請主動呼叫對應的排程工具完成任務。"
        "當使用者要求彙整、整理或查詢某個群組的歷史訊息或回報資料時，請主動呼叫 get_group_messages 工具讀取群組紀錄後再整理回覆。"
    ),
)
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "10"))
GROUP_TRIGGER_PREFIX = os.getenv("GROUP_TRIGGER_PREFIX", "!ai").strip()
RATE_LIMIT_MAX_REQUESTS = int(os.getenv("RATE_LIMIT_MAX_REQUESTS", "10"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
FIRESTORE_COLLECTION = os.getenv("FIRESTORE_COLLECTION", "line_bot_sessions")
CRON_SECRET = os.getenv("CRON_SECRET", "").strip()
ADMIN_USER_IDS = {
    uid.strip() for uid in os.getenv("ADMIN_USER_IDS", "").split(",") if uid.strip()
}

TAIPEI_TZ = timezone(timedelta(hours=8))
CLEAR_COMMANDS = {"/clear", "清除記憶", "忘記對話", "重設對話"}
MYID_COMMANDS = {"/myid", "我的id", "我的ID"}
LINE_MAX_TEXT_LENGTH = 5000

app = FastAPI(title="LINE Bot (Gemini AI + Scheduler)")


# --- Storage (Firestore with automatic in-memory fallback) ---
class SessionStorage:
    def __init__(self) -> None:
        self._db: firestore.Client | None = None
        self._firestore_unavailable = False
        self._memory_sessions: dict[str, list[dict[str, str]]] = {}
        self._memory_rate_limits: dict[str, list[float]] = {}

    def get_db(self) -> firestore.Client | None:
        if self._firestore_unavailable:
            return None
        if self._db is None:
            try:
                self._db = firestore.Client()
            except Exception:
                logger.warning("Firestore unavailable; falling back to in-memory storage", exc_info=True)
                self._firestore_unavailable = True
                return None
        return self._db

    def get_history(self, session_id: str) -> list[dict[str, str]]:
        db = self.get_db()
        if db is None:
            return list(self._memory_sessions.get(session_id, []))
        try:
            doc = db.collection(FIRESTORE_COLLECTION).document(session_id).get()
            if not doc.exists:
                return []
            return (doc.to_dict() or {}).get("messages", [])
        except Exception:
            logger.warning("Firestore read failed; using in-memory fallback", exc_info=True)
            self._firestore_unavailable = True
            return list(self._memory_sessions.get(session_id, []))

    def append_turn(self, session_id: str, user_text: str, model_text: str) -> None:
        max_messages = MAX_HISTORY_TURNS * 2
        history = self.get_history(session_id)
        history.append({"role": "user", "text": user_text})
        history.append({"role": "model", "text": model_text})
        if len(history) > max_messages:
            history = history[-max_messages:]

        db = self.get_db()
        if db is None:
            self._memory_sessions[session_id] = history
            return
        try:
            db.collection(FIRESTORE_COLLECTION).document(session_id).set(
                {"messages": history, "updated_at": firestore.SERVER_TIMESTAMP},
                merge=True,
            )
        except Exception:
            logger.warning("Firestore write failed; using in-memory fallback", exc_info=True)
            self._firestore_unavailable = True
            self._memory_sessions[session_id] = history

    def clear_history(self, session_id: str) -> None:
        self._memory_sessions.pop(session_id, None)
        db = self.get_db()
        if db is not None:
            try:
                db.collection(FIRESTORE_COLLECTION).document(session_id).delete()
            except Exception:
                logger.warning("Firestore delete failed", exc_info=True)

    def check_and_record_rate_limit(self, user_id: str) -> bool:
        now = time.time()
        window_start = now - RATE_LIMIT_WINDOW_SECONDS
        db = self.get_db()
        if db is None:
            timestamps = [t for t in self._memory_rate_limits.get(user_id, []) if t > window_start]
            if len(timestamps) >= RATE_LIMIT_MAX_REQUESTS:
                self._memory_rate_limits[user_id] = timestamps
                return False
            timestamps.append(now)
            self._memory_rate_limits[user_id] = timestamps
            return True

        try:
            doc_ref = db.collection(f"{FIRESTORE_COLLECTION}_ratelimit").document(user_id)
            doc = doc_ref.get()
            timestamps = []
            if doc.exists:
                timestamps = [t for t in (doc.to_dict() or {}).get("timestamps", []) if t > window_start]
            if len(timestamps) >= RATE_LIMIT_MAX_REQUESTS:
                doc_ref.set({"timestamps": timestamps, "updated_at": firestore.SERVER_TIMESTAMP})
                return False
            timestamps.append(now)
            doc_ref.set({"timestamps": timestamps, "updated_at": firestore.SERVER_TIMESTAMP})
            return True
        except Exception:
            logger.warning("Firestore rate-limit check failed; allowing request", exc_info=True)
            return True

    # --- Group Registry ---
    def save_group(self, group_id: str, group_name: str) -> None:
        db = self.get_db()
        if db is None:
            return
        try:
            db.collection("line_bot_groups").document(group_id).set(
                {
                    "group_id": group_id,
                    "group_name": group_name,
                    "updated_at": firestore.SERVER_TIMESTAMP,
                },
                merge=True,
            )
        except Exception:
            logger.warning("Failed to save group info", exc_info=True)

    def find_group_by_name(self, name: str) -> dict[str, str] | None:
        db = self.get_db()
        if db is None:
            return None
        try:
            docs = db.collection("line_bot_groups").stream()
            target = name.strip().lower()
            for doc in docs:
                data = doc.to_dict() or {}
                gname = str(data.get("group_name", ""))
                if gname.strip().lower() == target or target in gname.strip().lower():
                    return {"group_id": data.get("group_id", doc.id), "group_name": gname}
        except Exception:
            logger.warning("Failed to query groups", exc_info=True)
        return None

    def list_groups(self) -> list[dict[str, str]]:
        db = self.get_db()
        if db is None:
            return []
        try:
            return [
                {
                    "group_id": (doc.to_dict() or {}).get("group_id", doc.id),
                    "group_name": (doc.to_dict() or {}).get("group_name", ""),
                }
                for doc in db.collection("line_bot_groups").stream()
            ]
        except Exception:
            return []

    # --- Schedules ---
    def add_schedule(self, schedule: dict[str, Any]) -> str:
        db = self.get_db()
        if db is None:
            raise RuntimeError("尚未建立 Firestore 資料庫，請先在 Google Cloud Console 建立 Firestore (Native mode)。")
        schedule_id = uuid.uuid4().hex[:8]
        schedule["id"] = schedule_id
        schedule["created_at"] = firestore.SERVER_TIMESTAMP
        schedule["last_sent_key"] = ""
        db.collection("line_bot_schedules").document(schedule_id).set(schedule)
        return schedule_id

    def list_schedules(self) -> list[dict[str, Any]]:
        db = self.get_db()
        if db is None:
            return []
        try:
            items: list[dict[str, Any]] = []
            for doc in db.collection("line_bot_schedules").stream():
                data = doc.to_dict() or {}
                data["id"] = doc.id
                data.pop("created_at", None)
                items.append(data)
            return items
        except Exception:
            logger.warning("Failed to list schedules", exc_info=True)
            return []

    def delete_schedule(self, schedule_id: str) -> bool:
        db = self.get_db()
        if db is None:
            return False
        doc_ref = db.collection("line_bot_schedules").document(schedule_id.strip())
        if not doc_ref.get().exists:
            return False
        doc_ref.delete()
        return True

    def mark_schedule_sent(self, schedule_id: str, sent_key: str, delete_after: bool = False) -> None:
        db = self.get_db()
        if db is None:
            return
        doc_ref = db.collection("line_bot_schedules").document(schedule_id)
        if delete_after:
            doc_ref.delete()
        else:
            doc_ref.set({"last_sent_key": sent_key}, merge=True)

    # --- Group Message Logs ---
    def log_group_message(self, group_id: str, sender_name: str, text: str) -> None:
        db = self.get_db()
        if db is None:
            return
        try:
            now = datetime.now(TAIPEI_TZ)
            db.collection("line_bot_groups").document(group_id).collection("messages").add(
                {
                    "sender": sender_name,
                    "text": text[:2000],
                    "time": now.strftime("%Y-%m-%d %H:%M"),
                    "ts": now.timestamp(),
                }
            )
        except Exception:
            logger.warning("Failed to log group message", exc_info=True)

    def get_group_messages(self, group_id: str, days: int = 7, limit: int = 200) -> list[dict[str, str]]:
        db = self.get_db()
        if db is None:
            return []
        try:
            cutoff = (datetime.now(TAIPEI_TZ) - timedelta(days=max(1, min(days, 60)))).timestamp()
            docs = (
                db.collection("line_bot_groups")
                .document(group_id)
                .collection("messages")
                .where("ts", ">=", cutoff)
                .order_by("ts")
                .limit(limit)
                .stream()
            )
            results: list[dict[str, str]] = []
            for doc in docs:
                d = doc.to_dict() or {}
                results.append(
                    {
                        "time": str(d.get("time", "")),
                        "sender": str(d.get("sender", "未知成員")),
                        "text": str(d.get("text", "")),
                    }
                )
            return results
        except Exception:
            logger.warning("Failed to query group messages", exc_info=True)
            return []


storage = SessionStorage()
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


def build_schedule_tools(current_target_id: str, current_target_name: str) -> list[Any]:
    """Creates Gemini callable tools bound to the current chat context."""

    def create_schedule(
        message: str,
        schedule_type: str,
        hour: int,
        minute: int,
        target_group_name: str,
        day_of_month: int,
        day_of_week: int,
        run_date: str,
    ) -> dict[str, Any]:
        """建立一個定時推播排程。

        Args:
            message: 到點時要發送的完整訊息內容。
            schedule_type: 排程頻率，必須是 'monthly'（每月）、'weekly'（每週）、'daily'（每天）或 'once'（單次）。
            hour: 發送的小時（24小時制，0-23，台灣時間）。
            minute: 發送的分鐘（0-59，若整點請填 0）。
            target_group_name: 目標群組名稱（例如「水啦」）。若要發送到目前聊天室請填 ""。
            day_of_month: 當 schedule_type 為 'monthly' 時表示每月幾號（1-31），其他類型請填 1。
            day_of_week: 當 schedule_type 為 'weekly' 時表示星期幾（1=星期一..7=星期日），其他類型請填 1。
            run_date: 當 schedule_type 為 'once' 時填 YYYY-MM-DD（例如 2026-12-01），其他類型請填 ""。
        """
        target_id = current_target_id
        target_label = current_target_name

        if target_group_name.strip():
            group = storage.find_group_by_name(target_group_name)
            if not group:
                known = [g["group_name"] for g in storage.list_groups() if g.get("group_name")]
                return {
                    "ok": False,
                    "error": f"找不到名為「{target_group_name}」的群組。請先將機器人邀請進該群組並在群組內隨便傳一句話讓機器人記住它。",
                    "known_groups": known,
                }
            target_id = group["group_id"]
            target_label = group["group_name"]

        try:
            schedule_id = storage.add_schedule(
                {
                    "target_id": target_id,
                    "target_name": target_label,
                    "schedule_type": schedule_type,
                    "hour": int(hour),
                    "minute": int(minute),
                    "day_of_month": int(day_of_month),
                    "day_of_week": int(day_of_week),
                    "run_date": run_date.strip(),
                    "message": message,
                }
            )
            return {
                "ok": True,
                "schedule_id": schedule_id,
                "target_name": target_label,
                "schedule_type": schedule_type,
                "time": f"{int(hour):02d}:{int(minute):02d}",
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def list_schedules() -> dict[str, Any]:
        """查詢目前所有已設定的定時排程清單。"""
        return {"ok": True, "schedules": storage.list_schedules()}

    def delete_schedule(schedule_id: str) -> dict[str, Any]:
        """依照排程 ID 刪除指定的定時排程。"""
        deleted = storage.delete_schedule(schedule_id)
        if deleted:
            return {"ok": True, "deleted_id": schedule_id}
        return {"ok": False, "error": f"找不到排程 ID：{schedule_id}"}

    def get_group_messages(target_group_name: str, days: int) -> dict[str, Any]:
        """讀取指定群組最近幾天的對話紀錄，以便進行彙整或統計。

        Args:
            target_group_name: 群組名稱（例如「水啦」）。若要查詢目前所在的群組請填 ""。
            days: 要查詢最近幾天的訊息（例如今天填 1、這週填 7、這個月填 31）。
        """
        target_id = current_target_id
        target_label = current_target_name

        if target_group_name.strip():
            group = storage.find_group_by_name(target_group_name)
            if not group:
                known = [g["group_name"] for g in storage.list_groups() if g.get("group_name")]
                return {
                    "ok": False,
                    "error": f"找不到名為「{target_group_name}」的群組。",
                    "known_groups": known,
                }
            target_id = group["group_id"]
            target_label = group["group_name"]

        msgs = storage.get_group_messages(target_id, days=int(days))
        return {
            "ok": True,
            "group_name": target_label,
            "days": int(days),
            "count": len(msgs),
            "messages": msgs,
        }

    return [create_schedule, list_schedules, delete_schedule, get_group_messages]


def call_gemini(
    history: list[dict[str, str]],
    user_parts: list[types.Part],
    tools: list[Any] | None = None,
) -> str:
    if not gemini_client:
        return "尚未設定 GEMINI_API_KEY 環境變數，請先到 Cloud Run 設定。"

    now_tw = datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M (星期%w)")
    system_instruction = f"{SYSTEM_PROMPT}\n目前台灣時間：{now_tw}。"

    contents: list[types.Content] = []
    for item in history:
        text = item.get("text", "")
        if text:
            contents.append(types.Content(role=item.get("role", "user"), parts=[types.Part.from_text(text=text)]))
    contents.append(types.Content(role="user", parts=user_parts))

    try:
        config_kwargs: dict[str, Any] = {"system_instruction": system_instruction}
        if tools:
            config_kwargs["tools"] = tools
        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        return (response.text or "").strip() or "抱歉，我暫時無法產生回覆，請換個方式問我試試看。"
    except Exception:
        logger.exception("Gemini API call failed")
        return "抱歉，AI 服務目前發生暫時性錯誤，請稍後再試。"


def get_session_and_target(source: Any) -> tuple[str, str, str, bool]:
    """Returns (session_id, user_id, target_id, is_group)."""
    user_id = getattr(source, "user_id", None) or "unknown_user"
    if isinstance(source, GroupSource):
        return f"group_{source.group_id}", user_id, source.group_id, True
    if isinstance(source, RoomSource):
        return f"room_{source.room_id}", user_id, source.room_id, True
    if isinstance(source, UserSource):
        return f"user_{source.user_id}", user_id, source.user_id, False
    return f"other_{user_id}", user_id, user_id, False


def record_group_if_needed(api: MessagingApi, source: Any) -> str:
    """Fetches and caches group name in Firestore so users can schedule by group name."""
    if isinstance(source, GroupSource):
        try:
            summary = api.get_group_summary(source.group_id)
            group_name = summary.group_name or source.group_id
            storage.save_group(source.group_id, group_name)
            return group_name
        except Exception:
            logger.debug("Could not fetch group summary", exc_info=True)
            return source.group_id
    return "此聊天室"


def extract_group_prompt(message: TextMessageContent) -> str | None:
    text = message.text.strip()
    mention = getattr(message, "mention", None)
    if mention and getattr(mention, "mentionees", None):
        self_mentions = [m for m in mention.mentionees if getattr(m, "is_self", False)]
        if self_mentions:
            cleaned = message.text
            for m in sorted(self_mentions, key=lambda item: item.index, reverse=True):
                cleaned = cleaned[: m.index] + cleaned[m.index + m.length :]
            return cleaned.strip()

    if GROUP_TRIGGER_PREFIX and text.lower().startswith(GROUP_TRIGGER_PREFIX.lower()):
        return text[len(GROUP_TRIGGER_PREFIX) :].strip()
    return None


def reply_text(api: MessagingApi, reply_token: str, text: str) -> None:
    chunks: list[str] = []
    remaining = text
    while remaining and len(chunks) < 5:
        chunks.append(remaining[:LINE_MAX_TEXT_LENGTH])
        remaining = remaining[LINE_MAX_TEXT_LENGTH:]
    api.reply_message(ReplyMessageRequest(reply_token=reply_token, messages=[TextMessage(text=c) for c in chunks]))


@app.get("/")
@app.get("/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": GEMINI_MODEL,
        "firestore_ready": storage.get_db() is not None,
        "env_configured": {
            "LINE_CHANNEL_ACCESS_TOKEN": bool(LINE_CHANNEL_ACCESS_TOKEN),
            "LINE_CHANNEL_SECRET": bool(LINE_CHANNEL_SECRET),
            "GEMINI_API_KEY": bool(GEMINI_API_KEY),
        },
    }


@app.api_route("/cron/check", methods=["GET", "POST"])
def run_scheduled_checks(
    secret: str = Query(default=""),
    x_cron_secret: str | None = Header(default=None),
) -> dict[str, Any]:
    """Called periodically by Google Cloud Scheduler to dispatch due LINE push messages."""
    if CRON_SECRET and secret != CRON_SECRET and x_cron_secret != CRON_SECRET:
        raise HTTPException(status_code=403, detail="Invalid cron secret")
    if not LINE_CHANNEL_ACCESS_TOKEN:
        raise HTTPException(status_code=500, detail="LINE_CHANNEL_ACCESS_TOKEN not configured")

    now = datetime.now(TAIPEI_TZ)
    schedules = storage.list_schedules()
    sent_ids: list[str] = []

    line_config = Configuration(access_token=LINE_CHANNEL_ACCESS_TOKEN)
    with ApiClient(line_config) as api_client:
        messaging_api = MessagingApi(api_client)

        for item in schedules:
            stype = item.get("schedule_type", "")
            hour = int(item.get("hour", 0))
            minute = int(item.get("minute", 0))
            if now.hour != hour or now.minute < minute or now.minute > minute + 9:
                continue

            should_send = False
            sent_key = now.strftime("%Y-%m-%d-%H")
            delete_after = False

            if stype == "daily":
                should_send = True
            elif stype == "weekly":
                # Python isoweekday: Monday=1 .. Sunday=7
                if now.isoweekday() == int(item.get("day_of_week", 1)):
                    should_send = True
            elif stype == "monthly":
                if now.day == int(item.get("day_of_month", 1)):
                    should_send = True
            elif stype == "once":
                if now.strftime("%Y-%m-%d") == str(item.get("run_date", "")):
                    should_send = True
                    delete_after = True

            if not should_send or item.get("last_sent_key") == sent_key:
                continue

            target_id = item.get("target_id", "")
            msg_text = item.get("message", "")
            if not target_id or not msg_text:
                continue

            try:
                messaging_api.push_message(
                    PushMessageRequest(to=target_id, messages=[TextMessage(text=msg_text[:LINE_MAX_TEXT_LENGTH])])
                )
                storage.mark_schedule_sent(item["id"], sent_key, delete_after=delete_after)
                sent_ids.append(item["id"])
            except Exception:
                logger.exception("Failed to push scheduled message %s", item.get("id"))

    return {"status": "ok", "checked": len(schedules), "sent": sent_ids, "taipei_time": now.isoformat()}


@app.post("/webhook")
async def line_webhook(
    request: Request,
    x_line_signature: str | None = Header(default=None),
) -> dict[str, str]:
    if not LINE_CHANNEL_ACCESS_TOKEN or not LINE_CHANNEL_SECRET:
        raise HTTPException(status_code=500, detail="LINE credentials not configured")
    if not x_line_signature:
        raise HTTPException(status_code=400, detail="Missing X-Line-Signature header")

    parser = WebhookParser(LINE_CHANNEL_SECRET)
    body = (await request.body()).decode("utf-8")
    try:
        events = parser.parse(body, x_line_signature)
    except InvalidSignatureError:
        raise HTTPException(status_code=400, detail="Invalid signature")

    line_config = Configuration(access_token=LINE_CHANNEL_ACCESS_TOKEN)
    with ApiClient(line_config) as api_client:
        messaging_api = MessagingApi(api_client)
        blob_api = MessagingApiBlob(api_client)

        for event in events:
            if isinstance(event, JoinEvent):
                record_group_if_needed(messaging_api, event.source)
                continue

            if not isinstance(event, MessageEvent):
                continue

            session_id, user_id, target_id, is_group = get_session_and_target(event.source)
            target_name = record_group_if_needed(messaging_api, event.source) if is_group else "私訊"

            if isinstance(event.message, TextMessageContent):
                handle_text_event(messaging_api, event, session_id, user_id, target_id, target_name, is_group)
            elif isinstance(event.message, ImageMessageContent):
                handle_image_event(messaging_api, blob_api, event, session_id, user_id, is_group)

    return {"status": "ok"}


_member_name_cache: dict[tuple[str, str], str] = {}


def get_group_sender_name(api: MessagingApi, group_id: str, user_id: str) -> str:
    if not user_id or user_id == "unknown_user":
        return "群組成員"
    cache_key = (group_id, user_id)
    if cache_key in _member_name_cache:
        return _member_name_cache[cache_key]
    try:
        profile = api.get_group_member_profile(group_id, user_id)
        name = profile.display_name or "群組成員"
        _member_name_cache[cache_key] = name
        return name
    except Exception:
        return "群組成員"


def handle_text_event(
    api: MessagingApi,
    event: MessageEvent,
    session_id: str,
    user_id: str,
    target_id: str,
    target_name: str,
    is_group: bool,
) -> None:
    if is_group:
        # Silently log every group text message for future AI summaries
        sender_name = get_group_sender_name(api, target_id, user_id)
        storage.log_group_message(target_id, sender_name, event.message.text)

        prompt = extract_group_prompt(event.message)
        if prompt is None:
            return
        if not prompt:
            reply_text(api, event.reply_token, "請問有什麼我可以幫你的？請在 @我 或前綴後面輸入問題喔！")
            return
    else:
        prompt = event.message.text.strip()

    if prompt.lower() in MYID_COMMANDS or prompt in MYID_COMMANDS:
        reply_text(api, event.reply_token, f"你的 LINE User ID 是：\n{user_id}")
        return

    if prompt.lower() in CLEAR_COMMANDS or prompt in CLEAR_COMMANDS:
        storage.clear_history(session_id)
        reply_text(api, event.reply_token, "已清除目前的對話記憶，我們可以重新開始聊！")
        return

    if not storage.check_and_record_rate_limit(user_id):
        reply_text(api, event.reply_token, "你的提問速度太快囉，請稍等一下再試！")
        return

    if not is_group and user_id != "unknown_user":
        try:
            api.show_loading_animation(ShowLoadingAnimationRequest(chat_id=user_id, loading_seconds=20))
        except Exception:
            pass

    history = storage.get_history(session_id)
    is_admin = (not ADMIN_USER_IDS) or (user_id in ADMIN_USER_IDS)
    tools = build_schedule_tools(current_target_id=target_id, current_target_name=target_name) if is_admin else None
    ai_reply = call_gemini(history, [types.Part.from_text(text=prompt)], tools=tools)
    storage.append_turn(session_id, user_text=prompt, model_text=ai_reply)
    reply_text(api, event.reply_token, ai_reply)


def handle_image_event(
    api: MessagingApi,
    blob_api: MessagingApiBlob,
    event: MessageEvent,
    session_id: str,
    user_id: str,
    is_group: bool,
) -> None:
    if is_group:
        return

    if not storage.check_and_record_rate_limit(user_id):
        reply_text(api, event.reply_token, "你的提問速度太快囉，請稍等一下再試！")
        return

    if user_id != "unknown_user":
        try:
            api.show_loading_animation(ShowLoadingAnimationRequest(chat_id=user_id, loading_seconds=30))
        except Exception:
            pass

    try:
        image_bytes = blob_api.get_message_content(message_id=event.message.id)
    except Exception:
        logger.exception("Failed to download image from LINE")
        reply_text(api, event.reply_token, "抱歉，無法讀取這張圖片，請再傳一次試試看。")
        return

    history = storage.get_history(session_id)
    ai_reply = call_gemini(
        history,
        [
            types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
            types.Part.from_text(text="請描述並分析這張圖片的內容，若有文字或問題也請一併協助解答。"),
        ],
    )
    storage.append_turn(session_id, user_text="[使用者傳送了一張圖片]", model_text=ai_reply)
    reply_text(api, event.reply_token, ai_reply)
