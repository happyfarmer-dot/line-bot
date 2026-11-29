import logging
import os
import time
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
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
    ReplyMessageRequest,
    ShowLoadingAnimationRequest,
    TextMessage,
)
from linebot.v3.webhooks import (
    GroupSource,
    ImageMessageContent,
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
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "你是一個親切、專業且樂於助人的 LINE 官方帳號 AI 助理。請使用繁體中文回覆，語氣自然簡潔，適合在手機聊天室閱讀。",
)
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "10"))
GROUP_TRIGGER_PREFIX = os.getenv("GROUP_TRIGGER_PREFIX", "!ai").strip()
RATE_LIMIT_MAX_REQUESTS = int(os.getenv("RATE_LIMIT_MAX_REQUESTS", "10"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
FIRESTORE_COLLECTION = os.getenv("FIRESTORE_COLLECTION", "line_bot_sessions")

CLEAR_COMMANDS = {"/clear", "清除記憶", "忘記對話", "重設對話"}
LINE_MAX_TEXT_LENGTH = 5000

app = FastAPI(title="LINE Bot (Gemini AI)")


# --- Storage (Firestore with automatic in-memory fallback) ---
class SessionStorage:
    def __init__(self) -> None:
        self._db: firestore.Client | None = None
        self._firestore_unavailable = False
        self._memory_sessions: dict[str, list[dict[str, str]]] = {}
        self._memory_rate_limits: dict[str, list[float]] = {}

    def _get_db(self) -> firestore.Client | None:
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
        db = self._get_db()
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

        db = self._get_db()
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
        db = self._get_db()
        if db is not None:
            try:
                db.collection(FIRESTORE_COLLECTION).document(session_id).delete()
            except Exception:
                logger.warning("Firestore delete failed", exc_info=True)

    def check_and_record_rate_limit(self, user_id: str) -> bool:
        now = time.time()
        window_start = now - RATE_LIMIT_WINDOW_SECONDS
        db = self._get_db()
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


storage = SessionStorage()
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


def call_gemini(history: list[dict[str, str]], user_parts: list[types.Part]) -> str:
    if not gemini_client:
        return "尚未設定 GEMINI_API_KEY 環境變數，請先到 Cloud Run 設定。"
    contents: list[types.Content] = []
    for item in history:
        text = item.get("text", "")
        if text:
            contents.append(types.Content(role=item.get("role", "user"), parts=[types.Part.from_text(text=text)]))
    contents.append(types.Content(role="user", parts=user_parts))

    try:
        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
        )
        return (response.text or "").strip() or "抱歉，我暫時無法產生回覆，請換個方式問我試試看。"
    except Exception:
        logger.exception("Gemini API call failed")
        return "抱歉，AI 服務目前發生暫時性錯誤，請稍後再試。"


def get_session_and_user_id(source: Any) -> tuple[str, str, bool]:
    user_id = getattr(source, "user_id", None) or "unknown_user"
    if isinstance(source, GroupSource):
        return f"group_{source.group_id}", user_id, True
    if isinstance(source, RoomSource):
        return f"room_{source.room_id}", user_id, True
    if isinstance(source, UserSource):
        return f"user_{source.user_id}", user_id, False
    return f"other_{user_id}", user_id, False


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
        "env_configured": {
            "LINE_CHANNEL_ACCESS_TOKEN": bool(LINE_CHANNEL_ACCESS_TOKEN),
            "LINE_CHANNEL_SECRET": bool(LINE_CHANNEL_SECRET),
            "GEMINI_API_KEY": bool(GEMINI_API_KEY),
        },
    }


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
            if not isinstance(event, MessageEvent):
                continue

            session_id, user_id, is_group = get_session_and_user_id(event.source)

            if isinstance(event.message, TextMessageContent):
                handle_text_event(messaging_api, event, session_id, user_id, is_group)
            elif isinstance(event.message, ImageMessageContent):
                handle_image_event(messaging_api, blob_api, event, session_id, user_id, is_group)

    return {"status": "ok"}


def handle_text_event(
    api: MessagingApi, event: MessageEvent, session_id: str, user_id: str, is_group: bool
) -> None:
    if is_group:
        prompt = extract_group_prompt(event.message)
        if prompt is None:
            return
        if not prompt:
            reply_text(api, event.reply_token, "請問有什麼我可以幫你的？請在 @我 或前綴後面輸入問題喔！")
            return
    else:
        prompt = event.message.text.strip()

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
    ai_reply = call_gemini(history, [types.Part.from_text(text=prompt)])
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
