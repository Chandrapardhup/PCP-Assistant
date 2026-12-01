"""MongoDB connection management, index creation, and record validation."""

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from pymongo import MongoClient, ASCENDING, DESCENDING
from pymongo.database import Database
from pymongo.errors import PyMongoError

from app.config import Config

log = logging.getLogger("pcp.db")

_client: Optional[MongoClient] = None
_db: Optional[Database] = None


def get_db() -> Database:
    """Return the active MongoDB database instance."""
    global _client, _db
    if _db is not None:
        return _db
    _client = MongoClient(
        Config.MONGO_URI,
        serverSelectionTimeoutMS=5000,
        connectTimeoutMS=5000,
        retryWrites=True,
    )
    _db = _client[Config.MONGO_DB_NAME]
    return _db


def set_db(db: Database) -> None:
    """Override the database instance (used in tests)."""
    global _db
    _db = db


def init_db(db: Optional[Database] = None) -> None:
    """Create required MongoDB indexes."""
    target = db if db is not None else get_db()
    try:
        target.users.create_index([("email", ASCENDING)], unique=True, name="idx_users_email")
        target.users.create_index([("username", ASCENDING)], unique=True, name="idx_users_username")
        target.chats.create_index(
            [("user_id", ASCENDING), ("updated_at", DESCENDING)],
            name="idx_chats_user_updated",
        )
        target.messages.create_index(
            [("chat_id", ASCENDING), ("timestamp", ASCENDING)],
            name="idx_messages_chat_ts",
        )
        target.settings.create_index([("user_id", ASCENDING)], unique=True, name="idx_settings_user")
        log.info("MongoDB indexes ensured on database '%s'", target.name)
    except PyMongoError as exc:
        log.error("Failed to initialize MongoDB indexes: %s", exc)
        raise


def ping_db() -> bool:
    """Check MongoDB connectivity."""
    try:
        db = get_db()
        db.command("ping")
        return True
    except Exception as exc:
        log.warning("MongoDB ping failed: %s", exc)
        return False


def utc_now() -> datetime:
    """Return current UTC datetime."""
    return datetime.now(timezone.utc)


def validate_message_record(chat_id: str, role: str, content: str) -> dict[str, Any]:
    """Validate and build a message document."""
    if not chat_id or not isinstance(chat_id, str):
        raise ValueError("Invalid chat_id")
    if role not in ("system", "user", "assistant"):
        raise ValueError("Invalid message role")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Message content must be a non-empty string")
    return {
        "chat_id": chat_id,
        "role": role,
        "content": content,
        "timestamp": utc_now(),
    }


def default_settings_record(user_id: str) -> dict[str, Any]:
    """Return default settings document for a user."""
    return {
        "user_id": user_id,
        "theme": "dark",
        "ai_provider": "openrouter",
        "model": Config.DEFAULT_MODEL,
        "temperature": 0.7,
        "max_tokens": 2048,
        "system_prompt": "",
        "tts_voice": "",
        "tts_speed": 1.0,
    }
