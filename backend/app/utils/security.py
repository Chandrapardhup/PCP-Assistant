"""Security utilities: bcrypt hashing, JWT tokens, and input validation."""

import re
from datetime import datetime, timedelta, timezone
from functools import wraps
from typing import Any, Optional

import bcrypt
import jwt
from flask import g, jsonify, request, session

from app.config import Config

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def hash_password(pw: str) -> str:
    """Hash a plaintext password with bcrypt."""
    return bcrypt.hashpw(pw.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def check_password(pw: str, hashed: str) -> bool:
    """Verify a plaintext password against a bcrypt hash."""
    try:
        return bcrypt.checkpw(pw.encode("utf-8"), hashed.encode("utf-8"))
    except Exception:
        return False


def create_access_token(user_id: str, username: str, email: str) -> str:
    """Create a signed JWT access token."""
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "username": username,
        "email": email,
        "iat": now,
        "exp": now + timedelta(hours=Config.JWT_EXPIRY_HOURS),
    }
    return jwt.encode(payload, Config.JWT_SECRET, algorithm="HS256")


def decode_access_token(token: str) -> Optional[dict[str, Any]]:
    """Decode and validate a JWT access token."""
    try:
        return jwt.decode(token, Config.JWT_SECRET, algorithms=["HS256"])
    except jwt.PyJWTError:
        return None


def get_current_user() -> Optional[dict[str, str]]:
    """Extract authenticated user from Bearer token or session."""
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        token = auth_header[7:].strip()
        payload = decode_access_token(token)
        if payload:
            return {
                "user_id": payload["sub"],
                "username": payload.get("username", ""),
                "email": payload.get("email", ""),
            }
        return None

    if "user_id" in session:
        return {
            "user_id": session["user_id"],
            "username": session.get("username", ""),
            "email": session.get("email", ""),
        }
    return None


def login_required(f):
    """Require valid JWT or session authentication."""

    @wraps(f)
    def wrapper(*args, **kwargs):
        user = get_current_user()
        if not user:
            return jsonify({"success": False, "error": "Authentication required"}), 401
        g.current_user = user
        return f(*args, **kwargs)

    return wrapper


def validate_email(email: str) -> bool:
    return bool(email and EMAIL_REGEX.match(email))


def validate_username(username: str) -> Optional[str]:
    if not username or len(username) < 3:
        return "Username must be at least 3 characters"
    if len(username) > 50:
        return "Username must be at most 50 characters"
    return None


def validate_password(password: str) -> Optional[str]:
    if not password or len(password) < 6:
        return "Password must be at least 6 characters"
    if len(password) > 128:
        return "Password must be at most 128 characters"
    return None
