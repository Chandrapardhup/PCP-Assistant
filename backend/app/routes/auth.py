"""Authentication and user account routes."""

import logging
import uuid
import requests
from flask import Blueprint, g, jsonify, request, session

from app.config import Config
from app.db import default_settings_record, get_db, utc_now
from app.utils.security import (
    check_password,
    create_access_token,
    hash_password,
    login_required,
    validate_email,
    validate_password,
    validate_username,
)

log = logging.getLogger("pcp.auth")
auth_bp = Blueprint("auth", __name__)


@auth_bp.route("/register", methods=["POST"])
@auth_bp.route("/api/auth/register", methods=["POST"])
def register_api():
    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = (data.get("password") or "").strip()

    if not all([username, email, password]):
        return jsonify({"success": False, "error": "All fields are required"}), 400
    if not validate_email(email):
        return jsonify({"success": False, "error": "Invalid email address"}), 400
    if err := validate_username(username):
        return jsonify({"success": False, "error": err}), 400
    if err := validate_password(password):
        return jsonify({"success": False, "error": err}), 400

    db = get_db()
    if db.users.find_one({"email": email}):
        return jsonify({"success": False, "error": "Email already registered"}), 400
    if db.users.find_one({"username": username}):
        return jsonify({"success": False, "error": "Username already taken"}), 400

    user_id = uuid.uuid4().hex
    pw_hash = hash_password(password)
    db.users.insert_one({
        "id": user_id,
        "username": username,
        "email": email,
        "password_hash": pw_hash,
        "avatar_url": "",
        "google_id": "",
        "created_at": utc_now(),
    })
    db.settings.insert_one(default_settings_record(user_id))

    token = create_access_token(user_id, username, email)
    session["user_id"] = user_id
    session["username"] = username
    session["email"] = email
    session.permanent = True

    log.info("User registered: %s", user_id)
    return jsonify({
        "success": True,
        "token": token,
        "user": {"id": user_id, "username": username, "email": email},
    }), 201


@auth_bp.route("/login", methods=["POST"])
@auth_bp.route("/api/auth/login", methods=["POST"])
def login_api():
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    password = (data.get("password") or "").strip()
    remember = bool(data.get("remember_me", False))

    if not email or not password:
        return jsonify({"success": False, "error": "Email and password are required"}), 400

    db = get_db()
    user = db.users.find_one({"email": email})
    if not user or not check_password(password, user.get("password_hash", "")):
        return jsonify({"success": False, "error": "Invalid email or password"}), 401

    token = create_access_token(user["id"], user["username"], user["email"])
    session["user_id"] = user["id"]
    session["username"] = user["username"]
    session["email"] = user["email"]
    session.permanent = remember

    return jsonify({
        "success": True,
        "token": token,
        "user": {
            "id": user["id"],
            "username": user["username"],
            "email": user["email"],
        },
    })


@auth_bp.route("/logout", methods=["GET", "POST"])
@auth_bp.route("/api/auth/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"success": True})


@auth_bp.route("/auth/google", methods=["POST"])
@auth_bp.route("/api/auth/google", methods=["POST"])
def google_auth():
    if not Config.GOOGLE_CLIENT_ID:
        return jsonify({"success": False, "error": "Google login not configured"}), 400

    token = (request.get_json(silent=True) or {}).get("credential", "")
    if not token:
        return jsonify({"success": False, "error": "Missing credential"}), 400

    try:
        resp = requests.get(
            f"https://oauth2.googleapis.com/tokeninfo?id_token={token}",
            timeout=10,
        )
        if resp.status_code != 200:
            return jsonify({"success": False, "error": "Invalid Google token"}), 401
        info = resp.json()
    except Exception as exc:
        log.error("Google OAuth verification failed: %s", exc)
        return jsonify({"success": False, "error": "Google verification failed"}), 500

    email = (info.get("email") or "").lower()
    name = info.get("name") or email.split("@")[0]
    google_id = info.get("sub", "")
    if not email:
        return jsonify({"success": False, "error": "No email in Google token"}), 400

    db = get_db()
    user = db.users.find_one({"email": email})
    if user:
        user_id = user["id"]
        name = user["username"]
    else:
        user_id = uuid.uuid4().hex
        db.users.insert_one({
            "id": user_id,
            "username": name,
            "email": email,
            "password_hash": "google-oauth",
            "avatar_url": "",
            "google_id": google_id,
            "created_at": utc_now(),
        })
        db.settings.insert_one(default_settings_record(user_id))

    jwt_token = create_access_token(user_id, name, email)
    session["user_id"] = user_id
    session["username"] = name
    session["email"] = email
    session.permanent = True

    return jsonify({
        "success": True,
        "token": jwt_token,
        "user": {"id": user_id, "username": name, "email": email},
    })


@auth_bp.route("/api/user", methods=["GET"])
@login_required
def api_user_info():
    return jsonify({
        "id": g.current_user["user_id"],
        "username": g.current_user["username"],
        "email": g.current_user["email"],
    })


@auth_bp.route("/api/account", methods=["DELETE"])
@login_required
def api_delete_account():
    user_id = g.current_user["user_id"]
    db = get_db()
    user_chats = list(db.chats.find({"user_id": user_id}, {"id": 1}))
    chat_ids = [c["id"] for c in user_chats]
    if chat_ids:
        db.messages.delete_many({"chat_id": {"$in": chat_ids}})
    db.chats.delete_many({"user_id": user_id})
    db.settings.delete_many({"user_id": user_id})
    db.users.delete_one({"id": user_id})
    session.clear()
    return jsonify({"ok": True})
