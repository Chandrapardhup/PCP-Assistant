"""User settings routes."""

from flask import Blueprint, g, jsonify, request

from app.db import default_settings_record, get_db
from app.utils.security import login_required

settings_bp = Blueprint("settings", __name__)

ALLOWED_SETTINGS = {
    "theme",
    "ai_provider",
    "model",
    "temperature",
    "max_tokens",
    "system_prompt",
    "tts_voice",
    "tts_speed",
}


@settings_bp.route("/api/settings", methods=["GET"])
@login_required
def api_get_settings():
    user_id = g.current_user["user_id"]
    db = get_db()
    row = db.settings.find_one({"user_id": user_id}, {"_id": 0})
    if not row:
        row = default_settings_record(user_id)
        db.settings.insert_one(dict(row))
    return jsonify(row)


@settings_bp.route("/api/settings", methods=["PUT"])
@login_required
def api_update_settings():
    user_id = g.current_user["user_id"]
    data = request.get_json(silent=True) or {}
    updates = {k: v for k, v in data.items() if k in ALLOWED_SETTINGS}
    if not updates:
        return jsonify({"ok": True})

    db = get_db()
    db.settings.update_one(
        {"user_id": user_id},
        {"$set": updates, "$setOnInsert": {"user_id": user_id}},
        upsert=True,
    )
    return jsonify({"ok": True})
