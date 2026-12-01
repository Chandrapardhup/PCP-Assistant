"""Chat management and AI streaming routes."""

import json
import uuid
from flask import Blueprint, Response, g, jsonify, request, stream_with_context

from app.config import DEFAULT_SYSTEM_PROMPT
from app.db import default_settings_record, get_db, utc_now, validate_message_record
from app.services.ai_service import get_provider
from app.utils.security import login_required

chat_bp = Blueprint("chat", __name__)


def _serialize_chat(chat: dict) -> dict:
    return {
        "id": chat["id"],
        "title": chat.get("title", "New Chat"),
        "created_at": chat["created_at"].isoformat() if hasattr(chat.get("created_at"), "isoformat") else str(chat.get("created_at", "")),
        "updated_at": chat["updated_at"].isoformat() if hasattr(chat.get("updated_at"), "isoformat") else str(chat.get("updated_at", "")),
    }


def _serialize_message(msg: dict) -> dict:
    return {
        "role": msg["role"],
        "content": msg["content"],
        "timestamp": msg["timestamp"].isoformat() if hasattr(msg.get("timestamp"), "isoformat") else str(msg.get("timestamp", "")),
    }


def _get_user_settings(db, user_id: str) -> dict:
    settings = db.settings.find_one({"user_id": user_id}, {"_id": 0})
    if not settings:
        settings = default_settings_record(user_id)
        db.settings.insert_one(dict(settings))
    return settings


def _stream_ai_response(db, chat_id: str, settings: dict, history: list[dict]):
    sys_prompt = settings.get("system_prompt") or DEFAULT_SYSTEM_PROMPT
    api_messages = [{"role": "system", "content": sys_prompt}] + [
        {"role": m["role"], "content": m["content"]} for m in history[-20:]
    ]
    provider = get_provider()

    def generate():
        full_response = ""
        for chunk in provider.chat_stream(
            api_messages,
            model=settings.get("model", ""),
            temperature=float(settings.get("temperature", 0.7)),
            max_tokens=int(settings.get("max_tokens", 2048)),
        ):
            full_response += chunk
            yield f"data: {json.dumps({'content': chunk})}\n\n"

        if full_response:
            db.messages.insert_one(validate_message_record(chat_id, "assistant", full_response))
            db.chats.update_one({"id": chat_id}, {"$set": {"updated_at": utc_now()}})
        yield f"data: {json.dumps({'done': True})}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream")


@chat_bp.route("/api/chat/new", methods=["POST"])
@login_required
def api_new_chat():
    user_id = g.current_user["user_id"]
    data = request.get_json(silent=True) or {}
    title = (data.get("title") or "New Chat").strip()[:100] or "New Chat"
    chat_id = uuid.uuid4().hex
    now = utc_now()
    db = get_db()
    db.chats.insert_one({
        "id": chat_id,
        "user_id": user_id,
        "title": title,
        "created_at": now,
        "updated_at": now,
    })
    return jsonify({"id": chat_id, "title": title}), 201


@chat_bp.route("/api/chats", methods=["GET"])
@login_required
def api_list_chats():
    user_id = g.current_user["user_id"]
    db = get_db()
    chats = list(db.chats.find({"user_id": user_id}, {"_id": 0}).sort("updated_at", -1))
    return jsonify([_serialize_chat(c) for c in chats])


@chat_bp.route("/api/chat/<chat_id>", methods=["GET"])
@login_required
def api_get_chat(chat_id: str):
    user_id = g.current_user["user_id"]
    db = get_db()
    chat = db.chats.find_one({"id": chat_id, "user_id": user_id}, {"_id": 0})
    if not chat:
        return jsonify({"error": "Chat not found"}), 404
    messages = list(db.messages.find({"chat_id": chat_id}, {"_id": 0}).sort("timestamp", 1))
    return jsonify({
        "chat": _serialize_chat(chat),
        "messages": [_serialize_message(m) for m in messages],
    })


@chat_bp.route("/api/chat/<chat_id>/message", methods=["POST"])
@login_required
def api_send_message(chat_id: str):
    user_id = g.current_user["user_id"]
    db = get_db()
    chat = db.chats.find_one({"id": chat_id, "user_id": user_id})
    if not chat:
        return jsonify({"error": "Chat not found"}), 404

    data = request.get_json(silent=True) or {}
    content = (data.get("content") or "").strip()
    if not content:
        return jsonify({"error": "Message cannot be empty"}), 400

    db.messages.insert_one(validate_message_record(chat_id, "user", content))

    if chat.get("title") == "New Chat":
        auto_title = content[:45] + ("..." if len(content) > 45 else "")
        db.chats.update_one({"id": chat_id}, {"$set": {"title": auto_title, "updated_at": utc_now()}})
    else:
        db.chats.update_one({"id": chat_id}, {"$set": {"updated_at": utc_now()}})

    settings = _get_user_settings(db, user_id)
    history = list(db.messages.find({"chat_id": chat_id}, {"_id": 0}).sort("timestamp", 1))
    return _stream_ai_response(db, chat_id, settings, history)


@chat_bp.route("/api/chat/<chat_id>/regenerate", methods=["POST"])
@login_required
def api_regenerate(chat_id: str):
    user_id = g.current_user["user_id"]
    db = get_db()
    chat = db.chats.find_one({"id": chat_id, "user_id": user_id})
    if not chat:
        return jsonify({"error": "Chat not found"}), 404

    last_assistant = db.messages.find_one(
        {"chat_id": chat_id, "role": "assistant"},
        sort=[("timestamp", -1)],
    )
    if last_assistant:
        db.messages.delete_one({"_id": last_assistant["_id"]})

    settings = _get_user_settings(db, user_id)
    history = list(db.messages.find({"chat_id": chat_id}, {"_id": 0}).sort("timestamp", 1))
    return _stream_ai_response(db, chat_id, settings, history)


@chat_bp.route("/api/chat/<chat_id>/rename", methods=["PUT"])
@login_required
def api_rename_chat(chat_id: str):
    user_id = g.current_user["user_id"]
    data = request.get_json(silent=True) or {}
    title = (data.get("title") or "").strip()[:100]
    if not title:
        return jsonify({"error": "Title cannot be empty"}), 400
    db = get_db()
    res = db.chats.update_one(
        {"id": chat_id, "user_id": user_id},
        {"$set": {"title": title, "updated_at": utc_now()}},
    )
    if res.matched_count == 0:
        return jsonify({"error": "Chat not found"}), 404
    return jsonify({"ok": True, "title": title})


@chat_bp.route("/api/chat/<chat_id>", methods=["DELETE"])
@login_required
def api_delete_chat(chat_id: str):
    user_id = g.current_user["user_id"]
    db = get_db()
    res = db.chats.delete_one({"id": chat_id, "user_id": user_id})
    if res.deleted_count == 0:
        return jsonify({"error": "Chat not found"}), 404
    db.messages.delete_many({"chat_id": chat_id})
    return jsonify({"ok": True})


@chat_bp.route("/api/chat/<chat_id>/clear", methods=["DELETE"])
@login_required
def api_clear_chat(chat_id: str):
    user_id = g.current_user["user_id"]
    db = get_db()
    if not db.chats.find_one({"id": chat_id, "user_id": user_id}):
        return jsonify({"error": "Chat not found"}), 404
    db.messages.delete_many({"chat_id": chat_id})
    return jsonify({"ok": True})


@chat_bp.route("/api/chat/<chat_id>/export", methods=["GET"])
@login_required
def api_export_chat(chat_id: str):
    user_id = g.current_user["user_id"]
    db = get_db()
    chat = db.chats.find_one({"id": chat_id, "user_id": user_id}, {"_id": 0})
    if not chat:
        return jsonify({"error": "Chat not found"}), 404
    messages = list(db.messages.find({"chat_id": chat_id}, {"_id": 0}).sort("timestamp", 1))
    return jsonify({
        "title": chat.get("title", "New Chat"),
        "exported_at": utc_now().isoformat(),
        "messages": [_serialize_message(m) for m in messages],
    })


@chat_bp.route("/api/import-chats", methods=["POST"])
@login_required
def api_import_chats():
    user_id = g.current_user["user_id"]
    data = request.get_json(silent=True) or {}
    chats_list = data.get("chats", [])
    if not isinstance(chats_list, list):
        return jsonify({"error": "Invalid format"}), 400

    db = get_db()
    imported = 0
    for c in chats_list:
        if not isinstance(c, dict):
            continue
        chat_id = uuid.uuid4().hex
        title = str(c.get("title", "Imported Chat"))[:100]
        now = utc_now()
        db.chats.insert_one({
            "id": chat_id,
            "user_id": user_id,
            "title": title,
            "created_at": now,
            "updated_at": now,
        })
        for m in c.get("messages", []):
            if isinstance(m, dict) and m.get("role") in ("user", "assistant", "system") and m.get("content"):
                db.messages.insert_one(validate_message_record(chat_id, m["role"], str(m["content"])))
        imported += 1
    return jsonify({"ok": True, "imported": imported})


@chat_bp.route("/api/export-all", methods=["GET"])
@login_required
def api_export_all():
    user_id = g.current_user["user_id"]
    db = get_db()
    chats = list(db.chats.find({"user_id": user_id}, {"_id": 0}).sort("updated_at", -1))
    result = []
    for c in chats:
        msgs = list(db.messages.find({"chat_id": c["id"]}, {"_id": 0}).sort("timestamp", 1))
        result.append({
            "title": c.get("title", "New Chat"),
            "messages": [_serialize_message(m) for m in msgs],
        })
    return jsonify({"exported_at": utc_now().isoformat(), "chats": result})
