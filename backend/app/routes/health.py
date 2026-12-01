"""Health check endpoint."""

from datetime import datetime, timezone
from flask import Blueprint, jsonify

from app.db import ping_db

health_bp = Blueprint("health", __name__)
_START_TIME = datetime.now(timezone.utc)


@health_bp.route("/health", methods=["GET"])
@health_bp.route("/api/health", methods=["GET"])
def health_check():
    db_ok = ping_db()
    uptime_seconds = int((datetime.now(timezone.utc) - _START_TIME).total_seconds())
    status_code = 200 if db_ok else 503
    return jsonify({
        "status": "healthy" if db_ok else "degraded",
        "database": "connected" if db_ok else "disconnected",
        "uptime_seconds": uptime_seconds,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }), status_code
