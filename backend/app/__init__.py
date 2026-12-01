"""Flask application factory with CORS, rate limiting, structured logging, and error handling."""

import json
import logging
from datetime import datetime, timezone

from flask import Flask, jsonify
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from app.config import Config
from app.db import init_db
from app.routes.auth import auth_bp
from app.routes.chat import chat_bp
from app.routes.health import health_bp
from app.routes.image import image_bp
from app.routes.settings import settings_bp


class JsonFormatter(logging.Formatter):
    """Structured JSON log formatter for CloudWatch and container logs."""

    def format(self, record: logging.LogRecord) -> str:
        log_record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            log_record["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_record)


def _configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(logging.INFO)


limiter = Limiter(
    key_func=get_remote_address,
    default_limits=[Config.RATELIMIT_DEFAULT],
    storage_uri=Config.RATELIMIT_STORAGE_URI,
)


def create_app(init_database: bool = True) -> Flask:
    """Create and configure the Flask application."""
    _configure_logging()

    app = Flask(__name__, static_folder=None)
    app.config["SECRET_KEY"] = Config.SECRET_KEY
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

    CORS(
        app,
        origins=Config.CORS_ORIGINS,
        supports_credentials=True,
        allow_headers=["Content-Type", "Authorization"],
        methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    )

    limiter.init_app(app)

    # Apply stricter rate limit to login/register
    limiter.limit(Config.RATELIMIT_AUTH)(auth_bp)

    app.register_blueprint(health_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(chat_bp)
    app.register_blueprint(settings_bp)
    app.register_blueprint(image_bp)

    if init_database:
        init_db()

    @app.errorhandler(400)
    def bad_request(err):
        return jsonify({"success": False, "error": "Bad request"}), 400

    @app.errorhandler(404)
    def not_found(err):
        return jsonify({"success": False, "error": "Resource not found"}), 404

    @app.errorhandler(429)
    def rate_limited(err):
        return jsonify({"success": False, "error": "Too many requests. Please slow down."}), 429

    @app.errorhandler(Exception)
    def internal_error(err):
        logging.getLogger("pcp.error").exception("Unhandled exception: %s", err)
        return jsonify({"success": False, "error": "Internal server error"}), 500

    return app
