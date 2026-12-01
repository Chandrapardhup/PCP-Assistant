"""Centralized configuration loaded from environment variables."""

import os
import secrets
from dotenv import load_dotenv

load_dotenv(override=False)


class Config:
    """Application configuration."""

    ENV: str = os.getenv("FLASK_ENV", "production")
    DEBUG: bool = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    PORT: int = int(os.getenv("PORT", "8080"))

    SECRET_KEY: str = os.getenv("SECRET_KEY", secrets.token_hex(32))
    JWT_SECRET: str = os.getenv("JWT_SECRET", SECRET_KEY)
    JWT_EXPIRY_HOURS: int = int(os.getenv("JWT_EXPIRY_HOURS", "72"))

    # MongoDB
    MONGO_URI: str = os.getenv("MONGO_URI", "mongodb://localhost:27017")
    MONGO_DB_NAME: str = os.getenv("MONGO_DB_NAME", "pcp_assistant")

    # CORS — comma-separated list of approved origins
    CORS_ORIGINS: list[str] = [
        o.strip()
        for o in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:80").split(",")
        if o.strip()
    ]

    # AI Providers
    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    OPENROUTER_BASE_URL: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    DEFAULT_MODEL: str = os.getenv("DEFAULT_MODEL", "openai/gpt-4o-mini")
    HUGGINGFACE_TOKEN: str = os.getenv("HUGGINGFACE_TOKEN", "")
    GOOGLE_CLIENT_ID: str = os.getenv("GOOGLE_CLIENT_ID", "")

    # Rate Limiting
    RATELIMIT_DEFAULT: str = os.getenv("RATELIMIT_DEFAULT", "200 per minute")
    RATELIMIT_AUTH: str = os.getenv("RATELIMIT_AUTH", "10 per minute")
    RATELIMIT_STORAGE_URI: str = os.getenv("RATELIMIT_STORAGE_URI", "memory://")


DEFAULT_SYSTEM_PROMPT = (
    "You are PCP Assistant, a helpful and creative AI assistant created by "
    "Peddoju Chandra Pardhu. Answer concisely and clearly. "
    "Use Markdown formatting and code blocks where appropriate."
)
