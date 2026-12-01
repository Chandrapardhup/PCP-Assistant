"""AI chat streaming (OpenRouter) and image generation (HuggingFace) services."""

import base64
import json
import logging
from typing import Optional

import requests

from app.config import Config

log = logging.getLogger("pcp.ai")

IMAGE_MODELS = {
    "flux": "black-forest-labs/FLUX.1-schnell",
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
    "stable_diffusion": "runwayml/stable-diffusion-v1-5",
}


class OpenRouterProvider:
    """Streaming chat completions via OpenRouter."""

    def __init__(self, api_key: str):
        self.api_key = api_key

    def chat_stream(
        self,
        messages: list[dict],
        model: str = "",
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ):
        """Yield content chunks from a streaming response."""
        model = model or Config.DEFAULT_MODEL
        referer = Config.CORS_ORIGINS[0] if Config.CORS_ORIGINS else "https://pcp-assistant.local"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": referer,
        }
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        try:
            resp = requests.post(
                f"{Config.OPENROUTER_BASE_URL}/chat/completions",
                headers=headers,
                json=payload,
                stream=True,
                timeout=120,
            )
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                decoded = line.decode("utf-8", errors="replace")
                if decoded.startswith("data: "):
                    data_str = decoded[6:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                        content = (
                            data.get("choices", [{}])[0]
                            .get("delta", {})
                            .get("content", "")
                        )
                        if content:
                            yield content
                    except json.JSONDecodeError:
                        continue
        except requests.RequestException as exc:
            log.error("OpenRouter request failed: %s", exc)
            yield f"\n\n**Error communicating with AI provider:** {exc}"


def get_provider() -> OpenRouterProvider:
    return OpenRouterProvider(Config.OPENROUTER_API_KEY)


def generate_image(prompt: str, model_name: str = "flux") -> tuple[Optional[str], Optional[str]]:
    """Return (base64_string, error_message). One will be None."""
    token = Config.HUGGINGFACE_TOKEN
    if not token:
        return None, "HuggingFace token not configured. Add HUGGINGFACE_TOKEN to environment."
    model_name = model_name if model_name in IMAGE_MODELS else "flux"
    model_id = IMAGE_MODELS[model_name]
    url = f"https://api-inference.huggingface.co/models/{model_id}"
    try:
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {token}"},
            json={"inputs": prompt},
            timeout=120,
        )
        if resp.status_code == 200 and len(resp.content) > 100:
            return base64.b64encode(resp.content).decode("utf-8"), None
        if resp.status_code == 503:
            return None, "Model is loading — please retry in ~30 seconds."
        if resp.status_code == 401:
            return None, "Invalid HuggingFace token."
        return None, f"HuggingFace API error {resp.status_code}"
    except requests.Timeout:
        return None, "Request timed out. The model may be loading."
    except Exception as exc:
        log.error("Image generation error: %s", exc)
        return None, str(exc)
