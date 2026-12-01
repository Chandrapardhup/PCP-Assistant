"""Image generation routes."""

from flask import Blueprint, jsonify, request

from app.services.ai_service import IMAGE_MODELS, generate_image
from app.utils.security import login_required

image_bp = Blueprint("image", __name__)


@image_bp.route("/api/image/generate", methods=["POST"])
@login_required
def api_generate_image():
    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    model = data.get("model", "flux")
    if not prompt:
        return jsonify({"success": False, "error": "Prompt is required"}), 400

    img_b64, error = generate_image(prompt, model)
    if img_b64:
        return jsonify({
            "success": True,
            "image_url": f"data:image/png;base64,{img_b64}",
            "prompt": prompt,
        })
    return jsonify({"success": False, "error": error}), 500


@image_bp.route("/api/image/models", methods=["GET"])
@login_required
def api_image_models():
    return jsonify({"models": list(IMAGE_MODELS.keys())})
