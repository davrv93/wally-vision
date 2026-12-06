from __future__ import annotations

import io

import pytest
from PIL import Image

from app.image_utils import ImageValidationError, decode_image


def _png(width: int, height: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (120, 140, 160)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_decode_rejects_non_image_bytes():
    with pytest.raises(ImageValidationError):
        decode_image(b"this is not an image", max_bytes=1024)


def test_decode_rejects_oversized_payload():
    with pytest.raises(ImageValidationError):
        decode_image(_png(4, 4), max_bytes=10)


def test_decode_rejects_tiny_images():
    with pytest.raises(ImageValidationError):
        decode_image(_png(4, 4), max_bytes=100000)


def test_decode_reencodes_only_valid_png():
    result = decode_image(_png(32, 24), max_bytes=100000)
    assert (result.width, result.height) == (32, 24)
    assert result.format == "PNG"
    assert result.rgb.shape == (24, 32, 3)


def test_api_upload_rejects_unsupported_content(client):
    response = client.post(
        "/api/assets",
        files={"file": ("evil.txt", b"<script>alert(1)</script>", "text/plain")},
        data={"kind": "scene"},
    )
    assert response.status_code == 422


def test_api_search_unknown_assets_returns_404(client):
    response = client.post(
        "/api/search",
        json={"image_id": "doesnotexist", "target_id": "alsomissing", "engine": "bioinspired"},
    )
    assert response.status_code == 404


def test_upload_and_search_flow(client, synthetic_pair):
    scene_png, target_png, _ = synthetic_pair
    scene = client.post("/api/assets", files={"file": ("scene.png", scene_png, "image/png")}, data={"kind": "scene"})
    target = client.post("/api/assets", files={"file": ("target.png", target_png, "image/png")}, data={"kind": "target"})
    assert scene.status_code == 200 and target.status_code == 200
    scene_id = scene.json()["id"]
    target_id = target.json()["id"]
    response = client.post(
        "/api/search",
        json={
            "image_id": scene_id,
            "target_id": target_id,
            "engine": "geometry",
            "params": {"threshold": 0.3, "analysis_width": 640},
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["status"] in {"found", "not_found"}
    assert payload["latency_ms"] >= 0
    assert payload["trace"]["descriptor"] in {"sift", "orb"}
    assert payload["metrics"]["pixels_processed"] > 0
