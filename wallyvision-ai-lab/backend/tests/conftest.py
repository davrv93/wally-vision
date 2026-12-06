from __future__ import annotations

import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="wallyvision-tests-"))
os.environ["WALLYVISION_DATA_DIR"] = str(_TMP / "data")
os.environ["WALLYVISION_MODEL_DIR"] = str(_TMP / "models")
os.environ["WALLYVISION_DB"] = str(_TMP / "data" / "test.sqlite3")
os.environ["WALLYVISION_MAX_UPLOAD_MB"] = "2"

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def synthetic_pair():
    """Return (scene_png, target_png, gt_bbox) from the deterministic generator."""
    import cv2
    from app.synthetic import SceneConfig, generate_scene

    scene = generate_scene(SceneConfig(seed=321, n_distractors=25, width=640, height=400))
    ok_s, scene_png = cv2.imencode(".png", scene.image)
    ok_t, target_png = cv2.imencode(".png", scene.target_reference)
    assert ok_s and ok_t
    return scene_png.tobytes(), target_png.tobytes(), scene.labels["targets"][0]["bbox"]
