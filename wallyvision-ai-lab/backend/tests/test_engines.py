from __future__ import annotations

import threading

import cv2
import numpy as np
import pytest

from app.schemas import SearchParams
from app.search_service import execute_engine_arrays
from app.synthetic import SceneConfig, generate_scene
from app.image_utils import iou


@pytest.fixture(scope="module")
def scene():
    return generate_scene(SceneConfig(seed=77, n_distractors=30, width=640, height=400))


def test_all_classic_engines_return_real_measurements(scene):
    gt = scene.labels["targets"][0]["bbox"]
    for engine in ["exhaustive", "appearance", "geometry", "bioinspired"]:
        params = SearchParams(threshold=0.28)
        result = execute_engine_arrays(scene.image, scene.target_reference, engine, params)
        assert result["status"] in {"found", "not_found"}
        assert result["latency_ms"] > 0
        assert "timing_ms" in result["metrics"]
        assert result["metrics"]["timing_ms"]["wall_total"] >= 0
        assert result["run_id"]
        for det in result["top_k"]:
            assert len(det["bbox"]) == 4
            assert 0 <= det["score"] <= 1.00001
        # There must be no fabricated success status without an accepted box.
        if result["status"] == "not_found":
            assert result["detections"] == []
        else:
            assert len(result["detections"]) >= 1


def test_embeddings_reports_unavailable_without_fake_data(scene):
    result = execute_engine_arrays(scene.image, scene.target_reference, "embeddings", SearchParams())
    if result["status"] == "unavailable":
        assert result["detections"] == []
        assert "DINOv2" in (result["message"] or "")
    else:  # only possible when the optional model was downloaded
        assert result["metrics"]["windows_evaluated"] > 0


def test_roi_coordinates_are_offset_to_original_image(scene):
    gt = scene.labels["targets"][0]["bbox"]
    x0, y0 = max(0, int(gt[0]) - 40), max(0, int(gt[1]) - 40)
    x1, y1 = min(scene.image.shape[1], int(gt[2]) + 40), min(scene.image.shape[0], int(gt[3]) + 40)
    roi = [x0, y0, x1, y1]
    params = SearchParams(threshold=0.25)
    result = execute_engine_arrays(scene.image, scene.target_reference, "bioinspired", params, roi=roi)
    assert result["roi"] == roi
    for det in result["top_k"]:
        assert x0 - 1 <= det["bbox"][0] <= x1 + 1
        assert y0 - 1 <= det["bbox"][1] <= y1 + 1
        assert x0 - 1 <= det["bbox"][2] <= x1 + 1
        assert y0 - 1 <= det["bbox"][3] <= y1 + 1


def test_cancellation_is_cooperative(scene):
    event = threading.Event()
    event.set()
    params = SearchParams()
    with pytest.raises(Exception):
        execute_engine_arrays(
            scene.image, scene.target_reference, "bioinspired", params, cancel_event=event
        )
