from __future__ import annotations

from app.benchmark import Prediction, aggregate_metrics, average_precision, latency_stats


def test_average_precision_perfect_ranking():
    preds = [Prediction(0.9, True, 0.8), Prediction(0.8, True, 0.7), Prediction(0.2, False, 0.0)]
    assert average_precision(preds, 2) == 1.0


def test_average_precision_penalises_false_positive_first():
    preds = [Prediction(0.95, False, 0.0), Prediction(0.9, True, 0.8), Prediction(0.8, True, 0.7)]
    ap = average_precision(preds, 2)
    assert ap is not None and 0.5 < ap < 1.0


def test_latency_stats_report_median_p95_std():
    stats = latency_stats([10, 20, 30, 40, 50])
    assert stats["median_ms"] == 30
    assert stats["p95_ms"] == 48
    assert stats["std_ms"] > 0


def test_aggregate_metrics_absent_scene_counts_false_positive():
    base = {
        "engine": "bioinspired", "cache_mode": "cold", "split": "evaluation",
        "scene_id": "s", "seed": 1, "n_distractors": 100, "latency_ms": 100.0,
        "feature_ms": 10, "inference_ms": 20, "verification_ms": 5, "memory_mb": 10,
        "regions": 10, "pixels": 1000, "comparisons": 100, "best_iou": None,
        "prediction_details": [], "error": None, "status": "found",
    }
    absent = {**base, "absent": True, "tp": 0, "fp": 1, "fn": 0, "n_positive": 0,
              "prediction_details": [{"score": 0.9, "correct": False, "iou": 0.0}]}
    present = {**base, "absent": False, "tp": 1, "fp": 0, "fn": 0, "n_positive": 1,
               "best_iou": 0.8, "prediction_details": [{"score": 0.8, "correct": True, "iou": 0.8}]}
    metrics = aggregate_metrics([absent, present], "evaluation")
    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 1.0
    assert metrics["mean_iou_matched"] == 0.8


def test_benchmark_job_end_to_end(client):
    import time

    response = client.post(
        "/api/benchmarks",
        json={
            "engines": ["bioinspired"],
            "distractor_counts": [0],
            "seeds": [991],
            "reps": 1,
            "width": 480,
            "height": 360,
            "cache_modes": ["cold"],
            "threshold": 0.3,
            "absent_fraction": 0.0,
            "label": "pytest-smoke",
        },
    )
    assert response.status_code == 200, response.text
    job_id = response.json()["id"]
    status = None
    for _ in range(60):
        poll = client.get(f"/api/jobs/{job_id}")
        assert poll.status_code == 200
        status = poll.json()["status"]
        if status in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.5)
    assert status == "completed", client.get(f"/api/jobs/{job_id}").text
    final = client.get(f"/api/jobs/{job_id}").json()
    assert final["result"]["summary"]["n_runs"] == 1
    assert final["result"]["summary"]["n_errors"] == 0
    csv = client.get(f"/api/jobs/{job_id}/export/csv")
    assert csv.status_code == 200
    assert "latency_ms" in csv.text
