#!/usr/bin/env python3
"""Run the real benchmark and write JSON/CSV to reports/."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.benchmark import run_benchmark  # noqa: E402
from app.schemas import BenchmarkRequest  # noqa: E402
import threading  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engines", nargs="+", default=["bioinspired", "appearance", "geometry", "exhaustive"])
    parser.add_argument("--counts", nargs="+", type=int, default=[100, 500, 1000, 3000])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1101, 2202, 3303, 4404])
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=600)
    parser.add_argument("--threshold", type=float, default=0.40)
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "benchmark")
    parser.add_argument("--label", default="benchmark")
    args = parser.parse_args()
    req = BenchmarkRequest(
        engines=args.engines, distractor_counts=args.counts, seeds=args.seeds,
        reps=args.reps, width=args.width, height=args.height,
        threshold=args.threshold, label=args.label,
    )
    cancel = threading.Event()

    def progress(stage, value):
        print(f"[{value * 100:5.1f}%] {stage}")

    result = run_benchmark(req, args.out, progress, cancel)
    summary = result["summary"]
    print(f"\nListo en {summary['elapsed_seconds']} s · {summary['n_runs']} ejecuciones")
    print(json.dumps({k: {
        "precision": v["combined"]["precision"], "recall": v["combined"]["recall"],
        "f1": v["combined"]["f1"], "AP": v["combined"]["average_precision"],
        "latency_median_ms": v["combined"]["latency_ms"]["median_ms"],
    } for k, v in summary["by_engine"].items()}, indent=2))


if __name__ == "__main__":
    main()
