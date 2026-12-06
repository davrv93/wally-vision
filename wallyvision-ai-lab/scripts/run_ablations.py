#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from app.benchmark import run_ablations  # noqa: E402
from app.schemas import AblationRequest  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", nargs="+", type=int, default=[100, 500, 1000])
    parser.add_argument("--seeds", nargs="+", type=int, default=[401, 503])
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "ablations")
    args = parser.parse_args()
    req = AblationRequest(distractor_counts=args.counts, seeds=args.seeds)
    result = run_ablations(req, args.out, lambda stage, p: print(f"[{p * 100:5.1f}%] {stage}"),
                           threading.Event())
    print(json.dumps(result["summary"], indent=2)[:4000])


if __name__ == "__main__":
    main()
