"""
Task 04 Orchestrator (`run_traffic_analytics.py`).

Invoked by `python run_pipeline.py --stage 04` (supports `--sample` and `--only`).
Runs Modules 2.1 -> 2.3 -> 2.2 -> 2.4 in dependency order so Module 2.3 completes
`data/analytics_traffic_metrics.parquet` with weather flags/severity right after
Module 2.1 computes `congestion_index`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Callable, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import analyze_corridor_and_tidal  # noqa: E402
import analyze_rain_recovery  # noqa: E402
import cluster_road_archetypes  # noqa: E402
import compute_congestion_index  # noqa: E402


MODULES: tuple[tuple[str, str, Callable[..., Path]], ...] = (
    ("2.1", "Congestion Index (compute_congestion_index.py)", compute_congestion_index.run),
    ("2.3", "Rain Detection & Recovery (analyze_rain_recovery.py)", analyze_rain_recovery.run),
    ("2.2", "Corridor & Tidal Flow (analyze_corridor_and_tidal.py)", analyze_corridor_and_tidal.run),
    ("2.4", "Camera Clustering (cluster_road_archetypes.py)", cluster_road_archetypes.run),
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Task 04 Traffic Analytics pipeline.")
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run in 5-camera pilot mode.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["2.1", "2.2", "2.3", "2.4"],
        default=None,
        help="Optional subset of module IDs to execute.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    selected = set(args.only) if args.only else None

    print("=" * 72)
    print(f"Task 04: Spatio-Temporal Traffic Analytics ({'SAMPLE' if args.sample else 'FULL'} mode)")
    print("=" * 72)

    for mod_id, label, runner in MODULES:
        if selected is not None and mod_id not in selected:
            continue
        t0 = time.perf_counter()
        try:
            runner(sample=args.sample)
            elapsed = time.perf_counter() - t0
            print(f"[DONE] Module {mod_id}: {label} ({elapsed:.2f}s)")
        except NotImplementedError as exc:
            print(f"[SKIP] Module {mod_id}: {exc}")

    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
