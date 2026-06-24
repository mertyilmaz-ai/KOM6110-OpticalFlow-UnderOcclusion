"""Recompute frame_metrics.csv / summary.csv from saved predictions.

Re-runs `evaluate_sequence` over every scenario dir (ground_truth.json +
predictions.json) without re-running any tracker, then rebuilds the
matrix-level aggregates. Needed when an evaluation parameter changes after
an expensive matrix run (e.g. OCCLUSION_EVENT_THRESHOLD).

Usage: uv run python scripts/reevaluate.py results/e1_main [results/e2a_coast ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from evaluation.metrics import evaluate_sequence
from experiments.runner import _write_csv
from tracking_benchmark.types import GroundTruthFrame, TrackResult


def reevaluate_scenario(scenario_dir: Path) -> bool:
    gt_path = scenario_dir / "ground_truth.json"
    pred_path = scenario_dir / "predictions.json"
    scn_path = scenario_dir / "scenario.json"
    if not (gt_path.exists() and pred_path.exists() and scn_path.exists()):
        return False
    gt_frames = [
        GroundTruthFrame(
            frame=g["frame"],
            bbox=g["bbox"],
            center=g["center"],
            occlusion_ratio=g["occlusion_ratio"],
            visible=g["visible"],
        )
        for g in json.loads(gt_path.read_text())
    ]
    config = json.loads(scn_path.read_text())
    meta = {
        "scenario": scenario_dir.name,
        "occlusion": config["occlusion"],
        "camera": config["camera"],
        "motion": config["motion"],
        "seed": config["seed"],
    }
    all_rows: list[dict] = []
    summaries: list[dict] = []
    for tracker, records in json.loads(pred_path.read_text()).items():
        predictions = [
            TrackResult(
                frame=r["frame"],
                bbox=r["bbox"],
                confidence=r["confidence"],
                tracker=r["tracker"],
            )
            for r in records
        ]
        summary, rows = evaluate_sequence(gt_frames, predictions)
        summary_row = summary.to_dict()
        summary_row.update(meta)
        summaries.append(summary_row)
        for row in rows:
            row.update(meta)
        all_rows.extend(rows)
    _write_csv(scenario_dir / "frame_metrics.csv", all_rows)
    _write_csv(scenario_dir / "summary.csv", summaries)
    return True


def main() -> None:
    result_dirs = [Path(p) for p in sys.argv[1:]]
    if not result_dirs:
        sys.exit(__doc__)
    for result_dir in result_dirs:
        count = 0
        summary_rows: list[dict] = []
        frame_rows: list[dict] = []
        for scenario_dir in sorted(p for p in result_dir.iterdir() if p.is_dir()):
            if reevaluate_scenario(scenario_dir):
                count += 1
        # rebuild matrix-level aggregates the same way _aggregate_matrix does
        import csv

        for summary_path in sorted(result_dir.glob("*/summary.csv")):
            with summary_path.open() as fh:
                summary_rows.extend(csv.DictReader(fh))
        for frame_path in sorted(result_dir.glob("*/frame_metrics.csv")):
            with frame_path.open() as fh:
                frame_rows.extend(csv.DictReader(fh))
        if summary_rows:
            _write_csv(result_dir / "summary_all.csv", summary_rows)
            _write_csv(result_dir / "frame_metrics_all.csv", frame_rows)
        print(f"{result_dir}: re-evaluated {count} scenarios")


if __name__ == "__main__":
    main()
