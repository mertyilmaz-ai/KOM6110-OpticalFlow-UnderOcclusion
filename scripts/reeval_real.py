"""Re-evaluate the saved real-clip predictions against the (corrected) occlusion
annotations, without re-running the trackers (predictions do not depend on the
occlusion windows). Rewrites each clip's frame_metrics.csv and summary.csv.

    uv run python scripts/reeval_real.py
"""
from __future__ import annotations

import json
from pathlib import Path

from evaluation.metrics import evaluate_sequence
from experiments.runner import _write_csv
from realdata.loader import load_otb_sequence
from tracking_benchmark.types import TrackResult

CLIPS = {"Jogging": "groundtruth_rect.1.txt", "Girl2": None, "David3": None}


def main() -> None:
    for clip, gt_file in CLIPS.items():
        seq = Path(f"data/otb/{clip}")
        frames = load_otb_sequence(seq, gt_file=gt_file)
        gt = [f.gt for f in frames]
        preds_json = json.loads(Path(f"results/e3_real/{clip}/predictions.json").read_text())
        meta = {"scenario": clip, "occlusion": "", "camera": "real", "motion": "real", "seed": 0}
        all_rows: list[dict] = []
        summaries: list[dict] = []
        for tracker, recs in preds_json.items():
            preds = [
                TrackResult(r["frame"], r["bbox"], r.get("confidence", 0.0), r["tracker"])
                for r in recs
            ]
            summary, rows = evaluate_sequence(gt, preds)
            srow = summary.to_dict()
            srow.update(meta)
            summaries.append(srow)
            for row in rows:
                row.update(meta)
            all_rows.extend(rows)
        _write_csv(Path(f"results/e3_real/{clip}/frame_metrics.csv"), all_rows)
        _write_csv(Path(f"results/e3_real/{clip}/summary.csv"), summaries)
        windows = sorted({(int(g.frame)) for g in gt if g.occlusion_ratio >= 0.2})
        n_events = 0
        prev = -10
        for f in windows:
            if f - prev > 1:
                n_events += 1
            prev = f
        print(f"{clip}: re-evaluated {len(gt)} frames, {n_events} occlusion event(s)")


if __name__ == "__main__":
    main()
