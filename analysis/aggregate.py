from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from evaluation.metrics import OCCLUSION_EVENT_THRESHOLD

SCENARIO_KEY = ["occlusion", "camera", "motion", "seed"]


def load_results(result_dirs: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and concatenate summary and frame metrics across experiment dirs.

    Falls back to globbing per-scenario CSVs when the matrix-level
    summary_all.csv / frame_metrics_all.csv aggregates are missing
    (e.g. single `run` invocations).
    """
    summaries = []
    frames = []
    for result_dir in result_dirs:
        result_dir = Path(result_dir)
        summary_all = result_dir / "summary_all.csv"
        if summary_all.exists():
            summaries.append(pd.read_csv(summary_all))
            frames.append(pd.read_csv(result_dir / "frame_metrics_all.csv"))
        else:
            for path in sorted(result_dir.glob("*/summary.csv")):
                if path.stat().st_size:
                    summaries.append(pd.read_csv(path))
            for path in sorted(result_dir.glob("*/frame_metrics.csv")):
                if path.stat().st_size:
                    frames.append(pd.read_csv(path))
    if not summaries:
        raise FileNotFoundError(f"No summary CSVs found under {result_dirs}")
    summary_df = pd.concat(summaries, ignore_index=True)
    frames_df = pd.concat(frames, ignore_index=True)
    return summary_df, frames_df


def phase_metrics(frames_df: pd.DataFrame) -> pd.DataFrame:
    """Per (scenario, tracker) IoU split into pre/during/post occlusion phases.

    The GT bbox stays defined during full occlusion (the simulator masks
    ignore the occluder), so `iou_visible` restricts to visible frames while
    `iou_during` quantifies how well the tracker holds position while the
    target is covered.
    """
    rows = []
    for (scenario, tracker), group in frames_df.groupby(["scenario", "tracker"]):
        group = group.sort_values("frame")
        occluded = group["occlusion_ratio"] >= OCCLUSION_EVENT_THRESHOLD
        if occluded.any():
            first = group.loc[occluded, "frame"].min()
            last = group.loc[occluded, "frame"].max()
        else:
            first, last = None, None
        pre = group[group["frame"] < first] if first is not None else group
        during = group[occluded]
        post = group[group["frame"] > last] if last is not None else group.iloc[0:0]
        visible = group[group["visible"] == 1]
        rows.append(
            {
                "scenario": scenario,
                "tracker": tracker,
                "iou_pre": pre["iou"].mean(),
                "iou_during": during["iou"].mean() if len(during) else None,
                "iou_post": post["iou"].mean() if len(post) else None,
                "iou_visible": visible["iou"].mean(),
                **{k: group[k].iloc[0] for k in SCENARIO_KEY if k in group},
            }
        )
    return pd.DataFrame(rows)


def scan_predictions(result_dirs: list[Path]) -> pd.DataFrame:
    """Single pass over predictions.json files for fields the CSVs lack.

    Yields per (scenario, tracker): runtime, backend, occlusion-detection
    quality vs ground truth (precision/recall/lead frames), and re-ID hits.
    """
    rows = []
    for result_dir in result_dirs:
        result_dir = Path(result_dir)
        for pred_path in sorted(result_dir.glob("*/predictions.json")):
            scenario_dir = pred_path.parent
            gt_path = scenario_dir / "ground_truth.json"
            gt_occluded: dict[int, bool] = {}
            if gt_path.exists():
                for g in json.loads(gt_path.read_text()):
                    gt_occluded[g["frame"]] = (
                        g["occlusion_ratio"] >= OCCLUSION_EVENT_THRESHOLD
                    )
            preds = json.loads(pred_path.read_text())
            for tracker, results in preds.items():
                results = [r for r in results if not r.get("initialized")]
                ms = [r["ms"] for r in results if "ms" in r]
                backends = {
                    r.get("flow_backend") or r.get("backend")
                    for r in results
                    if r.get("flow_backend") or r.get("backend")
                }
                det = _detection_quality(results, gt_occluded)
                rows.append(
                    {
                        "scenario": scenario_dir.name,
                        "tracker": tracker,
                        "ms_mean": sum(ms) / len(ms) if ms else None,
                        "backend": backends.pop() if len(backends) == 1 else ",".join(sorted(backends)),
                        "reid_hits": sum(1 for r in results if r.get("reid")),
                        **det,
                    }
                )
    return pd.DataFrame(rows)


def _detection_quality(results: list[dict], gt_occluded: dict[int, bool]) -> dict:
    if not gt_occluded or not any("occluded" in r for r in results):
        return {"det_precision": None, "det_recall": None, "det_lead": None}
    tp = fp = fn = 0
    first_gt = None
    first_det = None
    for r in results:
        frame = r["frame"]
        truth = gt_occluded.get(frame, False)
        detected = bool(r.get("occluded"))
        if truth and first_gt is None:
            first_gt = frame
        if detected and first_det is None:
            first_det = frame
        if detected and truth:
            tp += 1
        elif detected and not truth:
            fp += 1
        elif truth and not detected:
            fn += 1
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    lead = (first_det - first_gt) if first_gt is not None and first_det is not None else None
    return {"det_precision": precision, "det_recall": recall, "det_lead": lead}
