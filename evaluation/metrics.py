from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tracking_benchmark.types import GroundTruthFrame, TrackResult


SUCCESS_THRESHOLDS = (0.25, 0.5, 0.75)

# An occlusion event is any GT interval with mask-overlap at or above this
# ratio. Must sit below the smallest nonzero occlusion level of the scenario
# grid (0.25): the simulator realizes a peak overlap of ~0.247 for that level,
# so a threshold of exactly 0.25 would miss the event entirely.
OCCLUSION_EVENT_THRESHOLD = 0.2


@dataclass
class EvaluationSummary:
    tracker: str
    mean_center_error: float
    mean_iou: float
    drift_error: float
    success_025: float
    success_050: float
    success_075: float
    occlusion_survival_rate: float
    mean_recovery_time: float | None

    def to_dict(self) -> dict[str, float | str | None]:
        return {
            "tracker": self.tracker,
            "mean_center_error": self.mean_center_error,
            "mean_iou": self.mean_iou,
            "drift_error": self.drift_error,
            "success_025": self.success_025,
            "success_050": self.success_050,
            "success_075": self.success_075,
            "occlusion_survival_rate": self.occlusion_survival_rate,
            "mean_recovery_time": self.mean_recovery_time,
        }


def center_error(pred: list[float] | None, gt: list[float]) -> float:
    if pred is None:
        return float("inf")
    pc = np.array([pred[0] + pred[2] / 2.0, pred[1] + pred[3] / 2.0], dtype=np.float32)
    gc = np.array([gt[0], gt[1]], dtype=np.float32)
    return float(np.linalg.norm(pc - gc))


def iou(pred: list[float] | None, gt: list[float]) -> float:
    if pred is None:
        return 0.0
    px, py, pw, ph = pred
    gx, gy, gw, gh = gt
    ix0, iy0 = max(px, gx), max(py, gy)
    ix1, iy1 = min(px + pw, gx + gw), min(py + ph, gy + gh)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    union = pw * ph + gw * gh - inter
    return float(inter / union) if union > 0 else 0.0


def evaluate_sequence(
    gt_frames: list[GroundTruthFrame],
    predictions: list[TrackResult],
    recovery_window: int = 10,
) -> tuple[EvaluationSummary, list[dict[str, float | int | str | None]]]:
    pred_by_frame = {p.frame: p for p in predictions}
    rows: list[dict[str, float | int | str | None]] = []
    ious = []
    errors = []
    tracker_name = predictions[0].tracker if predictions else "unknown"
    for gt in gt_frames:
        pred = pred_by_frame.get(gt.frame)
        pred_bbox = pred.bbox if pred else None
        frame_iou = iou(pred_bbox, gt.bbox)
        frame_error = center_error(pred_bbox, gt.center)
        ious.append(frame_iou)
        errors.append(frame_error if np.isfinite(frame_error) else 1e6)
        rows.append(
            {
                "frame": gt.frame,
                "tracker": tracker_name,
                "iou": frame_iou,
                "center_error": frame_error,
                "confidence": pred.confidence if pred else 0.0,
                "occlusion_ratio": gt.occlusion_ratio,
                "visible": int(gt.visible),
            }
        )
    survival, recovery_times = occlusion_survival(
        gt_frames, [pred_by_frame.get(gt.frame) for gt in gt_frames], recovery_window
    )
    summary = EvaluationSummary(
        tracker=tracker_name,
        mean_center_error=float(np.mean(errors)),
        mean_iou=float(np.mean(ious)),
        drift_error=float(np.sum(errors)),
        success_025=float(np.mean(np.array(ious) > 0.25)),
        success_050=float(np.mean(np.array(ious) > 0.5)),
        success_075=float(np.mean(np.array(ious) > 0.75)),
        occlusion_survival_rate=survival,
        mean_recovery_time=float(np.mean(recovery_times)) if recovery_times else None,
    )
    return summary, rows


def occlusion_survival(
    gt_frames: list[GroundTruthFrame],
    predictions: list[TrackResult | None],
    recovery_window: int,
    reacquire_iou: float = 0.5,
) -> tuple[float, list[int]]:
    events = _occlusion_events(gt_frames)
    if not events:
        return 1.0, []
    recovered = 0
    recovery_times: list[int] = []
    for _, end in events:
        reappear = end + 1
        limit = min(len(gt_frames) - 1, reappear + recovery_window)
        found = None
        for idx in range(reappear, limit + 1):
            if idx >= len(gt_frames):
                break
            pred = predictions[idx]
            frame_iou = iou(pred.bbox if pred else None, gt_frames[idx].bbox)
            if gt_frames[idx].visible and frame_iou >= reacquire_iou:
                found = idx - reappear
                break
        if found is not None:
            recovered += 1
            recovery_times.append(found)
    return recovered / len(events), recovery_times


def _occlusion_events(gt_frames: list[GroundTruthFrame]) -> list[tuple[int, int]]:
    events = []
    start = None
    for idx, gt in enumerate(gt_frames):
        occluded = gt.occlusion_ratio >= OCCLUSION_EVENT_THRESHOLD
        if occluded and start is None:
            start = idx
        elif not occluded and start is not None:
            events.append((start, idx - 1))
            start = None
    if start is not None:
        events.append((start, len(gt_frames) - 1))
    return events
