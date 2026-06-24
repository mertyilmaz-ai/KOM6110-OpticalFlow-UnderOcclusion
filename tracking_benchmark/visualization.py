from __future__ import annotations

import cv2
import numpy as np

from tracking_benchmark.types import FrameData, TrackResult


COLORS = {
    "gt": (50, 220, 70),
    "klt_kalman": (238, 130, 47),
    "raft_kalman": (60, 150, 245),
    "ostrack": (219, 74, 131),
}

PAPER_LABELS = {
    "klt_kalman": "KLT+Kalman",
    "raft_kalman": "RAFT+Kalman",
    "ostrack": "OSTrack",
}


def annotate_frame(
    frame: FrameData,
    predictions: list[TrackResult],
    trajectories: dict[str, list[tuple[int, int]]],
    allowed_trackers: list[str] | None = None,
) -> np.ndarray:
    image = frame.image.copy()
    _draw_bbox(image, frame.gt.bbox, COLORS["gt"], "GT")
    gt_center = (int(frame.gt.center[0]), int(frame.gt.center[1]))
    cv2.circle(image, gt_center, 3, COLORS["gt"], -1)
    for pred in predictions:
        if allowed_trackers is not None and pred.tracker not in allowed_trackers:
            continue
        color = COLORS.get(pred.tracker, (255, 255, 255))
        label = PAPER_LABELS.get(pred.tracker, pred.tracker)
        if pred.bbox is not None:
            _draw_bbox(image, pred.bbox, color, f"{label} {pred.confidence:.2f}")
            center = pred.center()
            if center is not None:
                pt = (int(center[0]), int(center[1]))
                trajectories.setdefault(pred.tracker, []).append(pt)
                _draw_trajectory(image, trajectories[pred.tracker], color)
    label = f"frame {frame.frame_id}  occlusion {frame.gt.occlusion_ratio:.2f}"
    cv2.putText(image, label, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (12, 12, 12), 4)
    cv2.putText(image, label, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 245, 245), 2)
    return image


def _draw_bbox(image: np.ndarray, bbox: list[float], color: tuple[int, int, int], label: str) -> None:
    x, y, w, h = [int(round(v)) for v in bbox]
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
    cv2.putText(
        image,
        label,
        (x, max(16, y - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        color,
        2,
    )


def _draw_trajectory(
    image: np.ndarray,
    points: list[tuple[int, int]],
    color: tuple[int, int, int],
    limit: int = 90,
) -> None:
    pts = points[-limit:]
    for a, b in zip(pts, pts[1:]):
        cv2.line(image, a, b, color, 1, cv2.LINE_AA)
