from __future__ import annotations

import cv2
import numpy as np

from trackers.base import Tracker, clip_bbox, crop_gray
from trackers.kalman import BBoxKalman
from trackers.occlusion import OcclusionState
from trackers.ostrack.official_adapter import create_ostrack_backend
from tracking_benchmark.types import GroundTruthFrame, TrackResult


class OSTrackTracker(Tracker):
    name = "ostrack"

    def __init__(self, kalman_coast: bool = False) -> None:
        self.backend = create_ostrack_backend()
        self.kalman_coast = kalman_coast
        # Official response-map scores and template NCC scores live on
        # different scales, so the coasting threshold depends on the backend.
        self.score_thresh = 0.35 if self.backend is not None else 0.55
        self.kalman = BBoxKalman() if kalman_coast else None
        self.occlusion = OcclusionState(enter_thresh=self.score_thresh, exit_thresh=self.score_thresh + 0.1)
        self.template: np.ndarray | None = None
        self.bbox: list[float] | None = None
        self.template_size: tuple[int, int] = (1, 1)

    def initialize(self, frame: np.ndarray, gt: GroundTruthFrame) -> None:
        self.bbox = gt.bbox.copy()
        if self.kalman is not None:
            self.kalman.initialize(gt.bbox)
        self.occlusion.reset()
        if self.backend is not None:
            self.backend.initialize(frame, gt.bbox)
            return
        template = crop_gray(frame, gt.bbox)
        self.template = template.copy()
        self.template_size = (template.shape[1], template.shape[0])

    def update(self, frame: np.ndarray, frame_id: int) -> TrackResult:
        if self.bbox is None:
            raise RuntimeError("Tracker must be initialized before update.")
        h, w = frame.shape[:2]
        if self.backend is not None:
            bbox, score = self.backend.track(frame)
            bbox = clip_bbox(bbox, w, h)
            backend_name = self.backend.name
        else:
            bbox, score = self._template_update(frame)
            backend_name = "opencv_template"

        occluded = self.occlusion.update(score)
        if self.kalman is not None:
            predicted = self.kalman.predict()
            if score >= self.score_thresh:
                self.bbox = self.kalman.correct(bbox)
            else:
                self.bbox = clip_bbox(predicted, w, h)
                if self.backend is not None:
                    self.backend.set_state(self.bbox)
        else:
            self.bbox = bbox

        return TrackResult(
            frame=frame_id,
            bbox=self.bbox.copy(),
            confidence=score,
            tracker=self.name,
            extra={"backend": backend_name, "occluded": occluded, "raw_confidence": score},
        )

    def _template_update(self, frame: np.ndarray) -> tuple[list[float], float]:
        if self.template is None or self.bbox is None:
            raise RuntimeError("Template fallback was not initialized.")
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        x, y, bw, bh = self.bbox
        pad = max(int(max(bw, bh) * 1.4), 24)
        x0 = max(0, int(x - pad))
        y0 = max(0, int(y - pad))
        x1 = min(w, int(x + bw + pad))
        y1 = min(h, int(y + bh + pad))
        search = gray[y0:y1, x0:x1]
        th, tw = self.template.shape[:2]
        if search.shape[0] < th or search.shape[1] < tw:
            return clip_bbox(self.bbox, w, h), 0.0
        result = cv2.matchTemplate(search, self.template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        new_bbox = [float(x0 + max_loc[0]), float(y0 + max_loc[1]), float(tw), float(th)]
        new_bbox = clip_bbox(new_bbox, w, h)
        if max_val > 0.62:
            current_crop = crop_gray(frame, new_bbox)
            if current_crop.shape == self.template.shape:
                self.template = cv2.addWeighted(self.template, 0.96, current_crop, 0.04, 0)
        return new_bbox, float(np.clip(max_val, 0.0, 1.0))
