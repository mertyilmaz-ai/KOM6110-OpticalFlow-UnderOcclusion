from __future__ import annotations

import cv2
import numpy as np

from trackers.base import bbox_center, clip_bbox, crop_gray


class TemplateReID:
    """Normalized-cross-correlation re-detection gated by a motion prediction.

    Keeps an appearance template of the target (EMA-updated only while the
    target is visible) and, while the tracker reports occlusion, searches for
    it inside a window centered on the Kalman-predicted position whose radius
    grows with the number of frames lost.
    """

    def __init__(
        self,
        accept_thresh: float = 0.6,
        multiscale_accept_thresh: float = 0.58,
        ema: float = 0.05,
        growth_px_per_frame: float = 4.0,
    ) -> None:
        self.accept_thresh = accept_thresh
        self.multiscale_accept_thresh = multiscale_accept_thresh
        self.ema = ema
        self.growth_px_per_frame = growth_px_per_frame
        self.template: np.ndarray | None = None

    def initialize(self, frame: np.ndarray, bbox: list[float]) -> None:
        self.template = crop_gray(frame, bbox).copy()

    def observe(self, frame: np.ndarray, bbox: list[float]) -> None:
        """Blend the current appearance into the template (call only while visible)."""
        if self.template is None:
            self.initialize(frame, bbox)
            return
        crop = crop_gray(frame, bbox)
        if crop.shape == self.template.shape:
            self.template = cv2.addWeighted(
                self.template, 1.0 - self.ema, crop, self.ema, 0
            )

    def verify(self, gray: np.ndarray, bbox: list[float]) -> float:
        """NCC between the stored template and the current bbox content.

        Drops when the bbox no longer shows the target (occluder latched,
        coasting over background), which makes it an occlusion signal.
        """
        if self.template is None:
            return 0.0
        h, w = gray.shape
        x, y, bw, bh = [int(round(v)) for v in clip_bbox(bbox, w, h)]
        crop = gray[y : y + bh, x : x + bw]
        th, tw = self.template.shape[:2]
        if crop.shape[0] < 4 or crop.shape[1] < 4:
            return 0.0
        if crop.shape != self.template.shape:
            crop = cv2.resize(crop, (tw, th))
        score = cv2.matchTemplate(crop, self.template, cv2.TM_CCOEFF_NORMED)
        return float(np.clip(score[0, 0], 0.0, 1.0))

    def refine(
        self,
        gray: np.ndarray,
        bbox: list[float],
        radius: float,
        accept_thresh: float,
    ) -> tuple[list[float], float] | None:
        """Small-radius NCC snap around ``bbox`` for per-frame drift correction.

        Unlike ``attempt`` (wide, growing search used to re-acquire after
        occlusion), this nudges the box by at most ``radius`` pixels to lock
        onto the target each frame, cancelling the slow drift that pure flow
        integration accumulates. Returns ``(bbox, score)`` only when the local
        NCC peak clears ``accept_thresh``; otherwise ``None`` (e.g. occluded).
        """
        if self.template is None:
            return None
        h, w = gray.shape
        th, tw = self.template.shape[:2]
        bx, by = bbox[0], bbox[1]
        x0 = int(max(0, bx - radius))
        y0 = int(max(0, by - radius))
        x1 = int(min(w, bx + tw + radius))
        y1 = int(min(h, by + th + radius))
        search = gray[y0:y1, x0:x1]
        if search.shape[0] < th or search.shape[1] < tw:
            return None
        result = cv2.matchTemplate(search, self.template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if max_val < accept_thresh:
            return None
        bbox = [float(x0 + max_loc[0]), float(y0 + max_loc[1]), float(tw), float(th)]
        return clip_bbox(bbox, w, h), float(np.clip(max_val, 0.0, 1.0))

    def attempt(
        self,
        gray: np.ndarray,
        predicted_bbox: list[float],
        frames_lost: int,
    ) -> tuple[list[float], float] | None:
        """Search around the predicted bbox; return (bbox, score) on acceptance."""
        if self.template is None:
            return None
        h, w = gray.shape
        th, tw = self.template.shape[:2]
        center = bbox_center(predicted_bbox)
        radius = 1.5 * max(predicted_bbox[2], predicted_bbox[3])
        radius += self.growth_px_per_frame * frames_lost
        x0 = int(max(0, center[0] - radius))
        y0 = int(max(0, center[1] - radius))
        x1 = int(min(w, center[0] + radius))
        y1 = int(min(h, center[1] + radius))
        search = gray[y0:y1, x0:x1]
        if search.shape[0] < th or search.shape[1] < tw:
            return None
        result = cv2.matchTemplate(search, self.template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if max_val < self.accept_thresh:
            return None
        bbox = [float(x0 + max_loc[0]), float(y0 + max_loc[1]), float(tw), float(th)]
        return clip_bbox(bbox, w, h), float(np.clip(max_val, 0.0, 1.0))

    def attempt_multiscale(
        self,
        gray: np.ndarray,
        predicted_bbox: list[float],
        frames_lost: int,
        scales: tuple[float, ...] = (0.9, 1.0, 1.1),
    ) -> tuple[list[float], float] | None:
        """Multi-scale re-ID around the Kalman prediction (recovery mode only)."""
        if self.template is None:
            return None
        best: tuple[list[float], float] | None = None
        for scale in scales:
            hit = self._attempt_scaled(gray, predicted_bbox, frames_lost, scale)
            if hit is None:
                continue
            if best is None or hit[1] > best[1]:
                best = hit
        return best

    def _attempt_scaled(
        self,
        gray: np.ndarray,
        predicted_bbox: list[float],
        frames_lost: int,
        scale: float,
    ) -> tuple[list[float], float] | None:
        if self.template is None:
            return None
        h, w = gray.shape
        th0, tw0 = self.template.shape[:2]
        tw = max(4, int(round(tw0 * scale)))
        th = max(4, int(round(th0 * scale)))
        template = (
            self.template
            if scale == 1.0
            else cv2.resize(self.template, (tw, th), interpolation=cv2.INTER_LINEAR)
        )
        center = bbox_center(predicted_bbox)
        radius = 1.5 * max(predicted_bbox[2], predicted_bbox[3])
        radius += self.growth_px_per_frame * frames_lost
        x0 = int(max(0, center[0] - radius))
        y0 = int(max(0, center[1] - radius))
        x1 = int(min(w, center[0] + radius))
        y1 = int(min(h, center[1] + radius))
        search = gray[y0:y1, x0:x1]
        if search.shape[0] < th or search.shape[1] < tw:
            return None
        result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if max_val < self.multiscale_accept_thresh:
            return None
        bbox = [float(x0 + max_loc[0]), float(y0 + max_loc[1]), float(tw), float(th)]
        return clip_bbox(bbox, w, h), float(np.clip(max_val, 0.0, 1.0))
