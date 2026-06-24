from __future__ import annotations

import numpy as np

from trackers.base import Tracker, bbox_from_center, bbox_mask, clip_bbox, to_gray
from trackers.flow_occlusion import FlowOcclusionController
from trackers.kalman import BBoxKalman
from trackers.occlusion import OcclusionState
from trackers.raft_kalman.raft_adapter import create_dense_flow_backend, flow_to_rgb
from trackers.reid import TemplateReID
from tracking_benchmark.types import GroundTruthFrame, TrackResult


class RAFTKalmanTracker(Tracker):
    name = "raft_kalman"

    def __init__(
        self,
        device: str = "auto",
        consistency_check: bool = False,
        coast: bool = True,
        occlusion_aware: bool = True,
        reid: bool = True,
        readout: str = "topmag",
        anchor: bool = True,
    ) -> None:
        self.backend = create_dense_flow_backend(device)
        self.consistency_check = consistency_check
        self.coast = coast
        self.readout = readout
        self.anchor = anchor
        self.anchor_thresh = 0.5
        self.anchor_radius_frac = 0.3
        self.occlusion_aware = occlusion_aware or reid
        self.use_reid = reid
        self.verifier = TemplateReID()
        self.occlusion = OcclusionState(enter_thresh=0.35, exit_thresh=0.50)
        self.flow_occlusion = FlowOcclusionController()
        self.prev_frame: np.ndarray | None = None
        self.bbox: list[float] | None = None
        self.size: tuple[float, float] = (1.0, 1.0)
        self.kalman = BBoxKalman()
        self.last_flow: np.ndarray | None = None
        self.last_confidence = 1.0
        self._stable_fraction = 1.0
        self._flow_step = 0.0

    def initialize(self, frame: np.ndarray, gt: GroundTruthFrame) -> None:
        self.prev_frame = frame.copy()
        self.bbox = gt.bbox.copy()
        self.size = (gt.bbox[2], gt.bbox[3])
        self.kalman.initialize(gt.bbox)
        self.occlusion.reset()
        self.flow_occlusion.reset()
        self.verifier.initialize(frame, gt.bbox)
        self.last_confidence = 1.0
        self._stable_fraction = 1.0
        self._flow_step = 0.0
        self.flow_occlusion.seed_good_center(gt.bbox)

    def update(self, frame: np.ndarray, frame_id: int) -> TrackResult:
        if self.prev_frame is None or self.bbox is None:
            raise RuntimeError("Tracker must be initialized before update.")
        predicted = self.kalman.predict()
        flow = self.backend.compute(self.prev_frame, frame)
        self.last_flow = flow
        mask = bbox_mask(flow.shape[:2], self.bbox).astype(bool)
        confidence = 0.0
        measurement = None
        avg_flow = [0.0, 0.0]
        fb_error = None
        if mask.any():
            region_flow = flow[mask]
            if self.readout == "topmag":
                mag = np.linalg.norm(region_flow, axis=1)
                keep = mag >= np.percentile(mag, 60)
                if keep.sum() >= 10:
                    region_flow = region_flow[keep]
            median_flow = np.median(region_flow, axis=0)
            residual = np.linalg.norm(region_flow - median_flow, axis=1)
            stable = residual < max(2.5, np.percentile(residual, 55))
            if stable.any():
                avg = region_flow[stable].mean(axis=0)
                avg_flow = [float(avg[0]), float(avg[1])]
                cx = self.bbox[0] + self.bbox[2] / 2.0 + avg[0]
                cy = self.bbox[1] + self.bbox[3] / 2.0 + avg[1]
                measurement = bbox_from_center(np.array([cx, cy], dtype=np.float32), self.size)
                spread = float(np.clip(np.median(residual) / 12.0, 0.0, 1.0))
                self._stable_fraction = float(stable.mean())
                self._flow_step = float(np.linalg.norm(avg))
                confidence = float(np.clip(self._stable_fraction * (1.0 - spread), 0.0, 1.0))

        if self.consistency_check and measurement is not None:
            backward = self.backend.compute(frame, self.prev_frame)
            fb_error = _forward_backward_error(flow, backward, mask)
            confidence *= float(np.exp(-min(20.0, fb_error) / 8.0))

        raw_confidence = confidence
        gray = to_gray(frame)
        extra_gate = measurement is not None and self._stable_fraction < 0.35
        h, w = flow.shape[:2]
        result = self.flow_occlusion.update(
            gray=gray,
            frame=frame,
            predicted=predicted,
            measurement=measurement,
            raw_confidence=raw_confidence,
            flow_conf_threshold=0.12,
            size=self.size,
            bbox=self.bbox,
            kalman=self.kalman,
            verifier=self.verifier,
            occlusion=self.occlusion,
            coast=self.coast,
            occlusion_aware=self.occlusion_aware,
            use_reid=self.use_reid,
            anchor=self.anchor,
            anchor_thresh=self.anchor_thresh,
            anchor_radius_frac=self.anchor_radius_frac,
            last_confidence=self.last_confidence,
            coast_decay=0.84,
            extra_gate=extra_gate,
            flow_step=self._flow_step,
            h=h,
            w=w,
        )
        self.bbox = result.bbox
        self.prev_frame = frame.copy()
        self.last_confidence = result.confidence
        extra = {
            "flow_backend": self.backend.name,
            "avg_flow": avg_flow,
            "raw_confidence": raw_confidence,
            "stable_fraction": self._stable_fraction,
            "app_score": min(result.app_meas, result.app_pred),
            "app_meas": result.app_meas,
            "app_pred": result.app_pred,
            "motion_jump": result.motion_jump,
            "gate_flow": result.gate_flow,
            "gated_streak": result.gated_streak,
            "occluded": result.occluded,
            "reid": result.reid_hit,
            "anchored": result.anchored,
        }
        if fb_error is not None:
            extra["fb_error"] = fb_error
        return TrackResult(
            frame=frame_id,
            bbox=self.bbox.copy(),
            confidence=result.confidence,
            tracker=self.name,
            extra=extra,
        )

    def flow_visualization(self) -> np.ndarray | None:
        if self.last_flow is None:
            return None
        return flow_to_rgb(self.last_flow)


def _forward_backward_error(forward: np.ndarray, backward: np.ndarray, mask: np.ndarray) -> float:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return 0.0
    coords = np.stack([xs, ys], axis=1).astype(np.float32)
    f = forward[ys, xs]
    projected = coords + f
    px = np.clip(np.round(projected[:, 0]).astype(int), 0, forward.shape[1] - 1)
    py = np.clip(np.round(projected[:, 1]).astype(int), 0, forward.shape[0] - 1)
    b = backward[py, px]
    return float(np.linalg.norm(f + b, axis=1).mean())
