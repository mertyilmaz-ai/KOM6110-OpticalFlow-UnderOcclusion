from __future__ import annotations

import cv2
import numpy as np

from trackers.base import Tracker, bbox_from_center, clip_bbox, to_gray
from trackers.flow_occlusion import FlowOcclusionController
from trackers.kalman import BBoxKalman
from trackers.occlusion import OcclusionState
from trackers.reid import TemplateReID
from tracking_benchmark.types import GroundTruthFrame, TrackResult


class KLTKalmanTracker(Tracker):
    """Sparse-flow tracker: Shi-Tomasi features + pyramidal LK + Kalman.

    Occlusion handling is layered on via constructor switches:
      coast            - fall back to the Kalman prediction when the flow
                         measurement is unreliable (baseline behavior)
      occlusion_aware  - appearance-verified occlusion detection (template NCC
                         fed to a hysteresis state machine); while occluded,
                         flow measurements are rejected and feature
                         re-detection is frozen so the tracker cannot latch
                         onto the occluder
      reid             - template re-identification inside a growing
                         Kalman-gated search window while occluded
                         (implies occlusion_aware-style detection to know
                         when to search)

    The appearance verifier always runs so that detection quality can be
    analyzed even for the baseline, but only acts when occlusion_aware is set.
    """

    name = "klt_kalman"

    def __init__(
        self,
        min_features: int = 12,
        coast: bool = True,
        occlusion_aware: bool = True,
        reid: bool = True,
        anchor: bool = True,
    ) -> None:
        self.min_features = min_features
        self.coast = coast
        self.anchor = anchor
        self.anchor_thresh = 0.5
        self.anchor_radius_frac = 0.3
        self.occlusion_aware = occlusion_aware or reid
        self.use_reid = reid
        self.verifier = TemplateReID()
        self.occlusion = OcclusionState(enter_thresh=0.35, exit_thresh=0.50)
        self.flow_occlusion = FlowOcclusionController()
        self.prev_gray: np.ndarray | None = None
        self.points: np.ndarray | None = None
        self.bbox: list[float] | None = None
        self.size: tuple[float, float] = (1.0, 1.0)
        self.kalman = BBoxKalman()
        self.last_confidence = 1.0
        self._inlier_ratio = 1.0
        self._flow_step = 0.0

    def initialize(self, frame: np.ndarray, gt: GroundTruthFrame) -> None:
        self.prev_gray = to_gray(frame)
        self.bbox = gt.bbox.copy()
        self.size = (gt.bbox[2], gt.bbox[3])
        self.kalman.initialize(gt.bbox)
        self.points = self._detect_features(self.prev_gray, gt.bbox)
        self.occlusion.reset()
        self.flow_occlusion.reset()
        self.verifier.initialize(frame, gt.bbox)
        self.last_confidence = 1.0
        self._inlier_ratio = 1.0
        self._flow_step = 0.0
        self.flow_occlusion.seed_good_center(gt.bbox)

    def update(self, frame: np.ndarray, frame_id: int) -> TrackResult:
        if self.prev_gray is None or self.bbox is None:
            raise RuntimeError("Tracker must be initialized before update.")
        gray = to_gray(frame)
        predicted = self.kalman.predict()
        confidence = 0.0
        measurement = None

        if self.points is not None and len(self.points) >= 2:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray,
                gray,
                self.points,
                None,
                winSize=(21, 21),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
            )
            if next_pts is not None and status is not None:
                status = status.reshape(-1).astype(bool)
                old = self.points.reshape(-1, 2)[status]
                new = next_pts.reshape(-1, 2)[status]
                if len(new) >= 2:
                    flow = new - old
                    median_flow = np.median(flow, axis=0)
                    center = np.array(
                        [self.bbox[0] + self.bbox[2] / 2.0, self.bbox[1] + self.bbox[3] / 2.0],
                        dtype=np.float32,
                    )
                    measurement = bbox_from_center(center + median_flow, self.size)
                    residual = np.linalg.norm(flow - median_flow, axis=1)
                    self._inlier_ratio = float((residual < 6.0).mean())
                    self._flow_step = float(np.linalg.norm(median_flow))
                    confidence = float(np.clip(len(new) / 50.0 * self._inlier_ratio, 0.0, 1.0))
                    self.points = new.reshape(-1, 1, 2).astype(np.float32)

        raw_confidence = confidence
        feature_count = 0 if self.points is None else int(len(self.points))
        extra_gate = self._inlier_ratio < 0.45 or feature_count < self.min_features
        h, w = gray.shape
        result = self.flow_occlusion.update(
            gray=gray,
            frame=frame,
            predicted=predicted,
            measurement=measurement,
            raw_confidence=raw_confidence,
            flow_conf_threshold=0.18,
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
            coast_decay=0.82,
            extra_gate=extra_gate,
            flow_step=self._flow_step,
            h=h,
            w=w,
        )
        self.bbox = result.bbox

        if result.reid_hit:
            self.points = self._detect_features(gray, self.bbox)

        redetect_frozen = self.occlusion_aware and (result.occluded or result.gate_flow)
        needs_features = feature_count < self.min_features or result.confidence < 0.25
        if needs_features and not redetect_frozen and not result.reid_hit:
            self.points = self._detect_features(gray, self.bbox)
        self.prev_gray = gray
        self.last_confidence = result.confidence
        return TrackResult(
            frame=frame_id,
            bbox=self.bbox.copy(),
            confidence=result.confidence,
            tracker=self.name,
            extra={
                "feature_count": 0 if self.points is None else int(len(self.points)),
                "raw_confidence": raw_confidence,
                "app_score": min(result.app_meas, result.app_pred),
                "app_meas": result.app_meas,
                "app_pred": result.app_pred,
                "motion_jump": result.motion_jump,
                "gate_flow": result.gate_flow,
                "gated_streak": result.gated_streak,
                "occluded": result.occluded,
                "reid": result.reid_hit,
                "anchored": result.anchored,
            },
        )

    def _detect_features(self, gray: np.ndarray, bbox: list[float]) -> np.ndarray | None:
        h, w = gray.shape
        x, y, bw, bh = [int(round(v)) for v in clip_bbox(bbox, w, h)]
        mask = np.zeros_like(gray)
        mask[y : y + bh, x : x + bw] = 255
        points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=80,
            qualityLevel=0.01,
            minDistance=5,
            blockSize=5,
            mask=mask,
        )
        return points.astype(np.float32) if points is not None else None
