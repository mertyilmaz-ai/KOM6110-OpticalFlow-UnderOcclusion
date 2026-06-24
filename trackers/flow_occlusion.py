from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trackers.base import bbox_center, bbox_from_center, clip_bbox
from trackers.kalman import BBoxKalman
from trackers.occlusion import OcclusionState
from trackers.reid import TemplateReID


@dataclass
class FlowOcclusionResult:
    bbox: list[float]
    confidence: float
    occluded: bool
    gate_flow: bool
    run_reid: bool
    reid_hit: bool
    anchored: bool
    app_meas: float
    app_pred: float
    motion_jump: float
    gated_streak: int


class FlowOcclusionController:
    """Shared post-flow occlusion gating, coasting, anchor, and re-ID logic."""

    def __init__(
        self,
        jump_thresh_frac: float = 0.15,
        flow_step_thresh_frac: float = 0.15,
        drift_thresh_frac: float = 0.30,
        reid_streak: int = 2,
    ) -> None:
        self.jump_thresh_frac = jump_thresh_frac
        self.flow_step_thresh_frac = flow_step_thresh_frac
        self.drift_thresh_frac = drift_thresh_frac
        self.reid_streak = reid_streak
        self.gated_streak = 0
        self._last_good_center: np.ndarray | None = None

    def reset(self) -> None:
        self.gated_streak = 0
        self._last_good_center = None

    def seed_good_center(self, bbox: list[float]) -> None:
        self._last_good_center = np.array(bbox_center(bbox), dtype=np.float32)

    def motion_jump(
        self,
        predicted: list[float],
        measurement: list[float] | None,
        size: tuple[float, float],
    ) -> float:
        if measurement is None:
            return 0.0
        pred_center = np.array(bbox_center(predicted), dtype=np.float32)
        meas_center = np.array(
            bbox_center(bbox_from_center(bbox_center(measurement), size)),
            dtype=np.float32,
        )
        return float(np.linalg.norm(meas_center - pred_center))

    def _drift_from_last_good(self, center: np.ndarray, size: tuple[float, float]) -> float:
        if self._last_good_center is None:
            return 0.0
        return float(np.linalg.norm(center - self._last_good_center))

    def update(
        self,
        *,
        gray: np.ndarray,
        frame: np.ndarray,
        predicted: list[float],
        measurement: list[float] | None,
        raw_confidence: float,
        flow_conf_threshold: float,
        size: tuple[float, float],
        bbox: list[float],
        kalman: BBoxKalman,
        verifier: TemplateReID,
        occlusion: OcclusionState,
        coast: bool,
        occlusion_aware: bool,
        use_reid: bool,
        anchor: bool,
        anchor_thresh: float,
        anchor_radius_frac: float,
        last_confidence: float,
        coast_decay: float,
        extra_gate: bool = False,
        flow_step: float = 0.0,
        h: int,
        w: int,
    ) -> FlowOcclusionResult:
        meas_bbox = measurement if measurement is not None else bbox
        pred_bbox = bbox_from_center(bbox_center(predicted), size)
        app_meas = verifier.verify(gray, meas_bbox)
        app_pred = verifier.verify(gray, pred_bbox)
        app_score = min(app_meas, app_pred)
        occluded = occlusion.update(app_score)

        jump = self.motion_jump(predicted, measurement, size)
        scale = max(size)
        pred_center = np.array(bbox_center(predicted), dtype=np.float32)
        jump_gate = measurement is not None and jump > self.jump_thresh_frac * scale
        flow_step_gate = flow_step > self.flow_step_thresh_frac * scale
        drift_gate = self._drift_from_last_good(pred_center, size) > self.drift_thresh_frac * scale
        both_low = app_meas < 0.35 and app_pred < 0.35
        motion_gate = jump_gate or flow_step_gate or drift_gate or extra_gate
        appearance_gate = occlusion_aware and occluded and app_meas < 0.45
        gate_flow = motion_gate or appearance_gate or (occlusion_aware and both_low)
        if gate_flow:
            self.gated_streak += 1
        else:
            self.gated_streak = 0

        run_reid = use_reid and self.gated_streak >= self.reid_streak and (
            drift_gate or both_low or (occluded and app_pred < 0.45)
        )
        reid_hit = False
        anchored = False
        confidence = raw_confidence

        can_correct = (
            measurement is not None
            and raw_confidence >= flow_conf_threshold
            and not gate_flow
        )

        if can_correct:
            if anchor:
                radius = max(8.0, anchor_radius_frac * max(size))
                snap = verifier.refine(gray, measurement, radius, anchor_thresh)
                if snap is not None:
                    measurement, app_meas = snap[0], max(app_meas, snap[1])
                    anchored = True
            bbox = kalman.correct(measurement)
            if app_score >= occlusion.exit_thresh:
                verifier.observe(frame, bbox)
                self._last_good_center = np.array(bbox_center(bbox), dtype=np.float32)
        elif coast:
            bbox = predicted
            confidence = max(0.0, last_confidence * coast_decay)
        else:
            confidence = max(0.0, last_confidence * coast_decay)

        bbox = clip_bbox(bbox, w, h)

        if run_reid:
            recovered = verifier.attempt_multiscale(gray, predicted, occlusion.frames_lost)
            if recovered is not None:
                bbox, confidence = recovered
                kalman.initialize(bbox)
                occlusion.reset()
                occluded = False
                gate_flow = False
                self.gated_streak = 0
                self._last_good_center = np.array(bbox_center(bbox), dtype=np.float32)
                reid_hit = True

        return FlowOcclusionResult(
            bbox=bbox,
            confidence=confidence,
            occluded=occluded,
            gate_flow=gate_flow,
            run_reid=run_reid,
            reid_hit=reid_hit,
            anchored=anchored,
            app_meas=app_meas,
            app_pred=app_pred,
            motion_jump=jump,
            gated_streak=self.gated_streak,
        )
