from __future__ import annotations

import cv2
import numpy as np


class BBoxKalman:
    """Constant-velocity Kalman filter over center, size, and their velocities."""

    def __init__(self) -> None:
        self.filter = cv2.KalmanFilter(8, 4)
        self.filter.transitionMatrix = np.array(
            [
                [1, 0, 0, 0, 1, 0, 0, 0],
                [0, 1, 0, 0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0, 0, 1, 0],
                [0, 0, 0, 1, 0, 0, 0, 1],
                [0, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 1],
            ],
            np.float32,
        )
        self.filter.measurementMatrix = np.array(
            [
                [1, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0, 0],
            ],
            np.float32,
        )
        self.filter.processNoiseCov = np.eye(8, dtype=np.float32) * 0.025
        self.filter.measurementNoiseCov = np.eye(4, dtype=np.float32) * 0.15
        self.filter.errorCovPost = np.eye(8, dtype=np.float32)

    def initialize(self, bbox: list[float]) -> None:
        x, y, w, h = bbox
        state = np.array(
            [[x + w / 2.0], [y + h / 2.0], [w], [h], [0], [0], [0], [0]],
            dtype=np.float32,
        )
        self.filter.statePost = state

    def predict(self) -> list[float]:
        pred = self.filter.predict().reshape(-1)
        return _state_to_bbox(pred)

    def correct(self, bbox: list[float]) -> list[float]:
        x, y, w, h = bbox
        measurement = np.array([[x + w / 2.0], [y + h / 2.0], [w], [h]], dtype=np.float32)
        state = self.filter.correct(measurement).reshape(-1)
        return _state_to_bbox(state)


def _state_to_bbox(state: np.ndarray) -> list[float]:
    cx, cy, w, h = state[:4]
    w = max(1.0, float(w))
    h = max(1.0, float(h))
    return [float(cx - w / 2.0), float(cy - h / 2.0), w, h]
