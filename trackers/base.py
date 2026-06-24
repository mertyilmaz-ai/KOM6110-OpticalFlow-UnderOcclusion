from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from tracking_benchmark.types import GroundTruthFrame, TrackResult


class Tracker(ABC):
    name: str

    @abstractmethod
    def initialize(self, frame: np.ndarray, gt: GroundTruthFrame) -> None:
        raise NotImplementedError

    @abstractmethod
    def update(self, frame: np.ndarray, frame_id: int) -> TrackResult:
        raise NotImplementedError


def clip_bbox(bbox: list[float], width: int, height: int) -> list[float]:
    x, y, w, h = bbox
    x = max(0.0, min(float(x), width - 1.0))
    y = max(0.0, min(float(y), height - 1.0))
    w = max(1.0, min(float(w), width - x))
    h = max(1.0, min(float(h), height - y))
    return [x, y, w, h]


def bbox_center(bbox: list[float]) -> np.ndarray:
    x, y, w, h = bbox
    return np.array([x + w / 2.0, y + h / 2.0], dtype=np.float32)


def bbox_from_center(center: np.ndarray, size: tuple[float, float]) -> list[float]:
    w, h = size
    return [float(center[0] - w / 2.0), float(center[1] - h / 2.0), float(w), float(h)]


def bbox_mask(shape: tuple[int, int], bbox: list[float]) -> np.ndarray:
    h, w = shape
    x, y, bw, bh = [int(round(v)) for v in bbox]
    mask = np.zeros((h, w), dtype=np.uint8)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + bw), min(h, y + bh)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = 1
    return mask


def crop_gray(frame: np.ndarray, bbox: list[float]) -> np.ndarray:
    gray = to_gray(frame)
    h, w = gray.shape
    x, y, bw, bh = [int(round(v)) for v in clip_bbox(bbox, w, h)]
    return gray[y : y + bh, x : x + bw]


def to_gray(frame: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
