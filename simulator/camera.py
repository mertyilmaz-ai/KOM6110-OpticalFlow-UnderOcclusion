from __future__ import annotations

import math

import numpy as np

from tracking_benchmark.types import CameraMode


class CameraModel:
    def __init__(self, mode: CameraMode, seed: int, width: int, height: int) -> None:
        self.mode = mode
        self.width = width
        self.height = height
        rng = np.random.default_rng(seed + 991)
        raw = rng.normal(0.0, 1.0, size=(10000, 2)).astype(np.float32)
        self.shake = np.zeros_like(raw)
        offset = np.zeros(2, dtype=np.float32)
        for idx, sample in enumerate(raw):
            offset = 0.92 * offset + 0.45 * sample
            self.shake[idx] = np.clip(offset, -5.0, 5.0)

    def transform(self, frame: int) -> dict[str, float]:
        if self.mode == CameraMode.STATIC:
            return {"tx": 0.0, "ty": 0.0, "scale": 1.0}
        if self.mode == CameraMode.PAN:
            return {"tx": -0.55 * frame, "ty": 0.0, "scale": 1.0}
        if self.mode == CameraMode.SHAKE:
            sx, sy = self.shake[frame]
            return {"tx": float(sx), "ty": float(sy), "scale": 1.0}
        scale = 1.0 + 0.055 * math.sin(frame * 0.018)
        tx = self.width * (1.0 - scale) * 0.5
        ty = self.height * (1.0 - scale) * 0.5
        return {"tx": float(tx), "ty": float(ty), "scale": float(scale)}

    def apply_point(self, point: np.ndarray, frame: int) -> np.ndarray:
        tr = self.transform(frame)
        return point * tr["scale"] + np.array([tr["tx"], tr["ty"]], dtype=np.float32)

    def apply_bbox(self, bbox: list[float], frame: int) -> list[float]:
        x, y, w, h = bbox
        tr = self.transform(frame)
        return [
            x * tr["scale"] + tr["tx"],
            y * tr["scale"] + tr["ty"],
            w * tr["scale"],
            h * tr["scale"],
        ]
