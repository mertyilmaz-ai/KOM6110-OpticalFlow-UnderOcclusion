from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tracking_benchmark.types import MotionModel


@dataclass
class MotionState:
    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray


class MotionPath:
    def __init__(
        self,
        model: MotionModel,
        seed: int,
        start: tuple[float, float],
        frame_count: int,
        canvas_size: tuple[int, int],
    ) -> None:
        self.model = model
        self.seed = seed
        self.start = np.array(start, dtype=np.float32)
        self.frame_count = frame_count
        self.canvas_size = canvas_size
        self.rng = np.random.default_rng(seed)
        self.random_steps = self._smooth_random_walk()

    def position(self, frame: int) -> np.ndarray:
        t = float(frame)
        if self.model == MotionModel.LINEAR:
            return self.start + np.array([1.15 * t, 0.35 * math.sin(t * 0.035)])
        if self.model == MotionModel.ACCELERATING:
            return self.start + np.array([0.75 * t + 0.0038 * t * t, 0.0014 * t * t])
        if self.model == MotionModel.CURVED:
            cx = self.canvas_size[0] * 0.44
            cy = self.canvas_size[1] * 0.50
            radius_x = self.canvas_size[0] * 0.24
            radius_y = self.canvas_size[1] * 0.14
            angle = -1.35 + t * 0.010
            return np.array(
                [cx + radius_x * math.cos(angle), cy + radius_y * math.sin(angle)]
            )
        steps = self.random_steps[: frame + 1].sum(axis=0)
        drift = np.array([0.85 * t, 0.10 * t], dtype=np.float32)
        return self.start + drift + steps

    def _smooth_random_walk(self) -> np.ndarray:
        noise = self.rng.normal(0.0, 0.28, size=(self.frame_count, 2)).astype(np.float32)
        velocity = np.zeros(2, dtype=np.float32)
        steps = np.zeros_like(noise)
        for idx, sample in enumerate(noise):
            velocity = 0.93 * velocity + sample
            speed = float(np.linalg.norm(velocity))
            if speed > 1.15:
                velocity *= 1.15 / speed
            steps[idx] = velocity
        return steps


def clamp_position(
    pos: np.ndarray, sprite_size: tuple[int, int], canvas_size: tuple[int, int]
) -> np.ndarray:
    half = np.array([sprite_size[0] / 2.0, sprite_size[1] / 2.0], dtype=np.float32)
    low = half + 4.0
    high = np.array(canvas_size, dtype=np.float32) - half - 4.0
    return np.minimum(np.maximum(pos, low), high)
