from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pygame

from simulator.camera import CameraModel
from simulator.motion import MotionPath, clamp_position
from simulator.sprites import init_pygame_headless, load_sprite
from tracking_benchmark.types import (
    BackgroundMode,
    FrameData,
    GroundTruthFrame,
    ScenarioConfig,
    TargetDynamics,
)


class SyntheticWorld:
    """Configurable 2D world with target, occluder, camera motion, and GT masks."""

    def __init__(self, config: ScenarioConfig, asset_dir: Path = Path("assets")) -> None:
        init_pygame_headless()
        self.config = config
        self.asset_dir = asset_dir
        self.rng = np.random.default_rng(config.seed)
        self.target_sprite = load_sprite(config.target, asset_dir)
        self.occluder_sprite = load_sprite(config.occluder, asset_dir)
        self.occluder_sprite = self._scale_occluder(self.occluder_sprite)
        self.target_alpha = _surface_alpha(self.target_sprite)
        self.occluder_alpha = _surface_alpha(self.occluder_sprite)
        self.occluder_lane_offset = self._occluder_lane_offset()
        self.camera = CameraModel(config.camera, config.seed, config.width, config.height)
        start_y = config.height * (0.43 + self.rng.uniform(-0.08, 0.08))
        start_x = config.width * 0.16
        self.target_path = MotionPath(
            config.motion,
            config.seed,
            (start_x, start_y),
            config.frames,
            (config.width, config.height),
        )
        # Seeded phase offsets so each DYNAMIC scenario varies but is deterministic.
        self._dyn = self.rng.uniform(0.0, 2.0 * np.pi, size=4)
        self.background = self._make_background()

    def render_sequence(self) -> list[FrameData]:
        return [self.render_frame(frame) for frame in range(self.config.frames)]

    def save_ground_truth(self, frames: list[FrameData], out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        gt_path = out_dir / "ground_truth.json"
        data = [frame.gt.to_dict() for frame in frames]
        gt_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return gt_path

    def save_video(self, frames: list[FrameData], out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        video_path = out_dir / "sequence.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(video_path),
            fourcc,
            float(self.config.fps),
            (self.config.width, self.config.height),
        )
        for frame in frames:
            writer.write(cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR))
        writer.release()
        return video_path

    def render_frame(self, frame_id: int) -> FrameData:
        surface = self._background_surface(frame_id)
        target_mask_world = pygame.Surface(
            (self.config.width, self.config.height), pygame.SRCALPHA
        )
        occluder_mask_world = pygame.Surface(
            (self.config.width, self.config.height), pygame.SRCALPHA
        )

        target_pos = self._target_pos(frame_id)
        target_sprite = self._target_sprite(frame_id)
        occluder_pos = self._occluder_pos(frame_id, target_pos)
        target_rect = target_sprite.get_rect(center=target_pos)
        occluder_rect = self.occluder_sprite.get_rect(center=occluder_pos)

        target_mask_world.blit(target_sprite, target_rect)
        surface.blit(target_sprite, target_rect)

        if self._occluder_active(frame_id):
            surface.blit(self.occluder_sprite, occluder_rect)
            occluder_mask_world.blit(self.occluder_sprite, occluder_rect)

        image = self._apply_camera(surface, frame_id)
        target_mask = self._apply_camera(target_mask_world, frame_id)
        occluder_mask = self._apply_camera(occluder_mask_world, frame_id)

        target_mask_np = _alpha_mask(target_mask)
        occluder_mask_np = _alpha_mask(occluder_mask)
        visible_mask_np = target_mask_np & ~occluder_mask_np
        bbox = _mask_bbox(target_mask_np)
        if bbox is None:
            bbox = [0.0, 0.0, 0.0, 0.0]
            center = [0.0, 0.0]
        else:
            center = [bbox[0] + bbox[2] / 2.0, bbox[1] + bbox[3] / 2.0]
        target_area = max(1, int(target_mask_np.sum()))
        visible_area = int(visible_mask_np.sum())
        occlusion_ratio = float(np.clip(1.0 - visible_area / target_area, 0.0, 1.0))
        gt = GroundTruthFrame(
            frame=frame_id,
            bbox=[float(v) for v in bbox],
            center=[float(v) for v in center],
            occlusion_ratio=occlusion_ratio,
            visible=visible_area > 0,
        )
        return FrameData(
            frame_id=frame_id,
            image=_surface_to_rgb(image),
            target_mask=target_mask_np.astype(np.uint8),
            visible_mask=visible_mask_np.astype(np.uint8),
            gt=gt,
            camera=self.camera.transform(frame_id),
        )

    def _target_sprite(self, frame_id: int) -> pygame.Surface:
        """Per-frame target sprite. DYNAMIC adds scale, rotation, and a
        brightness/hue shift so a fixed-template tracker is challenged the way
        it is on real video; RIGID returns the unchanged sprite."""
        if self.config.target_dynamics != TargetDynamics.DYNAMIC:
            return self.target_sprite
        phase = frame_id / max(1, self.config.frames - 1)
        scale = 1.05 + 0.35 * np.sin(2.0 * np.pi * 1.5 * phase + self._dyn[0])
        angle = 15.0 * np.sin(2.0 * np.pi * 1.0 * phase + self._dyn[1])
        sprite = pygame.transform.rotozoom(self.target_sprite, float(angle), float(scale))
        # Gradual brightness/hue drift via per-channel RGB multiply (alpha kept).
        rr = 0.78 + 0.22 * np.sin(2.0 * np.pi * 0.8 * phase + self._dyn[2])
        gg = 0.80 + 0.20 * np.sin(2.0 * np.pi * 0.6 * phase + self._dyn[3])
        bb = 0.78 + 0.22 * np.sin(2.0 * np.pi * 0.7 * phase + self._dyn[0] + 1.0)
        tint = (int(np.clip(rr, 0, 1) * 255), int(np.clip(gg, 0, 1) * 255), int(np.clip(bb, 0, 1) * 255))
        sprite = sprite.copy()
        sprite.fill(tint, special_flags=pygame.BLEND_RGB_MULT)
        return sprite

    def _target_pos(self, frame_id: int) -> tuple[int, int]:
        pos = self.target_path.position(frame_id)
        pos = clamp_position(
            pos,
            self.target_sprite.get_size(),
            (self.config.width, self.config.height),
        )
        return int(pos[0]), int(pos[1])

    def _occluder_active(self, frame_id: int) -> bool:
        start, duration = self._occlusion_window()
        return self.config.occlusion > 0.0 and start <= frame_id < start + duration

    def _occluder_pos(self, frame_id: int, target_pos: tuple[int, int]) -> tuple[int, int]:
        if not self._occluder_active(frame_id):
            return (-500, -500)
        start, duration = self._occlusion_window()
        phase = (frame_id - start) / max(1, duration - 1)
        target_w, _ = self.target_sprite.get_size()
        occ_w, _ = self.occluder_sprite.get_size()
        travel = (target_w + occ_w) * 0.82
        eased = _smoothstep(phase)
        x = target_pos[0] - travel + 2.0 * travel * eased
        y = target_pos[1] + self.occluder_lane_offset
        return int(x), int(y)

    def _occlusion_window(self) -> tuple[int, int]:
        if self.config.occlusion_start < self.config.frames:
            start = self.config.occlusion_start
        else:
            start = max(1, int(self.config.frames * 0.35))
        base_duration = self.config.occlusion_duration * (2 if self.config.long_occlusion else 1)
        max_duration = max(1, self.config.frames - start - 2)
        duration = min(base_duration, max_duration)
        return start, duration

    def _scale_occluder(self, sprite: pygame.Surface) -> pygame.Surface:
        target_w, target_h = self.target_sprite.get_size()
        occ_w, occ_h = sprite.get_size()
        factor = max(1.0, target_w * 1.8 / occ_w, target_h * 2.2 / occ_h)
        if factor <= 1.01:
            return sprite
        size = (int(round(occ_w * factor)), int(round(occ_h * factor)))
        return pygame.transform.smoothscale(sprite, size)

    def _occluder_lane_offset(self) -> int:
        target_ratio = float(np.clip(self.config.occlusion, 0.0, 1.0))
        if target_ratio <= 0.0 or target_ratio >= 0.99:
            return 0
        _, target_h = self.target_sprite.get_size()
        _, occ_h = self.occluder_sprite.get_size()
        max_offset = int((target_h + occ_h) * 0.75)
        offsets = np.linspace(0, max_offset, 120)
        best_offset = 0
        best_error = float("inf")
        target_pos = (self.config.width // 2, self.config.height // 2)
        for offset in offsets:
            occluder_pos = (target_pos[0], int(round(target_pos[1] + offset)))
            ratio = self._sprite_overlap_ratio(target_pos, occluder_pos)
            error = abs(ratio - target_ratio)
            if error < best_error:
                best_error = error
                best_offset = int(round(offset))
        return best_offset

    def _sprite_overlap_ratio(
        self, target_pos: tuple[int, int], occluder_pos: tuple[int, int]
    ) -> float:
        tw, th = self.target_sprite.get_size()
        ow, oh = self.occluder_sprite.get_size()
        tx0 = int(round(target_pos[0] - tw / 2))
        ty0 = int(round(target_pos[1] - th / 2))
        ox0 = int(round(occluder_pos[0] - ow / 2))
        oy0 = int(round(occluder_pos[1] - oh / 2))
        ix0, iy0 = max(tx0, ox0), max(ty0, oy0)
        ix1, iy1 = min(tx0 + tw, ox0 + ow), min(ty0 + th, oy0 + oh)
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        t = self.target_alpha[iy0 - ty0 : iy1 - ty0, ix0 - tx0 : ix1 - tx0]
        o = self.occluder_alpha[iy0 - oy0 : iy1 - oy0, ix0 - ox0 : ix1 - ox0]
        return float((t & o).sum() / max(1, self.target_alpha.sum()))

    def _make_background(self) -> pygame.Surface:
        w, h = self.config.width, self.config.height
        surf = pygame.Surface((w * 2, h * 2))
        if self.config.background == BackgroundMode.STATIC:
            return self._draw_road_background(surf)
        self._draw_road_background(surf)
        if self.config.background == BackgroundMode.SCROLLING:
            return surf
        rng = np.random.default_rng(self.config.seed + 77)
        if self.config.background == BackgroundMode.TEXTURED:
            for i in range(22):
                color = (60 + i % 5 * 10, 118 + i % 6 * 9, 80 + i % 4 * 8)
                rect = (
                    int(rng.integers(0, w * 2 - 100)),
                    int(rng.integers(0, int(h * 0.34))),
                    int(rng.integers(35, 95)),
                    int(rng.integers(18, 55)),
                )
                pygame.draw.rect(surf, color, rect, border_radius=3)
        return surf

    def _background_surface(self, frame_id: int) -> pygame.Surface:
        w, h = self.config.width, self.config.height
        out = pygame.Surface((w, h))
        if self.config.background == BackgroundMode.SCROLLING:
            sx = int((frame_id * 0.45) % w)
            sy = 0
        else:
            sx = w // 2
            sy = h // 2
        out.blit(self.background, (0, 0), (sx, sy, w, h))
        return out.convert_alpha()

    def _apply_camera(self, surf: pygame.Surface, frame_id: int) -> pygame.Surface:
        tr = self.camera.transform(frame_id)
        scale = tr["scale"]
        if abs(scale - 1.0) > 1e-4:
            scaled = pygame.transform.smoothscale(
                surf,
                (max(1, int(self.config.width * scale)), max(1, int(self.config.height * scale))),
            )
        else:
            scaled = surf
        out = pygame.Surface((self.config.width, self.config.height), pygame.SRCALPHA)
        out.blit(scaled, (int(tr["tx"]), int(tr["ty"])))
        return out

    def _draw_road_background(self, surf: pygame.Surface) -> pygame.Surface:
        w, h = self.config.width, self.config.height
        surf.fill((132, 178, 196))
        pygame.draw.rect(surf, (80, 145, 88), (0, 0, w * 2, int(h * 0.36)))
        pygame.draw.rect(surf, (96, 102, 104), (0, int(h * 0.36), w * 2, int(h * 0.42)))
        pygame.draw.rect(surf, (71, 76, 78), (0, int(h * 0.52), w * 2, int(h * 0.12)))
        pygame.draw.rect(surf, (88, 151, 92), (0, int(h * 0.78), w * 2, int(h * 0.22)))
        lane_y = int(h * 0.58)
        for x in range(-80, w * 2 + 120, 130):
            pygame.draw.rect(surf, (222, 216, 150), (x, lane_y, 74, 5), border_radius=2)
        shoulder_y = int(h * 0.37)
        pygame.draw.line(surf, (225, 225, 220), (0, shoulder_y), (w * 2, shoulder_y), 3)
        pygame.draw.line(surf, (225, 225, 220), (0, int(h * 0.77)), (w * 2, int(h * 0.77)), 3)
        return surf


def _surface_to_rgb(surface: pygame.Surface) -> np.ndarray:
    arr = pygame.surfarray.array3d(surface)
    return np.swapaxes(arr, 0, 1).copy()


def _alpha_mask(surface: pygame.Surface) -> np.ndarray:
    return _surface_alpha(surface)


def _surface_alpha(surface: pygame.Surface) -> np.ndarray:
    alpha = pygame.surfarray.array_alpha(surface)
    return np.swapaxes(alpha, 0, 1) > 5


def _mask_bbox(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    return [float(x0), float(y0), float(x1 - x0 + 1), float(y1 - y0 + 1)]


def _smoothstep(value: float) -> float:
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)
