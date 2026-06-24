from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class CameraMode(str, Enum):
    STATIC = "static"
    PAN = "pan"
    SHAKE = "shake"
    ZOOM = "zoom"


class MotionModel(str, Enum):
    LINEAR = "linear"
    ACCELERATING = "accelerating"
    CURVED = "curved"
    RANDOM = "random"


class BackgroundMode(str, Enum):
    STATIC = "static"
    SCROLLING = "scrolling"
    TEXTURED = "textured"


class SpriteKind(str, Enum):
    CAR = "car"
    PERSON = "person"
    BICYCLE = "bicycle"
    TRUCK = "truck"


class TargetDynamics(str, Enum):
    """How the target's own appearance varies over the sequence.

    RIGID   - fixed sprite (the original benchmark; ideal for template matching).
    DYNAMIC - per-frame scale, rotation, and brightness/hue change, so a
              fixed-scale/fixed-appearance template (anchor, re-ID) is challenged
              the way it is on real video.
    """

    RIGID = "rigid"
    DYNAMIC = "dynamic"


@dataclass(frozen=True)
class ScenarioConfig:
    occlusion: float = 0.0
    camera: CameraMode = CameraMode.STATIC
    motion: MotionModel = MotionModel.LINEAR
    background: BackgroundMode = BackgroundMode.TEXTURED
    target: SpriteKind = SpriteKind.CAR
    occluder: SpriteKind = SpriteKind.TRUCK
    seed: int = 0
    frames: int = 180
    width: int = 960
    height: int = 540
    fps: int = 30
    occlusion_start: int = 70
    occlusion_duration: int = 70
    long_occlusion: bool = False
    target_dynamics: TargetDynamics = TargetDynamics.RIGID
    output_dir: Path = Path("results")

    @property
    def scenario_id(self) -> str:
        percent = int(round(self.occlusion * 100))
        return (
            f"occ{percent:03d}_{self.camera.value}_"
            f"{self.motion.value}_seed{self.seed:04d}"
        )


@dataclass
class GroundTruthFrame:
    frame: int
    bbox: list[float]
    center: list[float]
    occlusion_ratio: float
    visible: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "bbox": self.bbox,
            "center": self.center,
            "occlusion_ratio": self.occlusion_ratio,
            "visible": self.visible,
        }


@dataclass
class FrameData:
    frame_id: int
    image: Any
    target_mask: Any
    visible_mask: Any
    gt: GroundTruthFrame
    camera: dict[str, float]


@dataclass
class TrackResult:
    frame: int
    bbox: list[float] | None
    confidence: float
    tracker: str
    extra: dict[str, Any] = field(default_factory=dict)

    def center(self) -> list[float] | None:
        if self.bbox is None:
            return None
        x, y, w, h = self.bbox
        return [x + w / 2.0, y + h / 2.0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "bbox": self.bbox,
            "center": self.center(),
            "confidence": self.confidence,
            "tracker": self.tracker,
            **self.extra,
        }
