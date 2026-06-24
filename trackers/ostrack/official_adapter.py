from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Protocol

import numpy as np


class OSTrackBackend(Protocol):
    name: str

    def initialize(self, frame: np.ndarray, bbox: list[float]) -> None:
        ...

    def track(self, frame: np.ndarray) -> tuple[list[float], float]:
        ...


def create_ostrack_backend() -> OSTrackBackend | None:
    root = os.environ.get("OSTRACK_ROOT")
    checkpoint = os.environ.get("OSTRACK_CHECKPOINT")
    config = os.environ.get("OSTRACK_CONFIG")
    if not root:
        return None
    try:
        return OfficialOSTrackBackend(Path(root).expanduser(), checkpoint, config)
    except Exception as exc:  # pragma: no cover - depends on external repo
        print(f"OSTrack adapter unavailable, using template fallback: {exc}")
        return None


class OfficialOSTrackBackend:
    """Adapter for the official OSTrack test tracker.

    Expected environment:
      OSTRACK_ROOT=/path/to/OSTrack
      OSTRACK_CONFIG=ostrack256 or another official parameter name
      OSTRACK_CHECKPOINT=/path/to/checkpoint.pth.tar

    The upstream project has changed import paths across releases, so this adapter
    isolates that dependency from the rest of the benchmark.
    """

    name = "official_ostrack"

    def __init__(self, root: Path, checkpoint: str | None, config: str | None) -> None:
        sys.path.insert(0, str(root))
        if checkpoint:
            os.environ.setdefault("OSTRACK_CHECKPOINT", checkpoint)
        from lib.test.parameter.ostrack import parameters
        from lib.test.tracker.ostrack import OSTrack

        params = parameters(config or "vitb_256_mae_ce_32x4_ep300")
        if checkpoint:
            params.checkpoint = checkpoint
        params.debug = 0
        self.tracker = OSTrack(params, dataset_name="synthetic")

    def initialize(self, frame: np.ndarray, bbox: list[float]) -> None:
        init_info = {"init_bbox": bbox}
        self.tracker.initialize(frame, init_info)

    def track(self, frame: np.ndarray) -> tuple[list[float], float]:
        out = self.tracker.track(frame)
        bbox = out.get("target_bbox") or out.get("bbox")
        score = out.get("best_score", out.get("score", 1.0))
        return [float(v) for v in bbox], float(score)

    def set_state(self, bbox: list[float]) -> None:
        """Re-seat the internal search region, e.g. on a Kalman-coasted position."""
        self.tracker.state = [float(v) for v in bbox]
