from __future__ import annotations

import json
import re
from pathlib import Path

import cv2

from tracking_benchmark.types import FrameData, GroundTruthFrame


def load_otb_sequence(
    seq_dir: Path,
    gt_file: str | None = None,
    max_frames: int | None = None,
) -> list[FrameData]:
    """Load an OTB-style sequence: img/####.jpg + groundtruth_rect.txt.

    Per-frame ground-truth rectangles give bbox/center; occlusion_ratio is 0
    unless the sequence dir contains an `occlusion_windows.json` with
    `[[start, end], ...]` frame ranges (inclusive, 0-based) that are treated
    as full occlusion so event metrics (survival, recovery) can be computed.
    """
    seq_dir = Path(seq_dir)
    img_dir = seq_dir / "img"
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".png"})
    if not images:
        raise FileNotFoundError(f"No frames found under {img_dir}")
    gt_path = _resolve_gt_file(seq_dir, gt_file)
    boxes = _parse_gt_rects(gt_path)
    count = min(len(images), len(boxes))
    if max_frames is not None:
        count = min(count, max_frames)

    windows = _load_occlusion_windows(seq_dir)
    frames: list[FrameData] = []
    for idx in range(count):
        image = cv2.imread(str(images[idx]))
        if image is None:
            raise IOError(f"Failed to read {images[idx]}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        x, y, w, h = boxes[idx]
        occluded = any(start <= idx <= end for start, end in windows)
        gt = GroundTruthFrame(
            frame=idx,
            bbox=[x, y, w, h],
            center=[x + w / 2.0, y + h / 2.0],
            occlusion_ratio=1.0 if occluded else 0.0,
            visible=not occluded,
        )
        frames.append(
            FrameData(
                frame_id=idx,
                image=image,
                target_mask=None,
                visible_mask=None,
                gt=gt,
                camera={},
            )
        )
    return frames


def load_video(
    path: Path,
    init_bbox: list[float],
    max_frames: int | None = None,
) -> list[FrameData]:
    """Load a raw video with a frame-0 bbox only (qualitative evaluation)."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise IOError(f"Failed to open video {path}")
    frames: list[FrameData] = []
    idx = 0
    while True:
        ok, image = capture.read()
        if not ok or (max_frames is not None and idx >= max_frames):
            break
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        x, y, w, h = init_bbox
        gt = GroundTruthFrame(
            frame=idx,
            bbox=[x, y, w, h],
            center=[x + w / 2.0, y + h / 2.0],
            occlusion_ratio=0.0,
            visible=True,
        )
        frames.append(
            FrameData(
                frame_id=idx,
                image=image,
                target_mask=None,
                visible_mask=None,
                gt=gt,
                camera={},
            )
        )
        idx += 1
    capture.release()
    if not frames:
        raise IOError(f"No frames decoded from {path}")
    return frames


def _resolve_gt_file(seq_dir: Path, gt_file: str | None) -> Path:
    if gt_file:
        path = seq_dir / gt_file
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    default = seq_dir / "groundtruth_rect.txt"
    if default.exists():
        return default
    candidates = sorted(seq_dir.glob("groundtruth_rect*.txt"))
    if not candidates:
        raise FileNotFoundError(f"No groundtruth_rect*.txt in {seq_dir}")
    return candidates[0]


def _parse_gt_rects(path: Path) -> list[list[float]]:
    boxes = []
    for line in path.read_text().strip().splitlines():
        parts = [p for p in re.split(r"[,\s\t]+", line.strip()) if p]
        if len(parts) >= 4:
            boxes.append([float(v) for v in parts[:4]])
    return boxes


def _load_occlusion_windows(seq_dir: Path) -> list[tuple[int, int]]:
    # The tracked annotation in the repo is authoritative; a file inside the
    # (gitignored, disposable) sequence dir is only a fallback. Tracked-first
    # avoids a stale seq-dir file silently overriding the canonical windows.
    candidates = [
        Path(__file__).parent / "annotations" / f"{seq_dir.name}.json",
        seq_dir / "occlusion_windows.json",
    ]
    for path in candidates:
        if path.exists():
            data = json.loads(path.read_text())
            return [(int(start), int(end)) for start, end in data]
    return []
