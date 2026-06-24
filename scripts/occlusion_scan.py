"""Propose occlusion windows for an OTB sequence from GT-crop appearance.

Tracks a gated-EMA grayscale template of the ground-truth crop (the same
scheme TemplateReID uses) and reports frames whose NCC against the template
drops below a threshold. Output is a starting point for hand annotation of
occlusion_windows.json; boundaries must be verified visually.

Usage: uv run python scripts/occlusion_scan.py data/otb/Girl2 [--gt groundtruth_rect.1.txt]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np

TEMPLATE_SIZE = (48, 96)  # (w, h) — fixed so NCC is comparable across frames
EMA_ALPHA = 0.05
UPDATE_GATE = 0.5  # only adapt the template while it still matches
OCCLUSION_NCC = 0.35
MIN_WINDOW = 3  # ignore 1-2 frame dips (motion blur, annotation jitter)


def parse_rects(path: Path) -> list[list[float]]:
    boxes = []
    for line in path.read_text().strip().splitlines():
        parts = [p for p in re.split(r"[,\s\t]+", line.strip()) if p]
        if len(parts) >= 4:
            boxes.append([float(v) for v in parts[:4]])
    return boxes


def crop_gray(image: np.ndarray, bbox: list[float]) -> np.ndarray | None:
    x, y, w, h = (int(round(v)) for v in bbox)
    x, y = max(x, 0), max(y, 0)
    patch = image[y : y + max(h, 1), x : x + max(w, 1)]
    if patch.size == 0:
        return None
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, TEMPLATE_SIZE).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seq_dir", type=Path)
    parser.add_argument("--gt", default="groundtruth_rect.txt")
    args = parser.parse_args()

    images = sorted((args.seq_dir / "img").glob("*.jpg"))
    boxes = parse_rects(args.seq_dir / args.gt)
    count = min(len(images), len(boxes))

    template: np.ndarray | None = None
    scores: list[float] = []
    for idx in range(count):
        image = cv2.imread(str(images[idx]))
        patch = crop_gray(image, boxes[idx]) if image is not None else None
        if patch is None:
            scores.append(0.0)
            continue
        if template is None:
            template = patch.copy()
            scores.append(1.0)
            continue
        ncc = float(
            cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)[0, 0]
        )
        scores.append(ncc)
        if ncc >= UPDATE_GATE:
            template = (1.0 - EMA_ALPHA) * template + EMA_ALPHA * patch

    low = [i for i, s in enumerate(scores) if s < OCCLUSION_NCC]
    windows: list[list[int]] = []
    for i in low:
        if windows and i - windows[-1][1] <= 2:
            windows[-1][1] = i
        else:
            windows.append([i, i])
    windows = [w for w in windows if w[1] - w[0] + 1 >= MIN_WINDOW]

    print(f"{args.seq_dir.name}: {count} frames, NCC<{OCCLUSION_NCC}")
    for start, end in windows:
        seg = scores[start : end + 1]
        print(f"  [{start}, {end}]  len={end - start + 1}  min_ncc={min(seg):.2f}")
    print("low-score frames outside windows:", [i for i in low if not any(s <= i <= e for s, e in windows)])


if __name__ == "__main__":
    main()
