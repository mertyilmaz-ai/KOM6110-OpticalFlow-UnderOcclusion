from __future__ import annotations

import os
import sys
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import torch


class DenseFlowBackend:
    name = "opencv_farneback"

    def compute(self, frame_a: np.ndarray, frame_b: np.ndarray) -> np.ndarray:
        gray_a = cv2.cvtColor(frame_a, cv2.COLOR_RGB2GRAY)
        gray_b = cv2.cvtColor(frame_b, cv2.COLOR_RGB2GRAY)
        return cv2.calcOpticalFlowFarneback(
            gray_a,
            gray_b,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=21,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )


class OfficialRAFTBackend(DenseFlowBackend):
    name = "official_raft"

    def __init__(self, root: Path, checkpoint: Path, device: str) -> None:
        self.root = root
        self.checkpoint = checkpoint
        self.device = torch.device(device)
        self.iters = int(os.environ.get("RAFT_ITERS", "20"))
        self.scale = float(os.environ.get("RAFT_SCALE", "1.0"))
        small = os.environ.get("RAFT_SMALL", "0") == "1"
        # RAFT's core modules use flat imports (`from update import ...`),
        # so root/core must be on sys.path, not just root.
        sys.path.insert(0, str(root / "core"))
        sys.path.insert(0, str(root))
        from core.raft import RAFT
        from core.utils.utils import InputPadder

        self.InputPadder = InputPadder
        args = Namespace(
            small=small,
            mixed_precision=False,
            alternate_corr=False,
            dropout=0.0,
        )
        model = RAFT(args)
        # Some checkpoints fail to deserialize directly onto MPS; load on CPU first.
        state = torch.load(str(checkpoint), map_location="cpu")
        if "state_dict" in state:
            state = state["state_dict"]
        state = {k.replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(state, strict=False)
        self.model = model.to(self.device).eval()

    def compute(self, frame_a: np.ndarray, frame_b: np.ndarray) -> np.ndarray:
        height, width = frame_a.shape[:2]
        with torch.no_grad():
            img1 = _to_tensor(frame_a, self.device)
            img2 = _to_tensor(frame_b, self.device)
            if self.scale != 1.0:
                size = (round(height * self.scale), round(width * self.scale))
                img1 = torch.nn.functional.interpolate(
                    img1, size=size, mode="bilinear", align_corners=False
                )
                img2 = torch.nn.functional.interpolate(
                    img2, size=size, mode="bilinear", align_corners=False
                )
            padder = self.InputPadder(img1.shape)
            img1, img2 = padder.pad(img1, img2)
            _, flow_up = self.model(img1, img2, iters=self.iters, test_mode=True)
            flow_up = padder.unpad(flow_up)
            if self.scale != 1.0:
                flow_up = (
                    torch.nn.functional.interpolate(
                        flow_up, size=(height, width), mode="bilinear", align_corners=False
                    )
                    / self.scale
                )
            flow = flow_up[0].permute(1, 2, 0).detach().cpu().numpy()
        return flow.astype(np.float32)


def select_device(device: str = "auto") -> str:
    override = os.environ.get("RAFT_DEVICE")
    if override:
        return override
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def create_dense_flow_backend(device: str = "auto") -> DenseFlowBackend:
    raft_root = os.environ.get("RAFT_ROOT")
    raft_checkpoint = os.environ.get("RAFT_CHECKPOINT")
    device = select_device(device)
    if raft_root and raft_checkpoint:
        root = Path(raft_root).expanduser()
        checkpoint = Path(raft_checkpoint).expanduser()
        if root.exists() and checkpoint.exists():
            try:
                return OfficialRAFTBackend(root, checkpoint, device)
            except Exception as exc:  # pragma: no cover - depends on external repo
                print(f"RAFT adapter unavailable, falling back to Farneback: {exc}")
    return DenseFlowBackend()


def flow_to_rgb(flow: np.ndarray) -> np.ndarray:
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((*flow.shape[:2], 3), dtype=np.uint8)
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX), 0, 255).astype(
        np.uint8
    )
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def _to_tensor(frame: np.ndarray, device: torch.device) -> torch.Tensor:
    tensor = torch.from_numpy(frame).permute(2, 0, 1).float()[None]
    return tensor.to(device)
