# KOM6110 — Optical Flow Tracking Under Occlusion

Benchmark comparing three tracking pipelines on synthetic and real video under controlled occlusion.
- KLT+Kalman
- RAFT+Kalman
- OSTrack

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

For RAFT, point to the official repo and checkpoint:

```bash
export RAFT_ROOT=/path/to/RAFT
export RAFT_CHECKPOINT=/path/to/raft-things.pth
```

For OSTrack:

```bash
export OSTRACK_ROOT=/path/to/OSTrack
export OSTRACK_CONFIG=ostrack256
export OSTRACK_CHECKPOINT=/path/to/checkpoint.pth.tar
```

For real clips (OTB-100), place Jogging, Girl2, David3 sequences under `data/otb/`.

## How to run

**Single scenario** (saves video):
```bash
uv run tracking-benchmark run --occlusion 0.75 --camera shake --motion curved --frames 180 --seed 7 --save-video
```

**Full synthetic benchmark** — static targets (400 scenarios):
```bash
bash scripts/run_e1.sh
```

**Full synthetic benchmark** — dynamic targets (400 scenarios):
```bash
bash scripts/run_dynamic.sh
```

**Ablation runs:**
```bash
bash scripts/run_e2.sh
```

**Real clip evaluation** (Jogging, Girl2, David3):
```bash
bash scripts/run_e3.sh
```

**Run everything in order:**
```bash
bash scripts/run_all.sh
```

**Regenerate paper figures and tables:**
```bash
uv run python scripts/make_extra_assets.py
```

## Results

Outputs go into `results/` per experiment:
- `frame_metrics.csv` — per-frame IoU, occlusion ratio, visibility
- `summary.csv` — per-scenario aggregate metrics
- `predictions.json` — raw tracker predictions
- `iou_curves.png`, `tracking_view.mp4` — visualizations
