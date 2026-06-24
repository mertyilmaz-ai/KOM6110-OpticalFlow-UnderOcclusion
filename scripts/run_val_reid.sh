#!/bin/zsh
# Stage 1 gate: validate reid (+occl) across ALL cameras/motions under heavy/full
# occlusion. Non-destructive (writes to results/val_reid_default).
cd /Users/mertyilmaz/CODEWORKS/MERT/YTU/KOM6110-MachineLearning/Project/KOM6110-Project-OpticalFlow_v2
export RAFT_ROOT="$PWD/external/RAFT"
export RAFT_CHECKPOINT="$PWD/external/RAFT/models/raft-things.pth"
export RAFT_SCALE=0.5
export OSTRACK_ROOT="$PWD/external/OSTrack"
export OSTRACK_CHECKPOINT="$PWD/external/OSTrack/models/vitb_256_mae_ce_32x4_ep300/OSTrack_ep0300.pth.tar"
export OSTRACK_CONFIG=vitb_256_mae_ce_32x4_ep300
export PYTORCH_ENABLE_MPS_FALLBACK=1
echo "VAL_START $(date)"
uv run tracking-benchmark matrix --trials 3 --frames 180 --no-plots \
  --occlusions 0.75 1.0 \
  --trackers klt_reid raft_reid ostrack \
  --output-dir results/val_reid_default
echo "VAL_DONE code=$? $(date)"
