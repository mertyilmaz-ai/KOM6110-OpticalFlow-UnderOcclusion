#!/bin/zsh
cd /Users/mertyilmaz/CODEWORKS/MERT/YTU/KOM6110-MachineLearning/Project/KOM6110-Project-OpticalFlow_v2
export PYTHONUNBUFFERED=1
export RAFT_ROOT="$PWD/external/RAFT"
export RAFT_CHECKPOINT="$PWD/external/RAFT/models/raft-things.pth"
export RAFT_SCALE=0.5
export OSTRACK_ROOT="$PWD/external/OSTrack"
export OSTRACK_CHECKPOINT="$PWD/external/OSTrack/models/vitb_256_mae_ce_32x4_ep300/OSTrack_ep0300.pth.tar"
export OSTRACK_CONFIG=vitb_256_mae_ce_32x4_ep300
export PYTORCH_ENABLE_MPS_FALLBACK=1
echo "E1 rigid matrix start $(date +%H:%M)"
uv run tracking-benchmark matrix --trials 5 --frames 180 --no-plots \
  --trackers klt_kalman raft_kalman ostrack \
  --output-dir results/e1_main
echo "E1 rigid done $(date +%H:%M)"
