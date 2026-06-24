#!/bin/zsh
# Dynamic-target re-run: the 3 pipelines on the full matrix (e1_dynamic) only.
# Optional ablation: scripts/run_e2.sh or a dedicated e2_dynamic command.
set -e
cd /Users/mertyilmaz/CODEWORKS/MERT/YTU/KOM6110-MachineLearning/Project/KOM6110-Project-OpticalFlow_v2
export PYTHONUNBUFFERED=1
export RAFT_ROOT="$PWD/external/RAFT"
export RAFT_CHECKPOINT="$PWD/external/RAFT/models/raft-things.pth"
export RAFT_SCALE=0.5
export OSTRACK_ROOT="$PWD/external/OSTrack"
export OSTRACK_CHECKPOINT="$PWD/external/OSTrack/models/vitb_256_mae_ce_32x4_ep300/OSTrack_ep0300.pth.tar"
export OSTRACK_CONFIG=vitb_256_mae_ce_32x4_ep300
export PYTORCH_ENABLE_MPS_FALLBACK=1

echo "DYN_START $(date)"
echo "=== E1-dynamic (3 pipelines, full matrix): $(date +%H:%M) ==="
uv run tracking-benchmark matrix --trials 5 --frames 180 --no-plots \
  --target-dynamics dynamic \
  --trackers klt_kalman raft_kalman ostrack \
  --output-dir results/e1_dynamic
echo "DYN_DONE code=$? $(date)"
