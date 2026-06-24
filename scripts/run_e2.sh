#!/bin/zsh
# Optional standalone ablation runs (not part of run_all.sh).
# the degradation. Baselines (full klt_kalman/raft_kalman/ostrack) are joined
# from E1 on the scenario key. Sub-matrix: 5 occ x {static,shake} x
# {linear,random} x 5 seeds = 100 scenarios.
set -e
cd /Users/mertyilmaz/CODEWORKS/MERT/YTU/KOM6110-MachineLearning/Project/KOM6110-Project-OpticalFlow_v2
export RAFT_ROOT="$PWD/external/RAFT"
export RAFT_CHECKPOINT="$PWD/external/RAFT/models/raft-things.pth"
export RAFT_SCALE=0.5
export OSTRACK_ROOT="$PWD/external/OSTrack"
export OSTRACK_CHECKPOINT="$PWD/external/OSTrack/models/vitb_256_mae_ce_32x4_ep300/OSTrack_ep0300.pth.tar"
export OSTRACK_CONFIG=vitb_256_mae_ce_32x4_ep300
export PYTORCH_ENABLE_MPS_FALLBACK=1

echo "=== E2 ablations: start $(date +%H:%M) ==="
uv run tracking-benchmark matrix --trials 5 --frames 180 --no-plots \
  --cameras static shake --motions linear random \
  --trackers klt_plain klt_occl klt_nocoast raft_plain raft_occl raft_nocoast raft_fb ostrack_kalman \
  --output-dir results/e2_ablate
echo "=== E2 ablations done $(date +%H:%M) ==="

echo "=== E2-long (full occlusion, 240 frames, doubled dwell): start $(date +%H:%M) ==="
uv run tracking-benchmark matrix --trials 5 --frames 240 --no-plots \
  --long-occlusion --occlusions 1.0 \
  --cameras static shake --motions linear random \
  --trackers klt_plain klt_occl klt_kalman raft_plain raft_occl raft_kalman ostrack \
  --output-dir results/e2_long
echo "=== E2-long done $(date +%H:%M) ==="
echo "E2_ALL_DONE"
