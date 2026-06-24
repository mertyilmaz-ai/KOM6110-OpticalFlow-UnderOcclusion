#!/bin/zsh
# E3: real OTB clips. Full default pipelines vs the stripped plain baseline,
# plus OSTrack. Launch detached under caffeinate.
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

TRACKERS=(klt_kalman raft_kalman ostrack)

echo "=== E3 Jogging-1: start $(date +%H:%M) ==="
uv run tracking-benchmark real --sequence data/otb/Jogging \
  --gt-file groundtruth_rect.1.txt \
  --trackers $TRACKERS --save-video --output-dir results/e3_real
echo "=== E3 Girl2: start $(date +%H:%M) ==="
uv run tracking-benchmark real --sequence data/otb/Girl2 \
  --trackers $TRACKERS --save-video --output-dir results/e3_real
echo "=== E3 David3: start $(date +%H:%M) ==="
uv run tracking-benchmark real --sequence data/otb/David3 \
  --trackers $TRACKERS --save-video --output-dir results/e3_real
echo "=== E3 done $(date +%H:%M) ==="
echo "E3_ALL_DONE"
