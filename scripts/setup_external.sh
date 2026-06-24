#!/bin/zsh
# Set up third-party backends (official RAFT and OSTrack) under external/.
# Idempotent: skips anything already present.
set -e
cd "$(dirname "$0")/.."

# --- RAFT ---
if [ ! -d external/RAFT ]; then
    git clone --depth 1 https://github.com/princeton-vl/RAFT.git external/RAFT
fi
if [ ! -f external/RAFT/models/raft-things.pth ]; then
    (cd external/RAFT \
        && curl -L -o models.zip "https://dl.dropboxusercontent.com/s/4j4z58wuv8o0mfz/models.zip" \
        && unzip -o models.zip && rm models.zip)
fi

# --- OSTrack ---
if [ ! -d external/OSTrack ]; then
    git clone --depth 1 https://github.com/botaoye/OSTrack.git external/OSTrack
    # macOS/MPS compatibility: device-aware .to() instead of .cuda(),
    # torch._six removal, optional visdom import.
    git -C external/OSTrack apply ../../patches/ostrack-mps.patch
fi
if [ ! -f external/OSTrack/lib/test/evaluation/local.py ]; then
    (cd external/OSTrack && uv run python -c "
import sys, os
sys.path.insert(0, '.')
from lib.test.evaluation.environment import create_default_local_file_ITP_test
root = os.path.abspath('.')
create_default_local_file_ITP_test(root, os.path.join(root, 'data'), os.path.join(root, 'output'))
")
fi
if [ ! -f external/OSTrack/models/vitb_256_mae_ce_32x4_ep300/OSTrack_ep0300.pth.tar ]; then
    mkdir -p external/OSTrack/models/vitb_256_mae_ce_32x4_ep300
    uv run --with gdown gdown --continue 1dySfPrSk-knAEo0lTXqZ1kMk3BCvVofV \
        -O external/OSTrack/models/vitb_256_mae_ce_32x4_ep300/OSTrack_ep0300.pth.tar
fi

echo "External backends ready. Environment for benchmark runs:"
echo "  export RAFT_ROOT=\$PWD/external/RAFT"
echo "  export RAFT_CHECKPOINT=\$PWD/external/RAFT/models/raft-things.pth"
echo "  export RAFT_SCALE=0.5"
echo "  export OSTRACK_ROOT=\$PWD/external/OSTrack"
echo "  export OSTRACK_CHECKPOINT=\$PWD/external/OSTrack/models/vitb_256_mae_ce_32x4_ep300/OSTrack_ep0300.pth.tar"
echo "  export OSTRACK_CONFIG=vitb_256_mae_ce_32x4_ep300"
echo "  export PYTORCH_ENABLE_MPS_FALLBACK=1"
