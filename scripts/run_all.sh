#!/bin/zsh
# Tracking-only re-run: E1 rigid -> E3 real (no dynamic matrix, no paper asset generation).
# For the full paper pipeline use: zsh scripts/run_paper.sh
cd /Users/mertyilmaz/CODEWORKS/MERT/YTU/KOM6110-MachineLearning/Project/KOM6110-Project-OpticalFlow_v2
export PYTHONUNBUFFERED=1
echo "RUN_ALL_START $(date)"
echo "=== [1/2] E1 rigid ==="
zsh scripts/run_e1.sh
echo "=== [2/2] E3 real ==="
zsh scripts/run_e3.sh
code=$?
echo "RUN_ALL_DONE code=$code $(date)"
