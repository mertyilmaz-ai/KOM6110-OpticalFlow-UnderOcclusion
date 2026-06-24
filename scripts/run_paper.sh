#!/bin/zsh
# Full paper pipeline: E1 rigid + E1 dynamic + E3 real, then analyze + paper assets.
# Ablation numbers in the paper come from existing paper_assets/ (optional: scripts/run_e2.sh).
set -e
cd /Users/mertyilmaz/CODEWORKS/MERT/YTU/KOM6110-MachineLearning/Project/KOM6110-Project-OpticalFlow_v2
export PYTHONUNBUFFERED=1

echo "PAPER_RUN_START $(date)"
echo "=== [1/5] E1 rigid (results/e1_main) ==="
zsh scripts/run_e1.sh

echo "=== [2/5] E1 dynamic (results/e1_dynamic) ==="
zsh scripts/run_dynamic.sh

echo "=== [3/5] E3 real clips (results/e3_real) ==="
zsh scripts/run_e3.sh

echo "=== [4/5] Analyze E1 main -> paper_assets/ ==="
uv run tracking-benchmark analyze --results-dirs results/e1_main --out paper_assets

echo "=== [5/5] Extra tables/figures -> paper_assets/x/ ==="
uv run python scripts/make_extra_assets.py

echo "PAPER_RUN_DONE $(date)"
echo "Recompile the PDF: cd report && pdflatex main.tex"
