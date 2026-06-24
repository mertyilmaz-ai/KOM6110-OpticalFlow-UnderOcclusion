from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.stats import bootstrap_ci
from tracking_benchmark.visualization import COLORS

FULL_WIDTH = 7.16  # IEEE double-column inches
COL_WIDTH = 3.5  # IEEE single-column inches


def set_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "figure.dpi": 200,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "lines.linewidth": 1.2,
        }
    )


def tracker_color(name: str) -> tuple[float, float, float]:
    rgb = COLORS.get(name, (120, 120, 120))
    return tuple(v / 255.0 for v in rgb)


# Distinct styles keep overlapping IoU traces readable when several pipelines fail
# to zero during the same occlusion window.
TRACKER_LINE_STYLE: dict[str, dict[str, float | str]] = {
    "klt_kalman": {"linestyle": "-", "linewidth": 1.4, "zorder": 3},
    "raft_kalman": {"linestyle": "--", "linewidth": 1.2, "zorder": 2},
    "ostrack": {"linestyle": "-.", "linewidth": 1.2, "zorder": 1},
}


def plot_tracker_iou(
    ax: plt.Axes,
    frames: pd.DataFrame,
    tracker: str,
    label: str | None = None,
) -> None:
    """Per-frame IoU for one tracker with linestyle/z-order tuned for overlap."""
    style = TRACKER_LINE_STYLE.get(
        tracker, {"linestyle": "-", "linewidth": 1.2, "zorder": 1}
    )
    track = frames[frames["tracker"] == tracker].sort_values("frame")
    ax.plot(
        track["frame"],
        track["iou"],
        color=tracker_color(tracker),
        label=label or tracker,
        **style,
    )


def _save(fig: plt.Figure, out: Path) -> list[Path]:
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in (".pdf", ".png"):
        path = out.with_suffix(suffix)
        fig.savefig(path)
        paths.append(path)
    plt.close(fig)
    return paths


def degradation_curves(
    summary_df: pd.DataFrame,
    out: Path,
    metric: str = "success_050",
    ylabel: str = "Success rate (IoU > 0.5)",
) -> list[Path]:
    """Metric vs occlusion level per tracker with bootstrap CI bands."""
    fig, ax = plt.subplots(figsize=(COL_WIDTH, 2.4))
    for tracker, group in summary_df.groupby("tracker"):
        levels = sorted(group["occlusion"].unique())
        means, lows, highs = [], [], []
        for level in levels:
            values = group.loc[group["occlusion"] == level, metric].to_numpy(dtype=float)
            means.append(np.nanmean(values))
            lo, hi = bootstrap_ci(values)
            lows.append(lo)
            highs.append(hi)
        color = tracker_color(tracker)
        ax.plot(levels, means, marker="o", markersize=3, label=tracker, color=color)
        ax.fill_between(levels, lows, highs, alpha=0.15, color=color)
    ax.set_xlabel("Occlusion level")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.02)
    ax.legend()
    return _save(fig, out)


def grouped_bars(
    summary_df: pd.DataFrame,
    out: Path,
    group_col: str = "camera",
    metric: str = "mean_iou",
    ylabel: str = "Mean IoU",
) -> list[Path]:
    """Per-factor grouped bars (e.g. camera mode or motion model) per tracker."""
    trackers = list(summary_df["tracker"].unique())
    groups = sorted(summary_df[group_col].unique())
    width = 0.8 / len(trackers)
    fig, ax = plt.subplots(figsize=(COL_WIDTH, 2.4))
    x = np.arange(len(groups))
    for i, tracker in enumerate(trackers):
        sub = summary_df[summary_df["tracker"] == tracker]
        means = [sub.loc[sub[group_col] == g, metric].mean() for g in groups]
        stds = [sub.loc[sub[group_col] == g, metric].std() for g in groups]
        ax.bar(
            x + i * width,
            means,
            width,
            yerr=stds,
            capsize=2,
            label=tracker,
            color=tracker_color(tracker),
            error_kw={"linewidth": 0.8},
        )
    ax.set_xticks(x + width * (len(trackers) - 1) / 2)
    ax.set_xticklabels(groups)
    ax.set_xlabel(group_col.replace("_", " "))
    ax.set_ylabel(ylabel)
    ax.legend()
    return _save(fig, out)


def iou_timeline(
    frames_df: pd.DataFrame,
    scenario: str,
    out: Path,
    trackers: list[str] | None = None,
) -> list[Path]:
    """Per-frame IoU for one scenario with the GT occlusion window shaded."""
    sub = frames_df[frames_df["scenario"] == scenario]
    trackers = trackers or sorted(sub["tracker"].unique())
    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 2.2))
    one = sub[sub["tracker"] == trackers[0]].sort_values("frame")
    occ_frames = one.loc[one["occlusion_ratio"] >= 0.25, "frame"].tolist()
    # Shade each contiguous occlusion window separately -- a clip can have
    # several (e.g. a target that passes the same occluders out and back).
    runs: list[list[int]] = []
    for f in sorted(occ_frames):
        if runs and f <= runs[-1][1] + 1:
            runs[-1][1] = f
        else:
            runs.append([f, f])
    for i, (start, end) in enumerate(runs):
        ax.axvspan(
            start, end, color="gray", alpha=0.25,
            label="GT occlusion" if i == 0 else None,
        )
    for tracker in trackers:
        plot_tracker_iou(ax, sub, tracker)
    ax.set_xlabel("Frame")
    ax.set_ylabel("IoU")
    ax.set_ylim(-0.03, 1.02)
    ax.set_title(scenario, fontsize=7)
    ax.legend(ncol=min(5, len(trackers) + 1))
    return _save(fig, out)


def detection_timeline(scenario_dir: Path, out: Path, trackers: list[str]) -> list[Path]:
    """Detected-occlusion flags vs ground-truth occlusion for one scenario."""
    gt = json.loads((scenario_dir / "ground_truth.json").read_text())
    preds = json.loads((scenario_dir / "predictions.json").read_text())
    fig, ax = plt.subplots(figsize=(COL_WIDTH, 2.0))
    frames = [g["frame"] for g in gt]
    truth = [1.0 if g["occlusion_ratio"] >= 0.25 else 0.0 for g in gt]
    ax.fill_between(frames, 0, truth, step="mid", alpha=0.25, color="gray", label="GT occlusion")
    for offset, tracker in enumerate(trackers, start=1):
        rows = [r for r in preds.get(tracker, []) if not r.get("initialized")]
        if not rows or "occluded" not in rows[0]:
            continue
        level = [offset * 0.12 if r.get("occluded") else np.nan for r in rows]
        ax.plot(
            [r["frame"] for r in rows],
            level,
            "|",
            markersize=4,
            label=f"{tracker} detected",
            color=tracker_color(tracker),
        )
    ax.set_xlabel("Frame")
    ax.set_yticks([])
    ax.legend(fontsize=6)
    return _save(fig, out)


def runtime_scatter(merged: pd.DataFrame, out: Path) -> list[Path]:
    """Accuracy vs runtime; expects columns tracker, ms_mean, success_050."""
    fig, ax = plt.subplots(figsize=(COL_WIDTH, 2.4))
    for tracker, group in merged.groupby("tracker"):
        ax.scatter(
            group["ms_mean"].mean(),
            group["success_050"].mean(),
            label=tracker,
            color=tracker_color(tracker),
            s=24,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Runtime (ms/frame, log scale)")
    ax.set_ylabel("Success rate (IoU > 0.5)")
    ax.legend(fontsize=6)
    return _save(fig, out)


def filmstrip(
    images: list[np.ndarray],
    labels: list[str],
    out: Path,
) -> list[Path]:
    """Horizontal strip of annotated frames (already-drawn RGB arrays)."""
    fig, axes = plt.subplots(
        1, len(images), figsize=(FULL_WIDTH, FULL_WIDTH / len(images) * 0.62)
    )
    if len(images) == 1:
        axes = [axes]
    for ax, image, label in zip(axes, images, labels):
        ax.imshow(image)
        ax.set_title(label, fontsize=6)
        ax.axis("off")
        ax.grid(False)
    fig.subplots_adjust(wspace=0.02)
    return _save(fig, out)


def latex_table(df: pd.DataFrame, out: Path, caption: str = "", label: str = "") -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    body = df.to_latex(index=False, float_format="%.3f", na_rep="--", escape=True)
    # IEEE column is narrow; let LaTeX scale wide tabulars down to fit.
    body = "\\resizebox{\\columnwidth}{!}{%\n" + body.rstrip() + "}\n"
    text = body
    if caption or label:
        text = (
            "\\begin{table}[t]\n\\centering\n"
            + (f"\\caption{{{caption}}}\n" if caption else "")
            + (f"\\label{{{label}}}\n" if label else "")
            + body
            + "\\end{table}\n"
        )
    out.write_text(text, encoding="utf-8")
    return out
