from __future__ import annotations

from pathlib import Path

import pandas as pd

from trackers.factory import default_tracker_names
from tracking_benchmark.visualization import PAPER_LABELS


def generate_plots(
    frame_metrics_csv: Path,
    summary_csv: Path,
    out_dir: Path,
    trackers: list[str] | None = None,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional plotting dependency
        print(f"Skipping plots because matplotlib is unavailable: {exc}")
        return []

    trackers = trackers or default_tracker_names()
    frames = pd.read_csv(frame_metrics_csv)
    frames = frames[frames["tracker"].isin(trackers)]
    summary = pd.read_csv(summary_csv)
    summary = summary[summary["tracker"].isin(trackers)]
    paths: list[Path] = []

    paths.append(_line_plot(plt, frames, "iou", "IoU", out_dir / "iou_curves.png", trackers))
    paths.append(
        _line_plot(
            plt, frames, "center_error", "Center Error", out_dir / "center_error_curves.png", trackers
        )
    )
    paths.append(
        _line_plot(
            plt, frames, "confidence", "Confidence", out_dir / "confidence_curves.png", trackers
        )
    )

    fig, ax = plt.subplots(figsize=(9, 4.8))
    summary.sort_values("occlusion_survival_rate", ascending=False).plot(
        x="tracker",
        y="occlusion_survival_rate",
        kind="bar",
        legend=False,
        ax=ax,
        color="#287c7a",
    )
    ax.set_xticklabels(
        [PAPER_LABELS.get(t, t) for t in summary.sort_values("occlusion_survival_rate", ascending=False)["tracker"]]
    )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recovery rate")
    ax.set_title("Occlusion Survival Rate")
    fig.tight_layout()
    recovery_path = out_dir / "recovery_rate.png"
    fig.savefig(recovery_path, dpi=150)
    plt.close(fig)
    paths.append(recovery_path)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ranking = summary.sort_values(["success_050", "mean_iou"], ascending=False)
    ax.axis("off")
    table = ax.table(
        cellText=ranking.round(3).values,
        colLabels=ranking.columns,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.35)
    fig.tight_layout()
    table_path = out_dir / "tracker_ranking_table.png"
    fig.savefig(table_path, dpi=150)
    plt.close(fig)
    paths.append(table_path)
    return paths


def _line_plot(
    plt,
    frames: pd.DataFrame,
    column: str,
    ylabel: str,
    path: Path,
    trackers: list[str],
) -> Path:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for tracker, group in frames.groupby("tracker"):
        if tracker not in trackers:
            continue
        label = PAPER_LABELS.get(tracker, tracker)
        ax.plot(group["frame"], group[column], label=label, linewidth=1.6)
    ax.set_xlabel("Frame")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} Over Time")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
