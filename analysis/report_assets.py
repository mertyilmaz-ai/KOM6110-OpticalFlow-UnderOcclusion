from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis import figures
from analysis.aggregate import load_results, phase_metrics, scan_predictions
from analysis.sanity import run_sanity_checks
from analysis.stats import ablation_table, mean_std

# Ablation: each stripped/extra variant vs the full default pipeline. The full
# pipeline (klt_kalman/raft_kalman) is the occlusion-robust default; the deltas
# below are (variant - full), so plain/occl/nocoast come out negative -- i.e.
# removing a mechanism degrades the pipeline.
ABLATION_PAIRS = {
    "klt_plain": "klt_kalman",
    "klt_occl": "klt_kalman",
    "klt_nocoast": "klt_kalman",
    "raft_plain": "raft_kalman",
    "raft_occl": "raft_kalman",
    "raft_nocoast": "raft_kalman",
    "raft_fb": "raft_kalman",
    "ostrack_kalman": "ostrack",
}

ABLATION_METRICS = ["success_050", "mean_iou", "occlusion_survival_rate"]


def generate_all(
    result_dirs: list[Path],
    out_dir: Path,
    expect_official: bool = True,
) -> list[Path]:
    """Produce every figure/table the given results support; skip the rest."""
    figures.set_ieee_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    produced: list[Path] = []
    notes = run_sanity_checks(result_dirs, expect_official=expect_official)
    for note in notes:
        print(note)

    summary_df, frames_df = load_results(result_dirs)
    summary_df["occlusion"] = pd.to_numeric(summary_df["occlusion"], errors="coerce")
    pred_df = scan_predictions(result_dirs)
    trackers = set(summary_df["tracker"].unique())

    if summary_df["occlusion"].nunique() > 1:
        produced += figures.degradation_curves(summary_df, out_dir / "fig_degradation_success")
        produced += figures.degradation_curves(
            summary_df,
            out_dir / "fig_degradation_survival",
            metric="occlusion_survival_rate",
            ylabel="Occlusion survival rate",
        )
    if summary_df["camera"].nunique() > 1:
        produced += figures.grouped_bars(summary_df, out_dir / "fig_camera_iou")
    if summary_df["motion"].nunique() > 1:
        produced += figures.grouped_bars(
            summary_df,
            out_dir / "fig_motion_survival",
            group_col="motion",
            metric="occlusion_survival_rate",
            ylabel="Occlusion survival rate",
        )

    scenario = _representative_scenario(frames_df)
    if scenario is not None:
        produced += figures.iou_timeline(frames_df, scenario, out_dir / "fig_timeline")
        scenario_dir = _find_scenario_dir(result_dirs, scenario)
        if scenario_dir is not None:
            produced.append(
                figures.detection_timeline(
                    scenario_dir, out_dir / "fig_detection", sorted(trackers)
                )[1]
            )

    merged = pred_df.merge(summary_df, on=["scenario", "tracker"], how="inner")
    if "ms_mean" in merged and merged["ms_mean"].notna().any():
        produced += figures.runtime_scatter(merged, out_dir / "fig_runtime")
        runtime = (
            merged.groupby("tracker")
            .agg(ms_mean=("ms_mean", "mean"), success_050=("success_050", "mean"))
            .reset_index()
        )
        runtime["fps"] = 1000.0 / runtime["ms_mean"]
        produced.append(
            figures.latex_table(
                runtime,
                out_dir / "table_runtime.tex",
                caption="Runtime and accuracy per tracker configuration.",
                label="tab:runtime",
            )
        )

    main = mean_std(summary_df, "success_050")
    main = main.merge(mean_std(summary_df, "mean_iou"), on=["tracker", "occlusion", "n"])
    main = main.merge(
        mean_std(summary_df, "occlusion_survival_rate"), on=["tracker", "occlusion", "n"]
    )
    produced.append(
        figures.latex_table(
            main,
            out_dir / "table_main_results.tex",
            caption="Tracking metrics per occlusion level (mean over scenarios).",
            label="tab:main",
        )
    )

    pairs = [(v, b) for v, b in ABLATION_PAIRS.items() if v in trackers and b in trackers]
    if pairs:
        table = ablation_table(summary_df, pairs, ABLATION_METRICS)
        produced.append(
            figures.latex_table(
                table,
                out_dir / "table_ablations.tex",
                caption=(
                    "Ablation deltas (variant minus baseline) with "
                    "Holm-corrected Wilcoxon p-values on paired scenarios."
                ),
                label="tab:ablations",
            )
        )
        table.to_csv(out_dir / "table_ablations.csv", index=False)

    phases = phase_metrics(frames_df)
    phases.to_csv(out_dir / "phase_metrics.csv", index=False)
    summary_df.to_csv(out_dir / "summary_combined.csv", index=False)
    pred_df.to_csv(out_dir / "prediction_scan.csv", index=False)
    det = pred_df[pred_df["det_recall"].notna()] if "det_recall" in pred_df else pd.DataFrame()
    if len(det):
        det_table = (
            det.groupby("tracker")
            .agg(
                det_precision=("det_precision", "mean"),
                det_recall=("det_recall", "mean"),
                det_lead_frames=("det_lead", "mean"),
            )
            .reset_index()
        )
        produced.append(
            figures.latex_table(
                det_table,
                out_dir / "table_detection.tex",
                caption="Occlusion detection quality vs ground truth.",
                label="tab:detection",
            )
        )
    print(f"wrote {len(produced)} artifacts to {out_dir}")
    return produced


def _representative_scenario(frames_df: pd.DataFrame) -> str | None:
    """Prefer a 75%-occlusion shake/curved scenario; else any occluded one."""
    candidates = frames_df[frames_df["occlusion_ratio"] >= 0.25]["scenario"].unique()
    if len(candidates) == 0:
        return None
    for scenario in candidates:
        if "occ075" in scenario and "shake" in scenario and "curved" in scenario:
            return scenario
    for scenario in candidates:
        if "occ075" in scenario:
            return scenario
    return candidates[0]


def _find_scenario_dir(result_dirs: list[Path], scenario: str) -> Path | None:
    for result_dir in result_dirs:
        candidate = Path(result_dir) / scenario
        if (candidate / "predictions.json").exists():
            return candidate
    return None
