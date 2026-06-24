from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from analysis.aggregate import SCENARIO_KEY


def mean_std(
    summary_df: pd.DataFrame,
    metric: str,
    by: list[str] | None = None,
) -> pd.DataFrame:
    by = by or ["tracker", "occlusion"]
    grouped = summary_df.groupby(by)[metric]
    out = grouped.agg(["mean", "std", "count"]).reset_index()
    out.columns = by + [f"{metric}_mean", f"{metric}_std", "n"]
    return out


def bootstrap_ci(
    values: np.ndarray,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_resamples, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_comparison(
    summary_df: pd.DataFrame,
    tracker_a: str,
    tracker_b: str,
    metric: str,
) -> dict:
    """Wilcoxon signed-rank between two trackers paired on the scenario key.

    Reports the *mean* paired difference as the effect size. Several metrics
    here (notably occlusion_survival_rate) are binary per scenario, so the
    median paired difference is 0 whenever fewer than half the scenarios flip,
    which understates real effects that the Wilcoxon test still detects; the
    mean equals the difference of group means and matches the per-cell means
    reported in the text.
    """
    key = [k for k in SCENARIO_KEY if k in summary_df.columns]
    a = summary_df[summary_df["tracker"] == tracker_a].set_index(key)[metric]
    b = summary_df[summary_df["tracker"] == tracker_b].set_index(key)[metric]
    joined = pd.concat([a, b], axis=1, join="inner", keys=["a", "b"]).dropna()
    if len(joined) < 5:
        return {"n": len(joined), "p": None, "mean_diff": None, "median_diff": None}
    diff = joined["a"] - joined["b"]
    if np.allclose(diff, 0):
        return {"n": len(joined), "p": 1.0, "mean_diff": 0.0, "median_diff": 0.0}
    result = scipy_stats.wilcoxon(joined["a"], joined["b"], zero_method="wilcox")
    return {
        "n": len(joined),
        "p": float(result.pvalue),
        "mean_diff": float(diff.mean()),
        "median_diff": float(diff.median()),
    }


def holm_correction(pvalues: list[float | None]) -> list[float | None]:
    """Holm-Bonferroni step-down correction; preserves None entries."""
    indexed = [(i, p) for i, p in enumerate(pvalues) if p is not None]
    m = len(indexed)
    corrected: list[float | None] = [None] * len(pvalues)
    prev = 0.0
    for rank, (i, p) in enumerate(sorted(indexed, key=lambda ip: ip[1])):
        adj = min(1.0, max(prev, (m - rank) * p))
        corrected[i] = adj
        prev = adj
    return corrected


def ablation_table(
    summary_df: pd.DataFrame,
    pairs: list[tuple[str, str]],
    metrics: list[str],
) -> pd.DataFrame:
    """Paired deltas (variant minus baseline) with Holm-corrected Wilcoxon p.

    The reported effect size is the mean paired difference; see
    ``paired_comparison`` for why the median is unsuitable for the binary
    survival metric.
    """
    rows = []
    for variant, baseline in pairs:
        for metric in metrics:
            comp = paired_comparison(summary_df, variant, baseline, metric)
            rows.append(
                {
                    "variant": variant,
                    "baseline": baseline,
                    "metric": metric,
                    "n": comp["n"],
                    "mean_diff": comp["mean_diff"],
                    "p_raw": comp["p"],
                }
            )
    table = pd.DataFrame(rows)
    table["p_holm"] = holm_correction(list(table["p_raw"]))
    return table
