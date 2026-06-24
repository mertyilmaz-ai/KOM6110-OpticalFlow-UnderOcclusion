"""Generate the cross-domain table, synthetic+real IoU timelines, rigid-vs-dynamic
degradation overlay, and speed table for the 3-pipeline paper.

Run after the rigid (results/e1_main), dynamic (results/e1_dynamic), and real
(results/e3_real) runs exist:
    uv run python scripts/make_extra_assets.py
Outputs into paper_assets/x/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from analysis import figures

PIPES = ["klt_kalman", "raft_kalman", "ostrack"]
LABEL = {"klt_kalman": "KLT+Kalman", "raft_kalman": "RAFT+Kalman", "ostrack": "OSTrack"}
OUT = Path("paper_assets/x")


def _visible_success(frame_csv: Path, trackers=PIPES) -> dict[str, float]:
    df = pd.read_csv(frame_csv)
    v = df[df["visible"] == 1]
    return {t: float((v[v["tracker"] == t]["iou"] > 0.5).mean()) for t in trackers}


def cross_domain_table() -> None:
    cols = {
        "Syn-rigid": _visible_success(Path("results/e1_main/frame_metrics_all.csv")),
        "Syn-dynamic": _visible_success(Path("results/e1_dynamic/frame_metrics_all.csv")),
    }
    for clip in ["Jogging", "Girl2", "David3"]:
        cols[clip] = _visible_success(Path(f"results/e3_real/{clip}/frame_metrics.csv"))
    rows = []
    for p in PIPES:
        row = {"Pipeline": LABEL[p]}
        row.update({c: round(cols[c].get(p, float("nan")), 2) for c in cols})
        rows.append(row)
    figures.latex_table(
        pd.DataFrame(rows),
        OUT / "table_crossdomain.tex",
        caption=(
            "Success rate (IoU$>$0.5, visible frames) across domains. The flow "
            "pipelines look strong only on the rigid synthetic target; OSTrack is "
            "consistent on synthetic-dynamic and all real clips."
        ),
        label="tab:crossdomain",
    )


def degradation_overlay() -> None:
    figures.set_ieee_style()
    rigid = pd.read_csv("results/e1_main/summary_all.csv")
    dyn = pd.read_csv("results/e1_dynamic/summary_all.csv")
    fig, ax = plt.subplots(figsize=(figures.COL_WIDTH, 2.6))
    for df, style, tag in [(rigid, "-", "rigid"), (dyn, "--", "dynamic")]:
        g = df.groupby(["tracker", "occlusion"]).success_050.mean().reset_index()
        for t in PIPES:
            s = g[g.tracker == t]
            ax.plot(s.occlusion, s.success_050, style, color=figures.tracker_color(t),
                    label=f"{LABEL[t]} ({tag})")
    ax.set_xlabel("Occlusion level")
    ax.set_ylabel("Success rate (IoU > 0.5)")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=5, ncol=2)
    figures._save(fig, OUT / "fig_degradation_overlay")


def timelines() -> None:
    figures.set_ieee_style()
    # all three real clips, stacked, each with its own occlusion windows shaded
    clips = ["David3", "Girl2", "Jogging"]
    fig, axes = plt.subplots(
        len(clips), 1, figsize=(figures.COL_WIDTH, 5.4), sharex=False
    )
    for i, (ax, clip) in enumerate(zip(axes, clips)):
        df = pd.read_csv(f"results/e3_real/{clip}/frame_metrics.csv")
        one = df[df["tracker"] == "ostrack"].sort_values("frame")
        occ = one.loc[one["occlusion_ratio"] >= 0.25, "frame"].tolist()
        runs: list[list[int]] = []
        for f in sorted(occ):
            if runs and f <= runs[-1][1] + 1:
                runs[-1][1] = f
            else:
                runs.append([f, f])
        for j, (s, e) in enumerate(runs):
            ax.axvspan(s, e, color="gray", alpha=0.25,
                       label="GT occlusion" if j == 0 else None)
        for t in PIPES:
            figures.plot_tracker_iou(ax, df, t, label=LABEL[t])
        ax.set_ylim(-0.03, 1.02)
        ax.set_ylabel("IoU")
        ax.set_title(clip, fontsize=7, loc="left", pad=6)
        if i < len(clips) - 1:
            ax.tick_params(axis="x", labelbottom=False)
    axes[-1].set_xlabel("Frame")
    axes[0].legend(ncol=4, fontsize=5, loc="lower left")
    fig.subplots_adjust(hspace=0.55, top=0.98, bottom=0.08, left=0.14, right=0.98)
    figures._save(fig, OUT / "fig_timeline_real")
    # synthetic-dynamic: a representative full-occlusion scenario
    fm = pd.read_csv("results/e1_dynamic/frame_metrics_all.csv")
    cand = fm[fm.scenario.str.startswith("occ100_shake")].scenario.unique()
    if len(cand):
        figures.iou_timeline(fm, cand[0], OUT / "fig_timeline_syn", trackers=PIPES)


def per_occlusion_tables() -> None:
    for tag, csv in [
        ("rigid", "results/e1_main/frame_metrics_all.csv"),
        ("dynamic", "results/e1_dynamic/frame_metrics_all.csv"),
    ]:
        fm = pd.read_csv(csv)
        v = fm[fm["visible"] == 1]
        rows = []
        for occ in sorted(v["occlusion"].unique()):
            row = {"Occlusion": f"{occ:.2f}"}
            for p in PIPES:
                g = v[(v["occlusion"] == occ) & (v["tracker"] == p)]
                row[LABEL[p]] = round(float((g["iou"] > 0.5).mean()), 2)
            rows.append(row)
        figures.latex_table(
            pd.DataFrame(rows),
            OUT / f"table_perocc_{tag}.tex",
            caption=(
                f"Visible-frame success (IoU$>$0.5) vs.\\ occlusion level, "
                f"{tag} target."
            ),
            label=f"tab:perocc_{tag}",
        )


def speed_table() -> None:
    scan = pd.read_csv("paper_assets/prediction_scan.csv")  # from analyze of e1_main
    rows = []
    for p in PIPES:
        ms = scan[scan.tracker == p]["ms_mean"].mean()
        rows.append({"Pipeline": LABEL[p], "ms/frame": round(ms, 1), "fps": round(1000.0 / ms, 1)})
    figures.latex_table(
        pd.DataFrame(rows),
        OUT / "table_speed.tex",
        caption="Per-frame runtime on Apple-silicon MPS (KLT on CPU).",
        label="tab:speed",
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (cross_domain_table, degradation_overlay, timelines, per_occlusion_tables, speed_table):
        try:
            fn()
            print(f"ok: {fn.__name__}")
        except FileNotFoundError as exc:
            print(f"skip {fn.__name__}: {exc}")


if __name__ == "__main__":
    main()
