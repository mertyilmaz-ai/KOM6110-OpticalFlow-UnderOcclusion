from __future__ import annotations

import argparse
from pathlib import Path

from experiments.runner import ExperimentRunner
from trackers import default_tracker_names, tracker_names
from tracking_benchmark.types import CameraMode, MotionModel, ScenarioConfig, TargetDynamics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synthetic object tracking benchmark under occlusion and camera motion."
    )
    subparsers = parser.add_subparsers(dest="command")

    run = subparsers.add_parser("run", help="Run one scenario.")
    run.add_argument("--occlusion", type=float, default=0.5, choices=[0.0, 0.25, 0.5, 0.75, 1.0])
    run.add_argument("--camera", choices=[m.value for m in CameraMode], default="static")
    run.add_argument("--motion", choices=[m.value for m in MotionModel], default="linear")
    run.add_argument("--frames", type=int, default=120)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument(
        "--target-dynamics", choices=[d.value for d in TargetDynamics], default="rigid"
    )
    run.add_argument("--long-occlusion", action="store_true")
    run.add_argument("--output-dir", type=Path, default=Path("results"))
    run.add_argument(
        "--trackers", nargs="+", default=default_tracker_names(), choices=tracker_names()
    )
    run.add_argument("--live", action="store_true")
    run.add_argument("--save-video", action="store_true")

    matrix = subparsers.add_parser("matrix", help="Run the full experiment matrix.")
    matrix.add_argument("--trials", type=int, default=20)
    matrix.add_argument("--frames", type=int, default=180)
    matrix.add_argument(
        "--occlusions",
        nargs="+",
        type=float,
        default=None,
        help="Occlusion levels to sweep (default: 0.0 0.25 0.5 0.75 1.0).",
    )
    matrix.add_argument(
        "--cameras",
        nargs="+",
        choices=[m.value for m in CameraMode],
        default=None,
        help="Camera modes to sweep (default: all).",
    )
    matrix.add_argument(
        "--motions",
        nargs="+",
        choices=[m.value for m in MotionModel],
        default=None,
        help="Motion models to sweep (default: all).",
    )
    matrix.add_argument("--long-occlusion", action="store_true")
    matrix.add_argument(
        "--target-dynamics", choices=[d.value for d in TargetDynamics], default="rigid"
    )
    matrix.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip per-scenario plot PNGs (matrix-level aggregates are still produced).",
    )
    matrix.add_argument("--output-dir", type=Path, default=Path("results"))
    matrix.add_argument(
        "--trackers", nargs="+", default=default_tracker_names(), choices=tracker_names()
    )
    matrix.add_argument("--save-video", action="store_true")

    smoke = subparsers.add_parser("smoke", help="Run a short benchmark sanity check.")
    smoke.add_argument("--output-dir", type=Path, default=Path("results/smoke"))
    smoke.add_argument("--frames", type=int, default=45)

    analyze = subparsers.add_parser("analyze", help="Generate report figures and tables.")
    analyze.add_argument("--results-dirs", nargs="+", type=Path, required=True)
    analyze.add_argument("--out", type=Path, default=Path("paper_assets"))
    analyze.add_argument(
        "--allow-fallback-backends",
        action="store_true",
        help="Skip the official-backend sanity gate (for dev runs).",
    )

    real = subparsers.add_parser("real", help="Run trackers on a real sequence or video.")
    source = real.add_mutually_exclusive_group(required=True)
    source.add_argument("--sequence", type=Path, help="OTB-style sequence directory.")
    source.add_argument("--video", type=Path, help="Raw video file (needs --bbox).")
    real.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("X", "Y", "W", "H"),
        help="Initial bbox for --video (frame 0).",
    )
    real.add_argument("--gt-file", default=None, help="GT filename inside the sequence dir.")
    real.add_argument("--max-frames", type=int, default=None)
    real.add_argument("--output-dir", type=Path, default=Path("results/real"))
    real.add_argument(
        "--trackers", nargs="+", default=default_tracker_names(), choices=tracker_names()
    )
    real.add_argument("--save-video", action="store_true")

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return
    if args.command == "run":
        config = ScenarioConfig(
            occlusion=args.occlusion,
            camera=CameraMode(args.camera),
            motion=MotionModel(args.motion),
            frames=args.frames,
            seed=args.seed,
            long_occlusion=args.long_occlusion,
            target_dynamics=TargetDynamics(args.target_dynamics),
            output_dir=args.output_dir,
        )
        runner = ExperimentRunner(
            args.output_dir,
            trackers=args.trackers,
            live=args.live,
            save_video=args.save_video,
        )
        paths = runner.run_scenario(config)
        _print_paths(paths)
        return
    if args.command == "matrix":
        runner = ExperimentRunner(
            args.output_dir,
            trackers=args.trackers,
            save_video=args.save_video,
            no_plots=args.no_plots,
        )
        manifest = runner.run_matrix(
            trials=args.trials,
            frames=args.frames,
            occlusions=args.occlusions,
            cameras=[CameraMode(c) for c in args.cameras] if args.cameras else None,
            motions=[MotionModel(m) for m in args.motions] if args.motions else None,
            long_occlusion=args.long_occlusion,
            target_dynamics=TargetDynamics(args.target_dynamics),
        )
        print(f"Manifest: {manifest}")
        return
    if args.command == "analyze":
        from analysis.report_assets import generate_all

        generate_all(
            args.results_dirs,
            args.out,
            expect_official=not args.allow_fallback_backends,
        )
        return
    if args.command == "real":
        from experiments.runner import run_trackers_on_frames
        from realdata import load_otb_sequence, load_video

        if args.sequence is not None:
            frames = load_otb_sequence(
                args.sequence, gt_file=args.gt_file, max_frames=args.max_frames
            )
            name = args.sequence.name
            evaluate = True
        else:
            if args.bbox is None:
                parser.error("--video requires --bbox X Y W H")
            frames = load_video(args.video, list(args.bbox), max_frames=args.max_frames)
            name = args.video.stem
            evaluate = False
        paths = run_trackers_on_frames(
            frames,
            args.trackers,
            args.output_dir / name,
            meta={"scenario": name, "occlusion": "", "camera": "real", "motion": "real", "seed": 0},
            fps=30,
            save_video=args.save_video,
            evaluate=evaluate,
        )
        _print_paths(paths)
        return
    if args.command == "smoke":
        config = ScenarioConfig(
            occlusion=0.75,
            camera=CameraMode.SHAKE,
            motion=MotionModel.CURVED,
            frames=args.frames,
            seed=7,
            output_dir=args.output_dir,
        )
        runner = ExperimentRunner(args.output_dir, trackers=default_tracker_names())
        paths = runner.run_scenario(config)
        _print_paths(paths)


def _print_paths(paths: dict[str, Path]) -> None:
    for name, path in paths.items():
        print(f"{name}: {path}")
