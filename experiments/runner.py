from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import cv2

from evaluation.metrics import evaluate_sequence
from evaluation.plots import generate_plots
from simulator import SyntheticWorld
from trackers import create_tracker, default_tracker_names
from tracking_benchmark.types import (
    CameraMode,
    FrameData,
    MotionModel,
    ScenarioConfig,
    TargetDynamics,
    TrackResult,
)
from tracking_benchmark.visualization import annotate_frame


def _log(msg: str) -> None:
    print(msg, flush=True)


def run_trackers_on_frames(
    frames: list[FrameData],
    trackers: list[str],
    out_dir: Path,
    meta: dict | None = None,
    fps: int = 30,
    save_video: bool = False,
    live: bool = False,
    no_plots: bool = False,
    evaluate: bool = True,
) -> dict[str, Path]:
    """Run trackers over a rendered/loaded frame sequence and export artifacts.

    Shared by the synthetic scenario runner and the real-clip path. `meta`
    columns (scenario, occlusion, camera, ...) are merged into every CSV row
    so matrix aggregation can group results.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = meta or {}
    height, width = frames[0].image.shape[:2]

    all_frame_rows: list[dict] = []
    summaries: list[dict] = []
    predictions_json: dict[str, list[dict]] = {}
    frame_predictions: dict[int, list[TrackResult]] = {f.frame_id: [] for f in frames}
    flow_video_paths: dict[str, Path] = {}

    n_frames = len(frames)
    label = meta.get("scenario", out_dir.name)
    progress_step = max(1, n_frames // 20)

    for tracker_idx, tracker_name in enumerate(trackers, start=1):
        _log(f"  [{tracker_idx}/{len(trackers)}] {tracker_name} on {label} ({n_frames} frames)")
        tracker = create_tracker(tracker_name)
        tracker.initialize(frames[0].image, frames[0].gt)
        predictions = [
            TrackResult(
                frames[0].frame_id,
                frames[0].gt.bbox.copy(),
                1.0,
                tracker.name,
                {"initialized": True},
            )
        ]
        flow_writer = _flow_writer(tracker, out_dir, save_video, fps, width, height)
        for frame_idx, frame in enumerate(frames[1:], start=2):
            tick = time.perf_counter()
            prediction = tracker.update(frame.image, frame.frame_id)
            prediction.extra["ms"] = (time.perf_counter() - tick) * 1000.0
            predictions.append(prediction)
            if flow_writer is not None and hasattr(tracker, "flow_visualization"):
                flow_image = tracker.flow_visualization()
                if flow_image is not None:
                    flow_writer.write(cv2.cvtColor(flow_image, cv2.COLOR_RGB2BGR))
            if frame_idx == n_frames or frame_idx % progress_step == 0:
                _log(f"    {tracker_name}: frame {frame_idx}/{n_frames}")
        if flow_writer is not None:
            flow_writer.release()
            flow_video_paths[tracker.name] = out_dir / f"{tracker.name}_flow.mp4"
        predictions_json[tracker.name] = [p.to_dict() for p in predictions]
        for pred in predictions:
            frame_predictions[pred.frame].append(pred)
        if evaluate:
            summary, rows = evaluate_sequence([f.gt for f in frames], predictions)
            summary_row = summary.to_dict()
            summary_row.update(meta)
            summaries.append(summary_row)
            for row in rows:
                row.update(meta)
            all_frame_rows.extend(rows)

    prediction_path = out_dir / "predictions.json"
    prediction_path.write_text(json.dumps(predictions_json, indent=2), encoding="utf-8")
    paths = {"predictions": prediction_path}
    if evaluate:
        frame_csv = _write_csv(out_dir / "frame_metrics.csv", all_frame_rows)
        summary_csv = _write_csv(out_dir / "summary.csv", summaries)
        paths["frame_metrics"] = frame_csv
        paths["summary"] = summary_csv
        if not no_plots:
            for idx, path in enumerate(
                generate_plots(frame_csv, summary_csv, out_dir, trackers=default_tracker_names())
            ):
                paths[f"plot_{idx}"] = path
    if live or save_video:
        paths["visualization"] = _visualize(
            frames,
            frame_predictions,
            out_dir,
            fps,
            save_video,
            live,
            allowed_trackers=default_tracker_names(),
        )
    for tracker_name, flow_path in flow_video_paths.items():
        paths[f"{tracker_name}_flow"] = flow_path
    return paths


class ExperimentRunner:
    def __init__(
        self,
        output_dir: Path = Path("results"),
        trackers: list[str] | None = None,
        live: bool = False,
        save_video: bool = False,
        no_plots: bool = False,
    ) -> None:
        self.output_dir = output_dir
        self.trackers = trackers or default_tracker_names()
        self.live = live
        self.save_video = save_video
        self.no_plots = no_plots

    def run_scenario(self, config: ScenarioConfig) -> dict[str, Path]:
        scenario_dir = self.output_dir / config.scenario_id
        scenario_dir.mkdir(parents=True, exist_ok=True)
        world = SyntheticWorld(config)
        frames = world.render_sequence()
        world.save_ground_truth(frames, scenario_dir)
        (scenario_dir / "scenario.json").write_text(
            json.dumps(_scenario_dict(config), indent=2), encoding="utf-8"
        )
        meta = {
            "scenario": config.scenario_id,
            "occlusion": config.occlusion,
            "camera": config.camera.value,
            "motion": config.motion.value,
            "seed": config.seed,
        }
        paths = run_trackers_on_frames(
            frames,
            self.trackers,
            scenario_dir,
            meta=meta,
            fps=config.fps,
            save_video=self.save_video,
            live=self.live,
            no_plots=self.no_plots,
        )
        paths["ground_truth"] = scenario_dir / "ground_truth.json"
        return paths

    def run_matrix(
        self,
        trials: int = 20,
        frames: int = 180,
        occlusions: list[float] | None = None,
        cameras: list[CameraMode] | None = None,
        motions: list[MotionModel] | None = None,
        long_occlusion: bool = False,
        target_dynamics: TargetDynamics = TargetDynamics.RIGID,
    ) -> Path:
        occlusions = occlusions or [0.0, 0.25, 0.5, 0.75, 1.0]
        cameras = cameras or [
            CameraMode.STATIC,
            CameraMode.PAN,
            CameraMode.SHAKE,
            CameraMode.ZOOM,
        ]
        motions = motions or [
            MotionModel.LINEAR,
            MotionModel.ACCELERATING,
            MotionModel.CURVED,
            MotionModel.RANDOM,
        ]
        configs: list[ScenarioConfig] = []
        for occ in occlusions:
            for camera in cameras:
                for motion in motions:
                    for seed in range(trials):
                        configs.append(
                            ScenarioConfig(
                                occlusion=occ,
                                camera=camera,
                                motion=motion,
                                seed=seed,
                                frames=frames,
                                long_occlusion=long_occlusion,
                                target_dynamics=target_dynamics,
                                output_dir=self.output_dir,
                            )
                        )
        total = len(configs)
        done = sum(
            1
            for cfg in configs
            if (self.output_dir / cfg.scenario_id / "summary.csv").exists()
        )
        _log(
            f"Matrix {self.output_dir.name}: {total} scenarios "
            f"({done} already complete, {total - done} to run)"
        )
        manifest = []
        for idx, cfg in enumerate(configs, start=1):
            # Resume support: a scenario with a summary.csv is
            # complete (it is written after all trackers ran);
            # partial dirs from an interrupted run are redone.
            scenario_dir = self.output_dir / cfg.scenario_id
            if (scenario_dir / "summary.csv").exists():
                manifest.append({"scenario": cfg.scenario_id, "paths": {}})
                if idx == total or idx % 25 == 0:
                    _log(f"  skip/resume checkpoint [{idx}/{total}]")
                continue
            _log(f"  run [{idx}/{total}] {cfg.scenario_id}")
            paths = self.run_scenario(cfg)
            manifest.append(
                {
                    "scenario": cfg.scenario_id,
                    "paths": {k: str(v) for k, v in paths.items()},
                }
            )
        manifest_path = self.output_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        _log(f"Aggregating matrix results in {self.output_dir} ...")
        self._aggregate_matrix()
        _log(f"Matrix {self.output_dir.name} done.")
        return manifest_path

    def _aggregate_matrix(self) -> None:
        summary_rows = []
        frame_rows = []
        for summary_path in self.output_dir.glob("*/summary.csv"):
            summary_rows.extend(_read_csv(summary_path))
        for frame_path in self.output_dir.glob("*/frame_metrics.csv"):
            frame_rows.extend(_read_csv(frame_path))
        if summary_rows:
            summary_csv = _write_csv(self.output_dir / "summary_all.csv", summary_rows)
            frame_csv = _write_csv(self.output_dir / "frame_metrics_all.csv", frame_rows)
            generate_plots(frame_csv, summary_csv, self.output_dir)


def _visualize(
    frames: list[FrameData],
    frame_predictions: dict[int, list[TrackResult]],
    out_dir: Path,
    fps: int,
    save_video: bool,
    live: bool,
    allowed_trackers: list[str] | None = None,
) -> Path:
    out_path = out_dir / "tracking_view.mp4"
    height, width = frames[0].image.shape[:2]
    writer = None
    if save_video:
        writer = cv2.VideoWriter(
            str(out_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(fps),
            (width, height),
        )
    trajectories: dict[str, list[tuple[int, int]]] = {}
    for frame in frames:
        annotated = annotate_frame(
            frame, frame_predictions[frame.frame_id], trajectories, allowed_trackers
        )
        bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
        if writer is not None:
            writer.write(bgr)
        if live:
            cv2.imshow("Tracking Benchmark", bgr)
            if cv2.waitKey(max(1, int(1000 / fps))) & 0xFF == ord("q"):
                break
    if writer is not None:
        writer.release()
    if live:
        cv2.destroyAllWindows()
    return out_path


def _flow_writer(
    tracker,
    out_dir: Path,
    save_video: bool,
    fps: int,
    width: int,
    height: int,
):
    if not save_video or not hasattr(tracker, "flow_visualization"):
        return None
    return cv2.VideoWriter(
        str(out_dir / f"{tracker.name}_flow.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )


def _write_csv(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _scenario_dict(config: ScenarioConfig) -> dict:
    data = asdict(config)
    data["camera"] = config.camera.value
    data["motion"] = config.motion.value
    data["background"] = config.background.value
    data["target"] = config.target.value
    data["occluder"] = config.occluder.value
    data["output_dir"] = str(config.output_dir)
    return data
