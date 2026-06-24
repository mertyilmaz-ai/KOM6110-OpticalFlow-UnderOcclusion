from __future__ import annotations

from collections.abc import Callable

from trackers.base import Tracker
from trackers.klt_kalman import KLTKalmanTracker
from trackers.ostrack import OSTrackTracker
from trackers.raft_kalman import RAFTKalmanTracker


def _named(tracker: Tracker, name: str) -> Tracker:
    tracker.name = name
    return tracker


# The default flow pipelines are now the FULL occlusion-robust configuration
# (appearance anchor + occlusion detection/gating + template re-identification);
# the ablation variants strip one mechanism off that default. Every entry is
# explicit so a variant's semantics do not depend on constructor defaults.
#   *_plain    - anchor only: no occlusion detection, no re-ID (old baseline)
#   *_occl     - anchor + occlusion detection/gating, but no re-ID
#   *_nocoast  - full, but hold the last bbox instead of the Kalman prediction
#   raft_fb    - full + forward-backward flow consistency as occlusion evidence
#   ostrack_kalman - wrap OSTrack output in a Kalman filter and coast on low score
_REGISTRY: dict[str, Callable[[], Tracker]] = {
    "klt_kalman": lambda: _named(
        KLTKalmanTracker(occlusion_aware=True, reid=True), "klt_kalman"
    ),
    "klt_plain": lambda: _named(
        KLTKalmanTracker(occlusion_aware=False, reid=False), "klt_plain"
    ),
    "klt_occl": lambda: _named(
        KLTKalmanTracker(occlusion_aware=True, reid=False), "klt_occl"
    ),
    "klt_nocoast": lambda: _named(
        KLTKalmanTracker(occlusion_aware=True, reid=True, coast=False), "klt_nocoast"
    ),
    "raft_kalman": lambda: _named(
        RAFTKalmanTracker(occlusion_aware=True, reid=True), "raft_kalman"
    ),
    "raft_plain": lambda: _named(
        RAFTKalmanTracker(occlusion_aware=False, reid=False), "raft_plain"
    ),
    "raft_occl": lambda: _named(
        RAFTKalmanTracker(occlusion_aware=True, reid=False), "raft_occl"
    ),
    "raft_nocoast": lambda: _named(
        RAFTKalmanTracker(occlusion_aware=True, reid=True, coast=False), "raft_nocoast"
    ),
    "raft_fb": lambda: _named(
        RAFTKalmanTracker(occlusion_aware=True, reid=True, consistency_check=True),
        "raft_fb",
    ),
    "ostrack": lambda: OSTrackTracker(),
    "ostrack_kalman": lambda: _named(OSTrackTracker(kalman_coast=True), "ostrack_kalman"),
}


def tracker_names() -> list[str]:
    return list(_REGISTRY)


def default_tracker_names() -> list[str]:
    return ["klt_kalman", "raft_kalman", "ostrack"]


def create_tracker(name: str) -> Tracker:
    ctor = _REGISTRY.get(name.lower())
    if ctor is None:
        raise ValueError(f"Unknown tracker '{name}'. Valid trackers: {', '.join(tracker_names())}")
    return ctor()
