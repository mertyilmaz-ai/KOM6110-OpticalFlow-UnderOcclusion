from __future__ import annotations

import json
from pathlib import Path

from evaluation.metrics import OCCLUSION_EVENT_THRESHOLD


class SanityError(RuntimeError):
    pass


EXPECTED_BACKENDS = {
    "raft": "official_raft",
    "ostrack": "official_ostrack",
}


def run_sanity_checks(result_dirs: list[Path], expect_official: bool = True) -> list[str]:
    """Guard against silently substituted backends and broken scenarios.

    Raises SanityError on: any RAFT-pipeline prediction not produced by the
    official RAFT backend, any OSTrack prediction not produced by the official
    OSTrack backend (when expect_official), or an occlusion>0 scenario whose
    ground truth contains no occlusion event.
    """
    problems: list[str] = []
    notes: list[str] = []
    scanned = 0
    for result_dir in result_dirs:
        for pred_path in sorted(Path(result_dir).glob("*/predictions.json")):
            scanned += 1
            scenario_dir = pred_path.parent
            preds = json.loads(pred_path.read_text())
            for tracker, results in preds.items():
                backends = {
                    r.get("flow_backend") or r.get("backend")
                    for r in results
                    if not r.get("initialized")
                }
                backends.discard(None)
                if not backends:
                    continue
                if len(backends) > 1:
                    problems.append(f"{scenario_dir.name}/{tracker}: mixed backends {backends}")
                    continue
                backend = backends.pop()
                if expect_official:
                    for prefix, expected in EXPECTED_BACKENDS.items():
                        if tracker.startswith(prefix) and backend != expected:
                            problems.append(
                                f"{scenario_dir.name}/{tracker}: backend '{backend}' "
                                f"(expected '{expected}')"
                            )
            gt_path = scenario_dir / "ground_truth.json"
            scn_path = scenario_dir / "scenario.json"
            if gt_path.exists() and scn_path.exists():
                config = json.loads(scn_path.read_text())
                if config.get("occlusion", 0) > 0:
                    gt = json.loads(gt_path.read_text())
                    if not any(
                        g["occlusion_ratio"] >= OCCLUSION_EVENT_THRESHOLD for g in gt
                    ):
                        problems.append(
                            f"{scenario_dir.name}: occlusion={config['occlusion']} but no "
                            "occlusion event in ground truth"
                        )
    if problems:
        raise SanityError(
            f"{len(problems)} sanity problem(s) across {scanned} scenario(s):\n  "
            + "\n  ".join(problems[:20])
        )
    notes.append(f"sanity OK: {scanned} scenarios checked")
    return notes
