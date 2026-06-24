from __future__ import annotations


class OcclusionState:
    """Hysteresis state machine that infers occlusion from measurement confidence.

    Occlusion is declared after `k_frames` consecutive frames with confidence
    below `enter_thresh`, and cleared after `k_frames` consecutive frames at or
    above `exit_thresh`. Feed it the raw measurement confidence (before any
    coasting decay), otherwise the decayed values keep the state latched.
    """

    def __init__(self, enter_thresh: float, exit_thresh: float, k_frames: int = 2) -> None:
        if exit_thresh < enter_thresh:
            raise ValueError("exit_thresh must be >= enter_thresh for hysteresis.")
        self.enter_thresh = enter_thresh
        self.exit_thresh = exit_thresh
        self.k_frames = k_frames
        self.occluded = False
        self.frames_lost = 0
        self._below = 0
        self._above = 0

    def update(self, confidence: float) -> bool:
        if self.occluded:
            self.frames_lost += 1
            if confidence >= self.exit_thresh:
                self._above += 1
                if self._above >= self.k_frames:
                    self.reset()
            else:
                self._above = 0
        else:
            if confidence < self.enter_thresh:
                self._below += 1
                if self._below >= self.k_frames:
                    self.occluded = True
                    self.frames_lost = self.k_frames
                    self._above = 0
            else:
                self._below = 0
        return self.occluded

    def reset(self) -> None:
        """Return to the visible state, e.g. after a successful re-identification."""
        self.occluded = False
        self.frames_lost = 0
        self._below = 0
        self._above = 0

    def declare_occluded(self) -> None:
        if not self.occluded:
            self.occluded = True
            self.frames_lost = self.k_frames
        else:
            self.frames_lost += 1
        self._below = 0
        self._above = 0
