"""
velocity_filter.py: Whole-Hand Velocity-Aware Transition Filter for Anti-Ghost Detection.

Tracks BOTH wrist translation speed AND relative fingertip morphing speed
(normalized by palm scale) so both spatial arm movement and in-place finger
changes between poses (e.g., A -> B) suppress phantom intermediate letters.
"""

from enum import Enum
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class TransitionState(Enum):
    STABLE = "STABLE"
    TRANSITION = "TRANSITION"
    ABSENT = "ABSENT"


_FINGERTIP_IDS = (4, 8, 12, 16, 20)


class VelocityAwareFilter:
    def __init__(
        self,
        velocity_threshold: float = 0.38,
        finger_velocity_threshold: float = 3.0,
        stability_min_frames: int = 2,
        smoothing_alpha: float = 0.65,
    ):
        """
        Args:
            velocity_threshold: Max normalized wrist speed per second considered still.
            finger_velocity_threshold: Max relative fingertip morph speed (in palm-scales/sec).
            stability_min_frames: Consecutive low-motion frames required for STABLE.
            smoothing_alpha: EMA smoothing factor for speed measurements.
        """
        self.velocity_threshold = velocity_threshold
        self.finger_velocity_threshold = finger_velocity_threshold
        self.stability_min_frames = stability_min_frames
        self.smoothing_alpha = smoothing_alpha

        self.last_pos_left: Optional[Tuple[float, float]] = None
        self.last_pos_right: Optional[Tuple[float, float]] = None
        self.last_tips_left: Optional[np.ndarray] = None
        self.last_tips_right: Optional[np.ndarray] = None
        self.last_timestamp: Optional[float] = None

        self.smoothed_speed_left: float = 0.0
        self.smoothed_speed_right: float = 0.0
        self.smoothed_finger_left: float = 0.0
        self.smoothed_finger_right: float = 0.0

        self.consecutive_stable_frames: int = 0
        self.current_state: TransitionState = TransitionState.ABSENT

    def reset(self):
        """Resets filter history."""
        self.last_pos_left = None
        self.last_pos_right = None
        self.last_tips_left = None
        self.last_tips_right = None
        self.last_timestamp = None
        self.smoothed_speed_left = 0.0
        self.smoothed_speed_right = 0.0
        self.smoothed_finger_left = 0.0
        self.smoothed_finger_right = 0.0
        self.consecutive_stable_frames = 0
        self.current_state = TransitionState.ABSENT

    @staticmethod
    def _normalized_tips(lms: Optional[List[Tuple[float, float, float]]]) -> Optional[np.ndarray]:
        if not lms or len(lms) < 21:
            return None
        pts = np.asarray(lms, dtype=np.float32)[:, :2]
        wrist = pts[0]
        palm_scale = max(float(np.linalg.norm(pts[9] - wrist)), 0.03)
        return (pts[list(_FINGERTIP_IDS)] - wrist) / palm_scale

    def update(
        self,
        wrist_left: Optional[Tuple[float, float]],
        wrist_right: Optional[Tuple[float, float]],
        timestamp: Optional[float] = None,
        landmarks_left: Optional[List[Tuple[float, float, float]]] = None,
        landmarks_right: Optional[List[Tuple[float, float, float]]] = None,
    ) -> Dict[str, Any]:
        """Updates wrist and finger-morph velocity tracking."""
        if timestamp is None:
            timestamp = time.perf_counter()

        if wrist_left is None and wrist_right is None:
            self.reset()
            return {
                "state": TransitionState.ABSENT,
                "is_stable": False,
                "max_speed": 0.0,
                "finger_speed": 0.0,
                "speed_left": 0.0,
                "speed_right": 0.0,
                "consecutive_stable": 0,
            }

        dt = (1.0 / 30.0) if self.last_timestamp is None else max(1e-4, timestamp - self.last_timestamp)

        speed_l = 0.0
        speed_r = 0.0
        finger_l = 0.0
        finger_r = 0.0

        # Left hand wrist + finger morph
        if wrist_left is not None:
            if self.last_pos_left is not None:
                dx = wrist_left[0] - self.last_pos_left[0]
                dy = wrist_left[1] - self.last_pos_left[1]
                inst_l = float(np.hypot(dx, dy)) / dt
                self.smoothed_speed_left = self.smoothing_alpha * inst_l + (1.0 - self.smoothing_alpha) * self.smoothed_speed_left
            speed_l = self.smoothed_speed_left
            self.last_pos_left = wrist_left

            cur_tips_l = self._normalized_tips(landmarks_left)
            if cur_tips_l is not None and self.last_tips_left is not None:
                # Apply sub-pixel noise deadband (0.045 palm_scale) so static MediaPipe jitter doesn't flicker TRANSITION
                mean_disp_l = float(np.mean(np.linalg.norm(cur_tips_l - self.last_tips_left, axis=1)))
                eff_disp_l = max(0.0, mean_disp_l - 0.045)
                inst_fl = eff_disp_l / dt
                self.smoothed_finger_left = self.smoothing_alpha * inst_fl + (1.0 - self.smoothing_alpha) * self.smoothed_finger_left
            finger_l = self.smoothed_finger_left
            self.last_tips_left = cur_tips_l
        else:
            self.last_pos_left = None
            self.last_tips_left = None
            self.smoothed_speed_left = 0.0
            self.smoothed_finger_left = 0.0

        # Right hand wrist + finger morph
        if wrist_right is not None:
            if self.last_pos_right is not None:
                dx = wrist_right[0] - self.last_pos_right[0]
                dy = wrist_right[1] - self.last_pos_right[1]
                inst_r = float(np.hypot(dx, dy)) / dt
                self.smoothed_speed_right = self.smoothing_alpha * inst_r + (1.0 - self.smoothing_alpha) * self.smoothed_speed_right
            speed_r = self.smoothed_speed_right
            self.last_pos_right = wrist_right

            cur_tips_r = self._normalized_tips(landmarks_right)
            if cur_tips_r is not None and self.last_tips_right is not None:
                mean_disp_r = float(np.mean(np.linalg.norm(cur_tips_r - self.last_tips_right, axis=1)))
                eff_disp_r = max(0.0, mean_disp_r - 0.045)
                inst_fr = eff_disp_r / dt
                self.smoothed_finger_right = self.smoothing_alpha * inst_fr + (1.0 - self.smoothing_alpha) * self.smoothed_finger_right
            finger_r = self.smoothed_finger_right
            self.last_tips_right = cur_tips_r
        else:
            self.last_pos_right = None
            self.last_tips_right = None
            self.smoothed_speed_right = 0.0
            self.smoothed_finger_right = 0.0

        self.last_timestamp = timestamp

        max_speed = max(speed_l, speed_r)
        max_finger_speed = max(finger_l, finger_r)

        still = (max_speed <= self.velocity_threshold) and (max_finger_speed <= self.finger_velocity_threshold)
        if still:
            self.consecutive_stable_frames += 1
        else:
            self.consecutive_stable_frames = 0

        if self.consecutive_stable_frames >= self.stability_min_frames:
            self.current_state = TransitionState.STABLE
        else:
            self.current_state = TransitionState.TRANSITION

        return {
            "state": self.current_state,
            "is_stable": (self.current_state == TransitionState.STABLE),
            "max_speed": round(float(max_speed), 4),
            "finger_speed": round(float(max_finger_speed), 4),
            "speed_left": round(float(speed_l), 4),
            "speed_right": round(float(speed_r), 4),
            "consecutive_stable": self.consecutive_stable_frames,
        }
