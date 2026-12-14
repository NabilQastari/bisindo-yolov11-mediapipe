"""
dual_hand_detector.py: MediaPipe Tasks Dual-Hand Keypoint Extractor for BISINDO.

Uses the official MediaPipe Tasks HandLandmarker API (compatible with Python 3.12+),
downscales large webcam frames before inference for CPU throughput, and filters out
low-confidence or face-overlapping false positives.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


@dataclass
class HandDetectionResult:
    has_left: bool = False
    has_right: bool = False
    landmarks_left: Optional[List[Tuple[float, float, float]]] = None
    landmarks_right: Optional[List[Tuple[float, float, float]]] = None
    wrist_left: Optional[Tuple[float, float]] = None
    wrist_right: Optional[Tuple[float, float]] = None
    scores: Dict[str, float] = field(default_factory=dict)


class DualHandDetector:
    DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "weights" / "hand_landmarker.task"

    def __init__(
        self,
        model_path: Optional[str] = None,
        static_image_mode: bool = False,
        max_num_hands: int = 2,
        min_detection_confidence: Optional[float] = None,
        min_presence_confidence: Optional[float] = None,
        min_tracking_confidence: Optional[float] = None,
        det_max_width: int = 640,
        reject_face_overlap: Optional[bool] = None,
        min_hand_score: Optional[float] = None,
    ):
        target_model = Path(model_path) if model_path else self.DEFAULT_MODEL_PATH
        if not target_model.exists():
            raise FileNotFoundError(f"MediaPipe task model not found at {target_model}")

        self.static_mode = static_image_mode
        self.det_max_width = det_max_width
        self.reject_face_overlap = (not static_image_mode) if reject_face_overlap is None else reject_face_overlap
        self.min_hand_score = (0.20 if static_image_mode else 0.30) if min_hand_score is None else min_hand_score

        det_conf = (0.25 if static_image_mode else 0.28) if min_detection_confidence is None else min_detection_confidence
        pres_conf = (0.25 if static_image_mode else 0.28) if min_presence_confidence is None else min_presence_confidence
        trk_conf = 0.25 if min_tracking_confidence is None else min_tracking_confidence

        running_mode = vision.RunningMode.IMAGE if static_image_mode else vision.RunningMode.VIDEO

        base_options = python.BaseOptions(model_asset_path=str(target_model))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=max_num_hands,
            running_mode=running_mode,
            min_hand_detection_confidence=det_conf,
            min_hand_presence_confidence=pres_conf,
            min_tracking_confidence=trk_conf,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self._start_t = time.perf_counter()
        self._last_ts_ms = 0

        # Lightweight frontal face cascade to suppress false hand detections on faces
        self._face_cascade = None
        self._face_frame_counter = 0
        self._cached_face_boxes: List[Tuple[float, float, float, float]] = []
        if self.reject_face_overlap:
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if cascade_path.exists():
                cc = cv2.CascadeClassifier(str(cascade_path))
                if not cc.empty():
                    self._face_cascade = cc

    def _update_face_boxes(self, det_frame_bgr: np.ndarray) -> List[Tuple[float, float, float, float]]:
        if self._face_cascade is None:
            return []
        self._face_frame_counter += 1
        # Run face scan every 12 frames at 240px width (~0.25ms amortized overhead)
        if self._face_frame_counter % 12 == 1:
            dh, dw = det_frame_bgr.shape[:2]
            scale = min(1.0, 240.0 / float(max(1, dw)))
            sw = max(1, int(round(dw * scale)))
            sh = max(1, int(round(dh * scale)))
            small = cv2.resize(det_frame_bgr, (sw, sh), interpolation=cv2.INTER_LINEAR) if scale < 1.0 else det_frame_bgr
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            faces = self._face_cascade.detectMultiScale(
                gray, scaleFactor=1.22, minNeighbors=5, minSize=(28, 28)
            )
            boxes: List[Tuple[float, float, float, float]] = []
            for (fx, fy, fw, fh) in faces:
                boxes.append((fx / float(sw), fy / float(sh), (fx + fw) / float(sw), (fy + fh) / float(sh)))
            self._cached_face_boxes = boxes
        return self._cached_face_boxes

    @staticmethod
    def _hand_overlaps_face(
        lms: List[Tuple[float, float, float]],
        score: float,
        face_boxes: List[Tuple[float, float, float, float]],
    ) -> bool:
        if not face_boxes:
            return False
        xs = [p[0] for p in lms]
        ys = [p[1] for p in lms]
        hx1, hx2 = min(xs), max(xs)
        hy1, hy2 = min(ys), max(ys)
        cx = 0.5 * (hx1 + hx2)
        cy = 0.5 * (hy1 + hy2)
        h_area = max(1e-6, (hx2 - hx1) * (hy2 - hy1))

        for (fx1, fy1, fx2, fy2) in face_boxes:
            # Target strictly upper-60% of face (forehead/eyes/nose) & low-confidence false hand
            upper_fy2 = fy1 + 0.62 * (fy2 - fy1)
            center_in_face = (fx1 <= cx <= fx2) and (fy1 <= cy <= upper_fy2)
            ix1 = max(hx1, fx1)
            iy1 = max(hy1, fy1)
            ix2 = min(hx2, fx2)
            iy2 = min(hy2, fy2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            overlap_ratio = inter / h_area

            if center_in_face and score < 0.78:
                return True
            if overlap_ratio >= 0.70 and score < 0.72:
                return True
        return False

    @staticmethod
    def _is_valid_hand_geometry(lms: List[Tuple[float, float, float]]) -> bool:
        xs = [p[0] for p in lms]
        ys = [p[1] for p in lms]
        span = max(max(xs) - min(xs), max(ys) - min(ys))
        dx = lms[9][0] - lms[0][0]
        dy = lms[9][1] - lms[0][1]
        palm_scale = float(np.hypot(dx, dy))
        return span >= 0.045 and palm_scale >= 0.025

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> HandDetectionResult:
        """
        Processes a single BGR frame and extracts dual-hand 3D landmarks.
        Downscales large frames (> det_max_width) before MediaPipe inference so CPU
        tracking runs 2x-3x faster while normalized [0, 1] coords remain valid.
        """
        h, w = frame_bgr.shape[:2]
        if self.det_max_width and w > self.det_max_width:
            scale = self.det_max_width / float(w)
            det_frame = cv2.resize(
                frame_bgr,
                (self.det_max_width, max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            det_frame = frame_bgr

        frame_rgb = cv2.cvtColor(det_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        if self.static_mode:
            results = self.landmarker.detect(mp_image)
        else:
            if timestamp_ms is None:
                now_ms = int((time.perf_counter() - self._start_t) * 1000.0)
                timestamp_ms = max(self._last_ts_ms + 1, now_ms)
            else:
                timestamp_ms = max(self._last_ts_ms + 1, int(timestamp_ms))
            self._last_ts_ms = timestamp_ms
            results = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        out = HandDetectionResult()
        if not results.hand_landmarks:
            return out

        # Run Haar face check ONLY when MediaPipe actually returns >= 1 candidate hand with modest confidence
        need_face_check = self.reject_face_overlap and any(float(hi[0].score) < 0.78 for hi in results.handedness)
        face_boxes = self._update_face_boxes(det_frame) if need_face_check else []

        entries = []
        for hand_lms, hand_info in zip(results.hand_landmarks, results.handedness):
            label = hand_info[0].category_name
            score = float(hand_info[0].score)
            lms_tuples = [(lm.x, lm.y, lm.z) for lm in hand_lms]

            if score < self.min_hand_score:
                continue
            if not self._is_valid_hand_geometry(lms_tuples):
                continue
            if face_boxes and self._hand_overlaps_face(lms_tuples, score, face_boxes):
                continue

            wrist_coords = (hand_lms[0].x, hand_lms[0].y)
            entries.append((label, score, lms_tuples, wrist_coords))

        if not entries:
            return out

        if len(entries) == 2 and entries[0][0] == entries[1][0]:
            entries.sort(key=lambda e: e[3][0])
            assigned = [("Left", *entries[0][1:]), ("Right", *entries[1][1:])]
        else:
            assigned = entries

        for label, score, lms_tuples, wrist_coords in assigned:
            if label == "Left" and not out.has_left:
                out.has_left = True
                out.landmarks_left = lms_tuples
                out.wrist_left = wrist_coords
                out.scores["Left"] = score
            elif label == "Right" and not out.has_right:
                out.has_right = True
                out.landmarks_right = lms_tuples
                out.wrist_right = wrist_coords
                out.scores["Right"] = score
            elif not out.has_right:
                out.has_right = True
                out.landmarks_right = lms_tuples
                out.wrist_right = wrist_coords
                out.scores["Right"] = score
            elif not out.has_left:
                out.has_left = True
                out.landmarks_left = lms_tuples
                out.wrist_left = wrist_coords
                out.scores["Left"] = score

        return out

    def draw_landmarks(
        self,
        frame_bgr: np.ndarray,
        result: HandDetectionResult,
        inplace: bool = False,
    ) -> np.ndarray:
        """Draws landmarks on the frame with distinct colors for left and right hands."""
        annotated = frame_bgr if inplace else frame_bgr.copy()
        h, w, _ = frame_bgr.shape

        for is_present, lms, color in [
            (result.has_left, result.landmarks_left, (0, 255, 0)),
            (result.has_right, result.landmarks_right, (0, 165, 255)),
        ]:
            if is_present and lms:
                for idx, lm in enumerate(lms):
                    cx, cy = int(lm[0] * w), int(lm[1] * h)
                    radius = 5 if idx == 0 else 4
                    cv2.circle(annotated, (cx, cy), radius, color if idx != 0 else (0, 0, 255), -1)

        return annotated

    def close(self):
        self.landmarker.close()
