"""
pipeline.py: Multi-Source Real-Time BISINDO Hybrid Ensemble Pipeline.

Supports multiple input sources:
- Live Webcam (auto-detection of available camera indices)
- Video File (.mp4, .avi, .mkv, .mov)
- Static Image or Image Directory (.jpg, .png, etc.)

Integrates:
1. MediaPipe Tasks HandLandmarker (42 Keypoints)
2. Velocity-Aware Transition Filter (Anti-Ghost Recognition)
3. Adaptive 1:1 Square Unified Dual-Hand ROI (Zero-distortion & clean crop)
4. Hybrid Ensemble: YOLOv11n-cls (0.60) + 42-Keypoint Landmark MLP (0.40)
5. Temporal Probability Smoothing + Authentic BISINDO Geometric Disambiguation
"""

import sys
import os
import time
import argparse
from collections import deque
from pathlib import Path
from typing import Optional, List, Union, Dict, Tuple
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modules.dual_hand_detector import DualHandDetector
from src.modules.velocity_filter import VelocityAwareFilter, TransitionState
from src.modules.landmark_classifier import LandmarkClassifierWrapper
from src.utils.box_utils import compute_square_unified_roi, crop_square_roi
from src.utils.geometry import disambiguate_bisindo_pair, detect_command_pose
from src.utils.word_predictor import WordPredictor
from src.utils.camera_gui import launch_input_selector_gui

BISINDO_CLASSES = [chr(i) for i in range(ord('A'), ord('Z') + 1)]


def scan_available_cameras(max_to_test: int = 4) -> List[int]:
    """Scans system for available camera indices using DirectShow on Windows."""
    available = []
    print("Memindai kamera yang terhubung ke sistem...")
    for idx in range(max_to_test):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append(idx)
            cap.release()
    return available


def interactive_select_source() -> Union[int, str]:
    """Displays an interactive CLI menu to pick input source."""
    print("\n" + "=" * 58)
    print("      SISTEM PENERJEMAH BISINDO - PILIHAN INPUT")
    print("=" * 58)
    print(" [1] Kamera Webcam Default (Kamera 0)")
    print(" [2] Pindai & Pilih Indeks Kamera (Eksternal / USB / Virtual)")
    print(" [3] File Video (.mp4, .avi, .mov)")
    print(" [4] Citra Tunggal atau Folder Dataset Citra")
    print("=" * 58)

    while True:
        choice = input("Pilih mode input (1-4) [Default: 1]: ").strip()
        if choice in ["", "1"]:
            return 0
        elif choice == "2":
            cameras = scan_available_cameras()
            if not cameras:
                print("Tidak ada kamera terdeteksi! Menggunakan fallback Kamera 0.")
                return 0
            print(f"Kamera terdeteksi pada indeks: {cameras}")
            cam_idx = input(f"Ketik indeks kamera yang ingin digunakan ({cameras}): ").strip()
            try:
                return int(cam_idx)
            except ValueError:
                return cameras[0]
        elif choice == "3":
            path = input("Masukkan path lengkap file video (contoh: E:\\...\\video.mp4): ").strip().strip('"')
            if os.path.exists(path):
                return path
            print(f"File tidak ditemukan: {path}. Silakan coba lagi.")
        elif choice == "4":
            path = input("Masukkan path file citra atau folder citra: ").strip().strip('"')
            if os.path.exists(path):
                return path
            print(f"Path tidak ditemukan: {path}. Silakan coba lagi.")
        else:
            print("Pilihan tidak valid. Silakan ketik angka 1, 2, 3, atau 4.")


class BisindoPipeline:
    LETTER_CONF_THRESHOLD = 0.48
    LETTER_MARGIN_THRESHOLD = 0.12
    LETTER_HOLD_FRAMES = 5

    def __init__(
        self,
        yolo_model_path: Optional[str] = None,
        landmark_weights_path: Optional[str] = None,
        velocity_threshold: float = 0.38,
        stability_min_frames: int = 2,
        static_image_mode: bool = False
    ):
        print("\n[Inisialisasi Pipeline BISINDO Hybrid Ensemble]")
        self.detector = DualHandDetector(
            static_image_mode=static_image_mode,
            max_num_hands=2,
            min_detection_confidence=0.25 if static_image_mode else 0.28,
            min_presence_confidence=0.25 if static_image_mode else 0.28,
            min_tracking_confidence=0.25,
            det_max_width=640,
            reject_face_overlap=not static_image_mode,
        )

        self.velocity_filter = VelocityAwareFilter(
            velocity_threshold=velocity_threshold,
            finger_velocity_threshold=3.0,
            stability_min_frames=stability_min_frames,
            smoothing_alpha=0.65
        )

        # Load YOLOv11n-cls (preferred) or fallback to legacy detection weights
        import torch
        opt_threads = min(4, os.cpu_count() or 4)
        cv2.setNumThreads(opt_threads)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            # Cap CPU threads at 4 + 1 interop thread to prevent thread storms on many-core laptops
            torch.set_num_threads(opt_threads)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass

        self.yolo_model = None
        self.is_cls_model = False
        self._yolo_cls_torch = None
        self._cls_idx_map: List[Tuple[int, int]] = []
        self._last_p_yolo: Optional[np.ndarray] = None
        self._yolo_frame_tick: int = 0
        chosen_yolo = yolo_model_path
        if not chosen_yolo:
            cls_default = PROJECT_ROOT / "weights" / "bisindo_yolov11n_cls_best.pt"
            det_default = PROJECT_ROOT / "weights" / "bisindo_yolov11n_best.pt"
            if cls_default.exists():
                chosen_yolo = str(cls_default)
            elif det_default.exists():
                chosen_yolo = str(det_default)

        if chosen_yolo and Path(chosen_yolo).exists():
            from ultralytics import YOLO
            print(f"Memuat bobot YOLOv11 dari {chosen_yolo}...")
            self.yolo_model = YOLO(chosen_yolo)
            self.is_cls_model = (getattr(self.yolo_model, "task", "") == "classify")
            if self.is_cls_model:
                cls_to_idx = {c: i for i, c in enumerate(BISINDO_CLASSES)}
                self._cls_idx_map = [
                    (int(k), cls_to_idx[name])
                    for k, name in self.yolo_model.names.items()
                    if name in cls_to_idx
                ]
                try:
                    inner = self.yolo_model.model.eval().to(self.device)
                    try:
                        inner.fuse(verbose=False)
                    except Exception:
                        pass
                    if self.device == "cpu":
                        dummy = torch.zeros(1, 3, 224, 224, device=self.device)
                        with torch.inference_mode():
                            traced = torch.jit.trace(inner, dummy)
                            self._yolo_cls_torch = torch.jit.freeze(traced)
                            _ = self._yolo_cls_torch(dummy)
                    else:
                        self._yolo_cls_torch = inner
                        dummy = torch.zeros(1, 3, 224, 224, device=self.device)
                        with torch.inference_mode():
                            _ = self._yolo_cls_torch(dummy)
                except Exception:
                    self._yolo_cls_torch = None
            mode_lbl = f"Classification (YOLOv11n-cls, {self.device.upper()})" if self.is_cls_model else "Detection (YOLOv11n)"
            print(f"Model YOLOv11 siap digunakan [{mode_lbl}].")
        else:
            print("PERINGATAN: Bobot YOLOv11 belum ditemukan.")

        # Load 42-keypoint Landmark MLP
        self.landmark_clf: Optional[LandmarkClassifierWrapper] = None
        lm_path = Path(landmark_weights_path) if landmark_weights_path else LandmarkClassifierWrapper.DEFAULT_WEIGHTS
        if lm_path.exists():
            print(f"Memuat bobot Landmark MLP dari {lm_path}...")
            self.landmark_clf = LandmarkClassifierWrapper(str(lm_path))
            print("Model 42-Keypoint Landmark MLP siap digunakan.")
        else:
            print("PERINGATAN: Bobot Landmark MLP belum ditemukan.")

        self.prob_buffer: deque = deque(maxlen=3)
        self.non_stable_streak: int = 0
        self.mirror_mode: bool = False
        self.recognized_letters: List[str] = []
        self.last_stable_letter: str = ""
        self.stable_letter_frames: int = 0

        # Command poses (Enter / Backspace), Word Prediction & Subtitle HUD
        self.word_predictor = WordPredictor()
        self.current_suggestions: List[str] = []
        self.command_poses_enabled: bool = True
        self.cmd_hold_name: str = ""
        self.cmd_hold_count: int = 0
        self.cmd_cooldown: int = 0
        self.post_cmd_lockout: int = 0
        self.subtitle_text: str = ""
        self.subtitle_until: float = 0.0
        self.toast_text: str = ""
        self.toast_until: float = 0.0
        self.last_telemetry: Dict[str, object] = {}

    def _show_toast(self, text: str, duration: float = 1.6) -> None:
        self.toast_text = text
        self.toast_until = time.perf_counter() + duration

    def _reset_cmd_hold(self) -> None:
        self.cmd_hold_name = ""
        self.cmd_hold_count = 0

    def _update_suggestions(self) -> List[str]:
        draft = "".join(self.recognized_letters)
        if not draft or draft.endswith(" "):
            self.current_suggestions = []
        else:
            last_token = draft.split(" ")[-1]
            self.current_suggestions = self.word_predictor.suggest(last_token, top_k=3)
        return self.current_suggestions

    def _trigger_backspace(self) -> bool:
        if not self.recognized_letters:
            return False
        self.recognized_letters.pop()
        self.last_stable_letter = ""
        self.stable_letter_frames = 0
        self.prob_buffer.clear()
        self.post_cmd_lockout = 20
        self._update_suggestions()
        self._show_toast("Hapus 1 huruf", duration=1.3)
        return True

    def accept_suggestion(self, word: str) -> bool:
        """Accepts a clicked word prediction into the active draft buffer."""
        draft = "".join(self.recognized_letters)
        if not draft or draft.endswith(" "):
            return False
        parts = draft.split(" ")
        parts[-1] = word
        self.recognized_letters = list(" ".join(parts) + " ")
        self.word_predictor.learn_word(word)
        self.last_stable_letter = ""
        self.stable_letter_frames = 0
        self.prob_buffer.clear()
        self.post_cmd_lockout = 20
        self._update_suggestions()
        self._show_toast(f"+ {word}", duration=1.6)
        return True

    def _get_enter_action_summary(self) -> Tuple[str, Optional[str]]:
        """Returns ('complete', WORD), ('submit', sentence), or ('idle', None)."""
        draft = "".join(self.recognized_letters)
        if not draft.strip():
            return ("idle", None)
        if not draft.endswith(" "):
            last_tok = draft.split(" ")[-1]
            suggs = self.word_predictor.suggest(last_tok, top_k=3)
            if suggs and suggs[0] != last_tok:
                return ("complete", suggs[0])
        return ("submit", " ".join(draft.strip().split()))

    def _trigger_enter(self) -> bool:
        draft = "".join(self.recognized_letters)
        if not draft.strip():
            return False

        # If currently spelling a partial word that has a stronger completion, accept it first
        if not draft.endswith(" "):
            parts = draft.split(" ")
            last_tok = parts[-1]
            suggs = self.word_predictor.suggest(last_tok, top_k=3)
            if suggs and suggs[0] != last_tok:
                completed = suggs[0]
                parts[-1] = completed
                new_draft = " ".join(parts) + " "
                self.recognized_letters = list(new_draft)
                self.word_predictor.learn_word(completed)
                self.last_stable_letter = ""
                self.stable_letter_frames = 0
                self.prob_buffer.clear()
                self.post_cmd_lockout = 20
                self._update_suggestions()
                self._show_toast(f"+ {completed}", duration=1.6)
                return True

        # Otherwise commit the full composed sentence to the Live Subtitle Bar
        final_sentence = " ".join(draft.strip().split())
        for tok in final_sentence.split(" "):
            self.word_predictor.learn_word(tok)
        self.subtitle_text = final_sentence
        self.subtitle_until = time.perf_counter() + 5.5
        self.recognized_letters.clear()
        self.last_stable_letter = ""
        self.stable_letter_frames = 0
        self.prob_buffer.clear()
        self.post_cmd_lockout = 20
        self.current_suggestions = []
        self._show_toast("Kalimat dikirim ke subtitle", duration=1.8)
        return True

    def _predict_yolo_probs(self, clean_frame: np.ndarray, roi_sq: np.ndarray) -> Optional[np.ndarray]:
        """Returns 26-class probability vector ordered A..Z from YOLO model."""
        if self.yolo_model is None:
            return None

        probs_vec = np.zeros(len(BISINDO_CLASSES), dtype=np.float32)
        cls_to_idx = {c: i for i, c in enumerate(BISINDO_CLASSES)}

        if self.is_cls_model:
            if self._yolo_cls_torch is not None:
                import torch
                rgb = np.ascontiguousarray(roi_sq[:, :, ::-1].transpose(2, 0, 1))
                tensor = torch.from_numpy(rgb).to(device=self.device, dtype=torch.float32).div_(255.0).unsqueeze(0)
                with torch.inference_mode():
                    out = self._yolo_cls_torch(tensor)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                raw_probs = out.squeeze(0).detach().cpu().numpy()
                for src_k, dst_i in self._cls_idx_map:
                    probs_vec[dst_i] = float(raw_probs[src_k])
                return probs_vec

            res = self.yolo_model.predict(roi_sq, imgsz=224, verbose=False)
            raw_probs = res[0].probs.data.cpu().numpy()
            names = self.yolo_model.names
            for k, name in names.items():
                if name in cls_to_idx:
                    probs_vec[cls_to_idx[name]] = float(raw_probs[int(k)])
            return probs_vec

        # Fallback if legacy detection weights are passed
        res = self.yolo_model.predict(clean_frame, verbose=False, conf=0.20)
        if len(res[0].boxes) > 0:
            for b in res[0].boxes:
                name = self.yolo_model.names[int(b.cls[0])]
                c = float(b.conf[0])
                if name in cls_to_idx:
                    probs_vec[cls_to_idx[name]] = max(probs_vec[cls_to_idx[name]], c)
            s = float(probs_vec.sum())
            if s > 0:
                probs_vec /= s
                return probs_vec
        return None

    def process_and_annotate_frame(
        self,
        frame: np.ndarray,
        fps: float,
        source_label: str = "",
        bypass_velocity_filter: bool = False,
        render_hud: bool = True
    ) -> np.ndarray:
        """
        Processes a clean frame through MediaPipe, Velocity Filter, Square Unified ROI,
        and Hybrid Ensemble (YOLOv11n-cls + Landmark MLP) and optionally renders OpenCV HUD.
        """
        h, w = frame.shape[:2]

        # 1. MediaPipe 42 Keypoints directly on read-only input frame (zero copy)
        res = self.detector.process_frame(frame)

        # 2. Velocity Filter
        if bypass_velocity_filter:
            has_hand = (res.has_left or res.has_right)
            state = TransitionState.STABLE if has_hand else TransitionState.ABSENT
            is_stable = has_hand
            speed = 0.0
        else:
            vel_res = self.velocity_filter.update(
                res.wrist_left,
                res.wrist_right,
                landmarks_left=res.landmarks_left,
                landmarks_right=res.landmarks_right,
            )
            state = vel_res['state']
            is_stable = vel_res['is_stable']
            speed = vel_res['max_speed']

        # 3. 1:1 Square Unified ROI + single annotated copy
        roi_info = compute_square_unified_roi(
            res.landmarks_left, res.landmarks_right, w, h,
            padding_ratio=0.35, interaction_threshold=0.75
        )

        roi_sq: Optional[np.ndarray] = None
        if is_stable and roi_info['square_box'] is not None:
            # Crop clean ROI directly from untouched `frame` before drawing landmarks!
            roi_sq = crop_square_roi(frame, roi_info['square_box'], out_size=224)

        annotated = frame.copy()
        self.detector.draw_landmarks(annotated, res, inplace=True)

        if self.cmd_cooldown > 0:
            self.cmd_cooldown -= 1
        if self.post_cmd_lockout > 0:
            self.post_cmd_lockout -= 1

        active_pred = "-"
        top3_str = "-"
        top3_list: List[tuple] = []
        pred_letter = "-"
        pred_conf = 0.0
        disambig_note: Optional[str] = None
        roi_sq_preview: Optional[np.ndarray] = roi_sq
        cmd_status_bar: Optional[tuple] = None
        letter_hold_bar: Optional[tuple] = None

        if is_stable and roi_sq is not None:
            self.non_stable_streak = 0
            for box in roi_info['boxes']:
                cv2.rectangle(annotated, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)

            cmd = (
                detect_command_pose(res.landmarks_left, res.landmarks_right)
                if (self.command_poses_enabled and len(self.recognized_letters) > 0)
                else None
            )

            if cmd is not None:
                self.prob_buffer.clear()
                self.last_stable_letter = ""
                self.stable_letter_frames = 0
                if self.cmd_cooldown > 0:
                    active_pred = f"JEDA POSE ({cmd})..."
                    self._reset_cmd_hold()
                else:
                    if cmd == self.cmd_hold_name:
                        self.cmd_hold_count += 1
                    else:
                        self.cmd_hold_name = cmd
                        self.cmd_hold_count = 1

                    req_frames = 4
                    ratio = min(1.0, self.cmd_hold_count / float(req_frames))
                    cmd_status_bar = (cmd, ratio)
                    active_pred = f"POSE PERINTAH: {cmd} ({int(ratio * 100)}%)"

                    if self.cmd_hold_count >= req_frames:
                        if cmd == "BACKSPACE":
                            self._trigger_backspace()
                        elif cmd == "ENTER":
                            self._trigger_enter()
                        self._reset_cmd_hold()
                        self.cmd_cooldown = 14
            elif self.post_cmd_lockout > 0:
                # Lock out letter recognition briefly while user relaxes command gesture
                self._reset_cmd_hold()
                self.prob_buffer.clear()
                self._last_p_yolo = None
                self._yolo_frame_tick = 0
                self.last_stable_letter = ""
                self.stable_letter_frames = 0
                active_pred = "LEPAS POSE..."
            else:
                self._reset_cmd_hold()
                p_yolo = self._predict_yolo_probs(frame, roi_sq)
                p_lm = self.landmark_clf.predict_proba(res.landmarks_left, res.landmarks_right) if self.landmark_clf else None

                if p_yolo is not None and p_lm is not None:
                    p_fused = 0.50 * p_yolo + 0.50 * p_lm
                elif p_yolo is not None:
                    p_fused = p_yolo
                elif p_lm is not None:
                    p_fused = p_lm
                else:
                    p_fused = None

                if p_fused is not None:
                    self.prob_buffer.append(p_fused)
                    # Recency-weighted smoothing so switching poses responds quickly
                    weights = np.arange(1, len(self.prob_buffer) + 1, dtype=np.float32)
                    weights /= weights.sum()
                    p_smooth = np.sum([w_i * p_i for w_i, p_i in zip(weights, self.prob_buffer)], axis=0)
                    prob_dict: Dict[str, float] = {BISINDO_CLASSES[i]: float(p_smooth[i]) for i in range(len(BISINDO_CLASSES))}

                    final_letter, final_conf, disambig_note = disambiguate_bisindo_pair(
                        prob_dict, res.landmarks_left, res.landmarks_right
                    )

                    top3 = sorted(prob_dict.items(), key=lambda kv: kv[1], reverse=True)[:3]
                    top3_list = top3
                    top3_str = " | ".join(f"{c}:{p*100:.0f}%" for c, p in top3)
                    pred_letter = final_letter
                    pred_conf = final_conf
                    top2_conf = float(top3[1][1]) if len(top3) >= 2 else 0.0
                    margin = float(final_conf - top2_conf)

                    if final_conf >= self.LETTER_CONF_THRESHOLD and (
                        margin >= self.LETTER_MARGIN_THRESHOLD or disambig_note is not None
                    ):
                        active_pred = f"{final_letter} ({final_conf*100:.0f}%)"
                        if final_letter == self.last_stable_letter:
                            self.stable_letter_frames += 1
                            if self.stable_letter_frames < self.LETTER_HOLD_FRAMES:
                                letter_hold_bar = (
                                    final_letter,
                                    self.stable_letter_frames / float(self.LETTER_HOLD_FRAMES),
                                )
                            elif self.stable_letter_frames == self.LETTER_HOLD_FRAMES:
                                self.recognized_letters.append(final_letter)
                                self._update_suggestions()
                        else:
                            self.last_stable_letter = final_letter
                            self.stable_letter_frames = 1
                            letter_hold_bar = (final_letter, 1.0 / float(self.LETTER_HOLD_FRAMES))
                    else:
                        self.last_stable_letter = ""
                        self.stable_letter_frames = 0
                        active_pred = f"Kurang Jelas ({final_letter} {final_conf*100:.0f}%)"
                else:
                    active_pred = "SIAP (Model Belum Dimuat)"

        elif state == TransitionState.TRANSITION:
            self._reset_cmd_hold()
            self._last_p_yolo = None
            self._yolo_frame_tick = 0
            self.last_stable_letter = ""
            self.stable_letter_frames = 0
            self.non_stable_streak += 1
            if self.non_stable_streak >= 1:
                self.prob_buffer.clear()
            for box in roi_info['boxes']:
                cv2.rectangle(annotated, (box[0], box[1]), (box[2], box[3]), (0, 165, 255), 1)
            active_pred = "TRANSISI..."
        else:
            self._reset_cmd_hold()
            self._last_p_yolo = None
            self._yolo_frame_tick = 0
            self.last_stable_letter = ""
            self.stable_letter_frames = 0
            self.post_cmd_lockout = 0
            self.non_stable_streak += 1
            if self.non_stable_streak >= 1:
                self.prob_buffer.clear()
            active_pred = "MENUNGGU TANGAN"

        now = time.perf_counter()
        sub_alpha = min(1.0, (self.subtitle_until - now) / 1.2) if (self.subtitle_text and now < self.subtitle_until) else 0.0
        toast_alpha = min(1.0, (self.toast_until - now) / 0.5) if (self.toast_text and now < self.toast_until) else 0.0
        enter_kind, enter_target = self._get_enter_action_summary()
        self.last_telemetry = {
            "letter": pred_letter,
            "conf": float(pred_conf),
            "top3": list(top3_list),
            "state": state.name,
            "speed": float(speed),
            "roi_mode": roi_info["mode"],
            "disambig_note": disambig_note,
            "cmd_hold": cmd_status_bar,
            "letter_hold": letter_hold_bar,
            "lockout": self.post_cmd_lockout > 0,
            "enter_action": (enter_kind, enter_target),
            "draft_text": "".join(self.recognized_letters),
            "suggestions": list(self.current_suggestions),
            "subtitle_text": self.subtitle_text if sub_alpha > 0.0 else "",
            "subtitle_alpha": float(sub_alpha),
            "toast_text": self.toast_text if toast_alpha > 0.0 else "",
            "toast_alpha": float(toast_alpha),
        }

        if not render_hud:
            return annotated

        # 4. Header Bar (CLI/Headless OpenCV HUD)
        cv2.rectangle(annotated, (0, 0), (w, 65), (25, 25, 25), -1)
        mirror_lbl = " [MIRROR]" if self.mirror_mode else ""
        cmd_lbl = "ON" if self.command_poses_enabled else "OFF"
        cv2.putText(
            annotated, f"BISINDO Hybrid (YOLOv11-cls + Landmark MLP) | {source_label}{mirror_lbl}",
            (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2
        )
        cv2.putText(
            annotated, f"FPS: {fps:.1f}",
            (w - 130, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2
        )

        state_color = (0, 255, 0) if is_stable else ((0, 165, 255) if state == TransitionState.TRANSITION else (160, 160, 160))
        cv2.putText(
            annotated, f"Status: {state.value} (Speed: {speed:.2f}) | ROI: {roi_info['mode']} | PoseCmd: {cmd_lbl}",
            (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.46, state_color, 1
        )

        # 5. Picture-in-Picture Model ROI Preview (Top-Right below header)
        if roi_sq_preview is not None and w >= 320 and h >= 260:
            pip_size = 140
            pip = cv2.resize(roi_sq_preview, (pip_size, pip_size), interpolation=cv2.INTER_AREA)
            px2, py1 = w - 15, 75
            px1, py2 = px2 - pip_size, py1 + pip_size
            annotated[py1:py2, px1:px2] = pip
            cv2.rectangle(annotated, (px1, py1), (px2, py2), (0, 255, 0), 2)
            cv2.rectangle(annotated, (px1, py2), (px2, py2 + 20), (25, 25, 25), -1)
            cv2.putText(annotated, "Model ROI", (px1 + 26, py2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1)

        # 5b. Command Pose Progress Pill or Pop Confirmation Toast (Top-Center, out of hand area)
        now = time.perf_counter()
        if cmd_status_bar is not None and w >= 360:
            cmd_name, ratio = cmd_status_bar
            bar_w = min(290, w - 180)
            bx1 = max(15, (w - bar_w) // 2)
            by1, by2 = 76, 114
            fill_color = (0, 210, 120) if cmd_name == "ENTER" else (60, 110, 255)
            cv2.rectangle(annotated, (bx1, by1), (bx1 + bar_w, by2), (25, 25, 25), -1)
            cv2.rectangle(annotated, (bx1, by1), (bx1 + bar_w, by2), fill_color, 2)
            fill_w = int((bar_w - 8) * ratio)
            if fill_w > 0:
                cv2.rectangle(annotated, (bx1 + 4, by2 - 10), (bx1 + 4 + fill_w, by2 - 4), fill_color, -1)
            lbl = "TAHAN: ENTER / KIRIM" if cmd_name == "ENTER" else "TAHAN: HAPUS 1 HURUF"
            cv2.putText(annotated, lbl, (bx1 + 12, by1 + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
        elif self.toast_text and now < self.toast_until and w >= 300:
            rem = self.toast_until - now
            alpha = min(1.0, rem / 0.5)
            (tw, _), _ = cv2.getTextSize(self.toast_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            tx1 = max(20, (w - tw - 32) // 2)
            tx2 = min(w - 20, tx1 + tw + 32)
            ty1, ty2 = 76, 112
            overlay = annotated.copy()
            cv2.rectangle(overlay, (tx1, ty1), (tx2, ty2), (18, 85, 40), -1)
            cv2.rectangle(overlay, (tx1, ty1), (tx2, ty2), (0, 255, 160), 2)
            cv2.putText(overlay, self.toast_text, (tx1 + 16, ty1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            annotated = cv2.addWeighted(overlay, 0.85 * alpha, annotated, 1.0 - 0.85 * alpha, 0)

        # 6. Bottom HUD Sentence, Word Predictor & Live Subtitle Bar
        hud_top = max(70, h - 134)

        # Live Subtitle Bar floating cleanly right above the Bottom HUD (fades over last 1.2s)
        if self.subtitle_text and now < self.subtitle_until:
            rem_sub = self.subtitle_until - now
            sub_alpha = min(1.0, rem_sub / 1.2)
            sub_disp = self.subtitle_text[-48:]
            (sw, sh), _ = cv2.getTextSize(sub_disp, cv2.FONT_HERSHEY_SIMPLEX, 0.92, 2)
            sx1 = max(20, (w - sw - 44) // 2)
            sx2 = min(w - 20, sx1 + sw + 44)
            sy2 = hud_top - 10
            sy1 = max(72, sy2 - (sh + 26))
            if sy2 > sy1 + 16:
                sub_overlay = annotated.copy()
                cv2.rectangle(sub_overlay, (sx1, sy1), (sx2, sy2), (10, 10, 10), -1)
                cv2.rectangle(sub_overlay, (sx1, sy1), (sx2, sy2), (0, 220, 255), 1)
                cv2.putText(
                    sub_overlay, sub_disp,
                    (sx1 + 22, sy2 - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.92, (255, 255, 255), 2
                )
                annotated = cv2.addWeighted(sub_overlay, 0.88 * sub_alpha, annotated, 1.0 - 0.88 * sub_alpha, 0)

        cv2.rectangle(annotated, (15, hud_top), (w - 15, h - 10), (20, 20, 20), -1)
        cv2.rectangle(annotated, (15, hud_top), (w - 15, h - 10), (80, 80, 80), 1)

        pred_line = f"Prediksi: {active_pred}"
        if disambig_note:
            pred_line += f"  [{disambig_note}]"
        cv2.putText(
            annotated, pred_line,
            (28, hud_top + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2
        )

        if self.current_suggestions:
            sugg_fmt = "  |  ".join(
                f"[Enter/5Jari] {self.current_suggestions[0]}" if idx == 0 else f"{idx+1}. {w_sugg}"
                for idx, w_sugg in enumerate(self.current_suggestions)
            )
            cv2.putText(
                annotated, f"Prediksi Kata: {sugg_fmt}",
                (28, hud_top + 49), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 255, 140), 1
            )
        else:
            cv2.putText(
                annotated, f"Top-3: {top3_str}",
                (28, hud_top + 49), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1
            )

        sentence = "".join(self.recognized_letters[-34:])
        cv2.putText(
            annotated, f"Ejaan: {sentence}|",
            (28, hud_top + 76), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2
        )
        cv2.putText(
            annotated, "Pose: [5-Jari Spread]=Enter/Kirim  |  [ILY Thumb+Telunjuk+Kelingking]=Hapus",
            (28, hud_top + 98), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 210, 255), 1
        )
        cv2.putText(
            annotated, "[q] Keluar | [m] Mirror | [g] PoseCmd | [Spasi] Spasi | [b/Bksp] Hapus | [Enter] Kirim | [c] Clear | [s] Foto",
            (28, hud_top + 116), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (150, 150, 150), 1
        )

        return annotated

    def run(self, source: Union[int, str], use_qt_ui: bool = True):
        """Runs the pipeline on the specified source (Quiet Graphite Desktop UI or OpenCV CLI)."""
        if use_qt_ui:
            from src.ui.translator_window import launch_translator_window
            launch_translator_window(self, source)
            return
        is_image = False
        image_files: List[Path] = []
        image_idx = 0

        if isinstance(source, str):
            p = Path(source)
            if p.is_dir():
                image_files = sorted([f for f in p.iterdir() if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']])
                if not image_files:
                    print(f"Tidak ada file citra di {source}")
                    return
                is_image = True
            elif p.is_file() and p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                image_files = [p]
                is_image = True

        if is_image:
            print(f"\nMenjalankan mode Gambar ({len(image_files)} gambar ditemukan).")
            print("Kontrol: [n] Berikutnya | [p] Sebelumnya | [s] Simpan | [q] Keluar\n")
            while True:
                cur_img_path = image_files[image_idx]
                frame = cv2.imread(str(cur_img_path))
                if frame is None:
                    image_idx = (image_idx + 1) % len(image_files)
                    continue

                self.prob_buffer.clear()
                source_lbl = f"Citra {image_idx + 1}/{len(image_files)}: {cur_img_path.name}"
                annotated = self.process_and_annotate_frame(
                    frame, fps=0.0, source_label=source_lbl, bypass_velocity_filter=True
                )
                cv2.imshow("BISINDO Translator - Citra", annotated)

                key = cv2.waitKey(0) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('n'):
                    image_idx = (image_idx + 1) % len(image_files)
                elif key == ord('p'):
                    image_idx = (image_idx - 1 + len(image_files)) % len(image_files)
                elif key == ord('s'):
                    snap_name = f"snapshot_img_{int(time.time())}.jpg"
                    cv2.imwrite(snap_name, annotated)
                    print(f"Tersimpan: {snap_name}")

            cv2.destroyAllWindows()
            self.detector.close()
            return

        is_webcam = isinstance(source, int)
        if is_webcam:
            from src.utils.camera_gui import open_webcam_capture
            cap = open_webcam_capture(int(source), 1280, 720)
            source_lbl = f"Webcam {source}"
        else:
            cap = cv2.VideoCapture(source)
            source_lbl = f"Video: {Path(source).name}"
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        if not cap.isOpened():
            print(f"Error: Gagal membuka sumber input '{source}'")
            return

        print(f"\n=== BISINDO Pipeline Berjalan ({source_lbl}) ===")
        print("Kontrol: [q] Keluar | [m] Mirror | [g] PoseCmd | [Spasi] Spasi/Jeda | [b/Bksp] Hapus 1 | [Enter] Pilih/Kirim | [c] Clear | [s] Foto\n")

        prev_time = time.perf_counter()
        fps = 0.0
        paused = False
        annotated = None

        try:
            while True:
                if not paused:
                    ret, frame = cap.read()
                    if not ret:
                        if not is_webcam:
                            print("Video selesai. Mengulang kembali dari awal...")
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        break

                    if is_webcam and self.mirror_mode:
                        frame = cv2.flip(frame, 1)

                    curr_time = time.perf_counter()
                    fps = 0.9 * fps + 0.1 * (1.0 / max(1e-4, curr_time - prev_time))
                    prev_time = curr_time

                    annotated = self.process_and_annotate_frame(frame, fps=fps, source_label=source_lbl)
                    cv2.imshow("BISINDO Real-Time Translator", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('m'):
                    self.mirror_mode = not self.mirror_mode
                    self.prob_buffer.clear()
                    self.velocity_filter.reset()
                    print(f"Mirror mode: {'ON' if self.mirror_mode else 'OFF'}")
                elif key == ord('g'):
                    self.command_poses_enabled = not self.command_poses_enabled
                    self._reset_cmd_hold()
                    print(f"Command Poses (Enter/Backspace): {'ON' if self.command_poses_enabled else 'OFF'}")
                elif key in (ord('b'), 8):
                    self._trigger_backspace()
                elif key in (13, 10):
                    self._trigger_enter()
                elif key == ord('c'):
                    self.recognized_letters.clear()
                    self.last_stable_letter = ""
                    self.stable_letter_frames = 0
                    self.current_suggestions = []
                    self.subtitle_text = ""
                    print("Buffer teks dikosongkan.")
                elif key == ord(' '):
                    if is_webcam:
                        self.recognized_letters.append(" ")
                        self._update_suggestions()
                    else:
                        paused = not paused
                        print("Jeda" if paused else "Lanjut")
                elif key == ord('s') and annotated is not None:
                    snap_name = f"snapshot_{int(time.time())}.jpg"
                    cv2.imwrite(snap_name, annotated)
                    print(f"Tersimpan: {snap_name}")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.detector.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BISINDO Real-Time Multi-Source Pipeline")
    parser.add_argument("--source", type=str, default=None, help="Input source: webcam index (0, 1), video file path, or image directory")
    parser.add_argument("--model", type=str, default=None, help="Path to trained YOLOv11 .pt model")
    parser.add_argument("--landmark-model", type=str, default=None, help="Path to trained Landmark MLP .pt model")
    parser.add_argument("--mirror", action="store_true", help="Enable horizontal mirror flip for webcam")
    parser.add_argument("--cli", action="store_true", help="Use text CLI menu instead of GUI selector")
    args = parser.parse_args()

    chosen_source = args.source
    initial_mirror = args.mirror

    if chosen_source is None:
        if args.cli:
            chosen_source = interactive_select_source()
        else:
            gui_res = launch_input_selector_gui(
                allow_files=True,
                title="BISINDO Translator - Pilih Input Kamera & Sumber",
                action_text="Mulai Penerjemah BISINDO"
            )
            if gui_res is None:
                print("Pemilihan input dibatalkan oleh pengguna.")
                sys.exit(0)
            chosen_source = gui_res["source"]
            initial_mirror = initial_mirror or gui_res["mirror"]
    elif chosen_source.isdigit():
        chosen_source = int(chosen_source)

    is_static = isinstance(chosen_source, str) and Path(chosen_source).exists() and (
        Path(chosen_source).is_dir() or Path(chosen_source).suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']
    )
    pipeline = BisindoPipeline(
        yolo_model_path=args.model,
        landmark_weights_path=args.landmark_model,
        static_image_mode=is_static
    )
    pipeline.mirror_mode = initial_mirror
    pipeline.run(source=chosen_source, use_qt_ui=not args.cli)
