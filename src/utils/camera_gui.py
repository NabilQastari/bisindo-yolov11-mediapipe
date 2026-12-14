"""
camera_gui.py: Quiet Graphite Instrument camera & input source selector (PySide6).

Scans connected webcams on Windows, renders a live 16:9 preview inside a
recessed #101012 viewport with soft inner shadow, and optionally allows browsing
video files, images, or directories inside a calm borderless floating window.
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QFileDialog, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from src.ui.components import (
    CalmStatusDot,
    DraggableHeaderBar,
    FloatingCardWindow,
    KeycapBadge,
    QuietAccordion,
    QuietButton,
    QuietInlineAlert,
    QuietLineEdit,
    QuietSegmentedRow,
    QuietSelect,
    QuietToggleSwitch,
    QuietViewport,
    QuietWindowButton,
)
from src.ui.graphite_theme import Tokens, make_mono_font, make_ui_font


def configure_webcam_capture(cap: cv2.VideoCapture, width: int = 1280, height: int = 720) -> None:
    """Configures low-latency single-frame buffer and clean 16:9 resolution."""
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)


def open_webcam_capture(camera_index: int, width: int = 1280, height: int = 720) -> cv2.VideoCapture:
    """
    Opens a Windows DirectShow webcam requesting 1280x720 MJPG 30FPS first (avoiding
    10FPS uncompressed YUY2 USB bandwidth bottlenecks on modern laptops), and falls back
    cleanly without forcing FOURCC if the camera driver downscales or fails readback.
    """
    cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
    if not cap.isOpened():
        return cap

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    ret, frame = cap.read()
    if ret and frame is not None and frame.shape[1] >= min(960, width):
        return cap

    # Driver rejected MJPG or cropped resolution: reopen cleanly without FOURCC override
    cap.release()
    cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
    if cap.isOpened():
        configure_webcam_capture(cap, width, height)
    return cap


def probe_cameras(max_to_test: int = 4) -> List[Dict[str, Any]]:
    """
    Scans indices 0..max_to_test-1 on Windows using DirectShow and returns
    a list of working cameras with their index, resolution, and display label.
    """
    found: List[Dict[str, Any]] = []
    for idx in range(max_to_test):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ret, frame = cap.read()
        if ret and frame is not None:
            h, w = frame.shape[:2]
            found.append(
                {
                    "index": idx,
                    "width": w,
                    "height": h,
                    "label": f"Kamera {idx} ({w}x{h})",
                }
            )
        cap.release()
    return found


class _CameraProbeWorker(QThread):
    """Non-blocking background scanner so selector UI opens instantaneously."""

    scanned = Signal(list)

    def __init__(self, max_to_test: int = 4, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._max = max_to_test

    def run(self) -> None:
        self.scanned.emit(probe_cameras(self._max))


class InputSelectorWindow(FloatingCardWindow):
    """Quiet Graphite Instrument input & camera source selector."""

    def __init__(
        self,
        allow_files: bool = True,
        title: str = "Pilih Sumber Input",
        action_text: str = "Mulai Penerjemah",
    ):
        super().__init__()
        self.allow_files = allow_files
        self.action_text = action_text
        self.result: Optional[Dict[str, Any]] = None

        self.cameras: List[Dict[str, Any]] = []
        self.preview_cap: Optional[cv2.VideoCapture] = None
        self._probe_worker: Optional[_CameraProbeWorker] = None
        self.preview_timer = QTimer(self)
        self.preview_timer.setInterval(33)
        self.preview_timer.timeout.connect(self._tick_preview)

        self.setFixedWidth(572)

        self._build_ui(title)
        self._bind_shortcuts()

        # Defer camera scan briefly so floating card paints immediately
        QTimer.singleShot(80, self._refresh_cameras)

    def _build_ui(self, title: str) -> None:
        # 1. Draggable Header
        hdr = DraggableHeaderBar(self, self.card)
        hdr_lay = QHBoxLayout(hdr)
        hdr_lay.setContentsMargins(0, 0, 0, 0)
        hdr_lay.setSpacing(10)

        self.hdr_dot = CalmStatusDot(Tokens.ACCENT_WARNING, hdr)
        hdr_lay.addWidget(self.hdr_dot, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignVCenter)

        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(2)

        title_lbl = QLabel(title, hdr)
        title_lbl.setFont(make_ui_font(15, 600))
        title_lbl.setStyleSheet(f"color: {Tokens.TEXT_PRIMARY}; background: transparent;")
        title_col.addWidget(title_lbl)

        sub_lbl = QLabel("MediaPipe 42 Keypoints, YOLOv11n-cls, Landmark MLP", hdr)
        sub_lbl.setFont(make_ui_font(12, 400))
        sub_lbl.setStyleSheet(f"color: {Tokens.TEXT_SECONDARY}; background: transparent;")
        title_col.addWidget(sub_lbl)

        hdr_lay.addLayout(title_col, 1)

        hdr_lay.addWidget(KeycapBadge("Esc", hdr), 0, Qt.AlignmentFlag.AlignTop)
        min_btn = QuietWindowButton("minimize", hdr)
        min_btn.clicked.connect(self.showMinimized)
        close_btn = QuietWindowButton("close", hdr)
        close_btn.clicked.connect(self._on_cancel)
        hdr_lay.addWidget(min_btn, 0, Qt.AlignmentFlag.AlignTop)
        hdr_lay.addWidget(close_btn, 0, Qt.AlignmentFlag.AlignTop)
        self.card_layout.addWidget(hdr)

        # 2. Mode Segmented Tabs (if files allowed)
        self.mode_tabs: Optional[QuietSegmentedRow] = None
        if self.allow_files:
            self.mode_tabs = QuietSegmentedRow(
                [("webcam", "Kamera"), ("video", "File Video"), ("image", "Citra / Folder")],
                initial="webcam",
                parent=self.card,
            )
            self.mode_tabs.changed.connect(self._on_mode_change)
            self.card_layout.addWidget(self.mode_tabs)

        # 3. Recessed 16:9 Live Preview Viewport
        self.viewport = QuietViewport(self.card)
        self.viewport.setFixedSize(480, 270)
        self.viewport.set_empty_text("Memindai kamera...")
        vp_wrap = QHBoxLayout()
        vp_wrap.setContentsMargins(0, 0, 0, 0)
        vp_wrap.addStretch(1)
        vp_wrap.addWidget(self.viewport)
        vp_wrap.addStretch(1)
        self.card_layout.addLayout(vp_wrap)

        # 4. Mode-specific controls container
        self.webcam_panel = QWidget(self.card)
        w_lay = QVBoxLayout(self.webcam_panel)
        w_lay.setContentsMargins(0, 0, 0, 0)
        w_lay.setSpacing(Tokens.ROW_GAP)

        cam_row = QHBoxLayout()
        cam_row.setContentsMargins(0, 0, 0, 0)
        cam_row.setSpacing(8)
        cam_lbl = QLabel("Kamera", self.webcam_panel)
        cam_lbl.setFont(make_ui_font(12, 500))
        cam_lbl.setStyleSheet(f"color: {Tokens.TEXT_SECONDARY}; background: transparent;")
        cam_lbl.setFixedWidth(60)
        self.cam_select = QuietSelect(self.webcam_panel)
        self.cam_select.indexChanged.connect(lambda _idx: self._start_camera_preview())
        scan_btn = QuietButton("Pindai Ulang", variant="secondary", parent=self.webcam_panel)
        scan_btn.clicked.connect(self._refresh_cameras)

        cam_row.addWidget(cam_lbl)
        cam_row.addWidget(self.cam_select, 1)
        cam_row.addWidget(scan_btn)
        w_lay.addLayout(cam_row)

        mirror_row = QHBoxLayout()
        mirror_row.setContentsMargins(0, 2, 0, 0)
        mirror_row.setSpacing(10)
        m_lbl = QLabel("Mirror horizontal", self.webcam_panel)
        m_lbl.setFont(make_ui_font(12, 500))
        m_lbl.setStyleSheet(f"color: {Tokens.TEXT_PRIMARY}; background: transparent;")
        m_hint = QLabel("Aktifkan bila gambar terbalik", self.webcam_panel)
        m_hint.setFont(make_ui_font(11, 400))
        m_hint.setStyleSheet(f"color: {Tokens.TEXT_MUTED}; background: transparent;")
        self.mirror_switch = QuietToggleSwitch(checked=False, parent=self.webcam_panel)
        self.mirror_switch.toggled.connect(self._on_mirror_toggled)

        mirror_row.addWidget(m_lbl)
        mirror_row.addWidget(m_hint, 1)
        mirror_row.addWidget(self.mirror_switch)
        w_lay.addLayout(mirror_row)
        self.card_layout.addWidget(self.webcam_panel)

        # Video input controls
        self.video_panel = QWidget(self.card)
        v_lay = QHBoxLayout(self.video_panel)
        v_lay.setContentsMargins(0, 0, 0, 0)
        v_lay.setSpacing(8)
        self.video_edit = QuietLineEdit("Pilih file video (.mp4, .avi, .mov)", self.video_panel)
        v_btn = QuietButton("Pilih File...", variant="secondary", parent=self.video_panel)
        v_btn.clicked.connect(self._browse_video)
        v_lay.addWidget(self.video_edit, 1)
        v_lay.addWidget(v_btn)
        self.video_panel.setVisible(False)
        self.card_layout.addWidget(self.video_panel)

        # Image / Directory controls
        self.image_panel = QWidget(self.card)
        i_lay = QHBoxLayout(self.image_panel)
        i_lay.setContentsMargins(0, 0, 0, 0)
        i_lay.setSpacing(8)
        self.image_edit = QuietLineEdit("Pilih file citra atau folder dataset", self.image_panel)
        if_btn = QuietButton("File...", variant="secondary", parent=self.image_panel)
        if_btn.clicked.connect(self._browse_image_file)
        id_btn = QuietButton("Folder...", variant="secondary", parent=self.image_panel)
        id_btn.clicked.connect(self._browse_image_dir)
        i_lay.addWidget(self.image_edit, 1)
        i_lay.addWidget(if_btn)
        i_lay.addWidget(id_btn)
        self.image_panel.setVisible(False)
        self.card_layout.addWidget(self.image_panel)

        # 5. Borderless Collapsible Accordion (collapsed by default)
        self.info_accordion = QuietAccordion(
            "Informasi Perangkat", status_text="Menunggu", expanded=False, parent=self.card
        )
        self.info_readout = QLabel("Resolusi pratinjau akan muncul setelah kamera aktif.", self.info_accordion.body)
        self.info_readout.setFont(make_mono_font(11, 400))
        self.info_readout.setStyleSheet(f"color: {Tokens.TEXT_SECONDARY}; background: transparent;")
        self.info_readout.setWordWrap(True)
        self.info_accordion.body_layout.addWidget(self.info_readout)
        self.card_layout.addWidget(self.info_accordion)

        # 6. Inline Alert (replaces OS error popups)
        self.alert = QuietInlineAlert(self.card)
        self.card_layout.addWidget(self.alert)

        # 7. Bottom Footer Bar
        footer = QHBoxLayout()
        footer.setContentsMargins(0, 4, 0, 0)
        footer.setSpacing(10)

        self.status_dot = CalmStatusDot(Tokens.ACCENT_WARNING, self.card)
        self.status_lbl = QLabel("Memindai kamera...", self.card)
        self.status_lbl.setFont(make_ui_font(12, 400))
        self.status_lbl.setStyleSheet(f"color: {Tokens.TEXT_MUTED}; background: transparent;")

        cancel_btn = QuietButton("Batal", variant="secondary", keycap="Esc", parent=self.card)
        cancel_btn.clicked.connect(self._on_cancel)
        start_btn = QuietButton(self.action_text, variant="primary", keycap="Enter", parent=self.card)
        start_btn.clicked.connect(self._on_confirm)

        footer.addWidget(self.status_dot)
        footer.addWidget(self.status_lbl, 1)
        footer.addWidget(cancel_btn)
        footer.addWidget(start_btn)
        self.card_layout.addLayout(footer)

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self._on_cancel)
        QShortcut(QKeySequence(Qt.Key.Key_Return), self, activated=self._on_confirm)
        QShortcut(QKeySequence(Qt.Key.Key_Enter), self, activated=self._on_confirm)

    def _current_mode(self) -> str:
        return self.mode_tabs.current() if self.mode_tabs is not None else "webcam"

    def _set_status(self, text: str, tone: str) -> None:
        color = {
            "positive": Tokens.ACCENT_POSITIVE,
            "info": Tokens.ACCENT_INFO,
            "warning": Tokens.ACCENT_WARNING,
            "error": Tokens.ACCENT_ERROR,
        }.get(tone, Tokens.TEXT_MUTED)
        self.hdr_dot.set_color(color)
        self.status_dot.set_color(color)
        self.status_lbl.setText(text)

    def _on_mirror_toggled(self, checked: bool) -> None:
        self.info_accordion.set_status_text("Mirror aktif" if checked else "Normal")

    def _on_mode_change(self, mode: str) -> None:
        self.alert.clear_message()
        self.webcam_panel.setVisible(mode == "webcam")
        self.video_panel.setVisible(mode == "video")
        self.image_panel.setVisible(mode == "image")

        if mode == "webcam":
            self._start_camera_preview()
        elif mode == "video":
            self._stop_preview()
            path = self.video_edit.text().strip()
            if path and os.path.exists(path):
                self._preview_file_thumbnail(path, is_video=True)
            else:
                self.viewport.set_empty_text("Pilih file video untuk melihat pratinjau")
                self._set_status("Mode file video", "info")
        else:
            self._stop_preview()
            path = self.image_edit.text().strip()
            if path and os.path.exists(path):
                self._preview_file_thumbnail(path, is_video=False)
            else:
                self.viewport.set_empty_text("Pilih file citra atau folder dataset")
                self._set_status("Mode citra / folder", "info")
        self.adjustSize()

    def _stop_preview(self) -> None:
        self.preview_timer.stop()
        if self.preview_cap is not None:
            self.preview_cap.release()
            self.preview_cap = None

    def _refresh_cameras(self) -> None:
        if self._probe_worker is not None and self._probe_worker.isRunning():
            return
        self._stop_preview()
        self.alert.clear_message()
        self._set_status("Memindai kamera (0-3)...", "warning")

        worker = _CameraProbeWorker(max_to_test=4, parent=self)
        worker.scanned.connect(self._on_cameras_scanned)
        worker.finished.connect(worker.deleteLater)
        self._probe_worker = worker
        worker.start()

    def _on_cameras_scanned(self, cameras: List[Dict[str, Any]]) -> None:
        self._probe_worker = None
        self.cameras = cameras
        if self.cameras:
            self.cam_select.set_items([c["label"] for c in self.cameras], index=0)
            self._set_status(f"{len(self.cameras)} kamera aktif", "positive")
            self.info_accordion.set_status_text("Mirror aktif" if self.mirror_switch.isChecked() else "Normal")
            c0 = self.cameras[0]
            self.info_readout.setText(f"Device index: {c0['index']} | Capture: {c0['width']}x{c0['height']} | DirectShow")
            if self._current_mode() == "webcam":
                self._start_camera_preview()
        else:
            self.cam_select.set_items(["Tidak ada kamera terdeteksi (Fallback 0)"], index=0)
            self.viewport.set_empty_text("Tidak ada kamera aktif ditemukan. Periksa koneksi lalu pindai ulang.")
            self.info_readout.setText("Tidak ada perangkat kamera yang merespons pada indeks 0-3.")
            self._set_status("Kamera tidak ditemukan", "error")

    def _get_selected_camera_index(self) -> int:
        if not self.cameras:
            return 0
        idx = self.cam_select.current_index()
        if 0 <= idx < len(self.cameras):
            return int(self.cameras[idx]["index"])
        return int(self.cameras[0]["index"])

    def _start_camera_preview(self) -> None:
        self._stop_preview()
        if self._current_mode() != "webcam":
            return
        if not self.cameras:
            return
        cam_info = self.cameras[max(0, min(self.cam_select.current_index(), len(self.cameras) - 1))]
        cam_idx = int(cam_info["index"])
        self.info_readout.setText(
            f"Device index: {cam_info['index']} | Capture: {cam_info['width']}x{cam_info['height']} | DirectShow"
        )
        self.preview_cap = open_webcam_capture(cam_idx, 960, 540)
        if not self.preview_cap.isOpened():
            self.viewport.set_empty_text(f"Kamera {cam_idx} gagal dibuka")
            self._set_status(f"Kamera {cam_idx} gagal dibuka", "error")
            self.preview_cap = None
            return
        self._set_status(f"Pratinjau kamera {cam_idx}", "positive")
        self.preview_timer.start()

    def _tick_preview(self) -> None:
        if self.preview_cap is None or self._current_mode() != "webcam":
            return
        ret, frame = self.preview_cap.read()
        if ret and frame is not None:
            if self.mirror_switch.isChecked():
                frame = cv2.flip(frame, 1)
            self.viewport.set_bgr_frame(frame)

    def _preview_file_thumbnail(self, path_str: str, is_video: bool) -> None:
        p = Path(path_str)
        if not p.exists():
            return
        frame = None
        if is_video:
            cap = cv2.VideoCapture(str(p))
            if cap.isOpened():
                ret, f = cap.read()
                if ret:
                    frame = f
                cap.release()
        else:
            if p.is_dir():
                imgs = [x for x in sorted(p.rglob("*")) if x.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
                if imgs:
                    frame = cv2.imread(str(imgs[0]))
                    self._set_status(f"{len(imgs)} citra ditemukan di folder", "positive")
            else:
                frame = cv2.imread(str(p))

        if frame is not None:
            self.viewport.set_bgr_frame(frame)
            if is_video or not p.is_dir():
                self._set_status(f"Siap: {p.name}", "positive")
        else:
            self.viewport.set_empty_text(f"Tidak dapat memuat pratinjau {p.name}")
            self._set_status("Pratinjau gagal dimuat", "warning")

    def _browse_video(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Pilih File Video BISINDO",
            os.getcwd(),
            "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*.*)",
        )
        if chosen:
            self.alert.clear_message()
            self.video_edit.setText(chosen)
            self._preview_file_thumbnail(chosen, is_video=True)

    def _browse_image_file(self) -> None:
        init_dir = r"E:\Semester 5\C&V\Dataset\data 1\Citra BISINDO"
        if not os.path.exists(init_dir):
            init_dir = os.getcwd()
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Pilih File Citra BISINDO",
            init_dir,
            "Image Files (*.jpg *.jpeg *.png *.bmp);;All Files (*.*)",
        )
        if chosen:
            self.alert.clear_message()
            self.image_edit.setText(chosen)
            self._preview_file_thumbnail(chosen, is_video=False)

    def _browse_image_dir(self) -> None:
        init_dir = r"E:\Semester 5\C&V\Dataset\data 1\Citra BISINDO"
        if not os.path.exists(init_dir):
            init_dir = os.getcwd()
        chosen = QFileDialog.getExistingDirectory(self, "Pilih Folder Citra BISINDO", init_dir)
        if chosen:
            self.alert.clear_message()
            self.image_edit.setText(chosen)
            self._preview_file_thumbnail(chosen, is_video=False)

    def _on_confirm(self) -> None:
        self.alert.clear_message()
        mode = self._current_mode()
        if mode == "webcam":
            cam_idx = self._get_selected_camera_index()
            self._stop_preview()
            self.result = {"source": cam_idx, "mirror": bool(self.mirror_switch.isChecked())}
            self.close()
        elif mode == "video":
            path = self.video_edit.text().strip().strip('"')
            if not path or not os.path.exists(path):
                self.alert.show_message("File video tidak ditemukan. Pilih file yang valid terlebih dahulu.", tone="error")
                return
            self._stop_preview()
            self.result = {"source": path, "mirror": False}
            self.close()
        else:
            path = self.image_edit.text().strip().strip('"')
            if not path or not os.path.exists(path):
                self.alert.show_message("Path citra atau folder tidak ditemukan.", tone="error")
                return
            self._stop_preview()
            self.result = {"source": path, "mirror": False}
            self.close()

    def _on_cancel(self) -> None:
        self._stop_preview()
        self.result = None
        self.close()

    def closeEvent(self, event) -> None:
        self._stop_preview()
        if self._probe_worker is not None and self._probe_worker.isRunning():
            self._probe_worker.wait(800)
        super().closeEvent(event)


def launch_input_selector_gui(
    allow_files: bool = True,
    title: str = "Pilih Input Kamera",
    action_text: str = "Mulai Penerjemah",
) -> Optional[Dict[str, Any]]:
    """
    Opens the Quiet Graphite Instrument input selector and returns:
        {'source': Union[int, str], 'mirror': bool}
    or None if the user cancelled / closed the window.
    """
    app = QApplication.instance()
    owns_app = app is None
    if owns_app:
        app = QApplication(sys.argv if sys.argv else ["bisindo"])

    win = InputSelectorWindow(allow_files=allow_files, title=title, action_text=action_text)
    win.show()

    # Center smoothly on primary screen
    screen = app.primaryScreen()
    if screen is not None:
        avail = screen.availableGeometry()
        win.adjustSize()
        x = avail.x() + (avail.width() - win.width()) // 2
        y = avail.y() + (avail.height() - win.height()) // 2
        win.move(x, y)

    if owns_app:
        app.exec()
    else:
        from PySide6.QtCore import QEventLoop
        loop = QEventLoop()
        win.closed.connect(loop.quit)
        loop.exec()

    return win.result
