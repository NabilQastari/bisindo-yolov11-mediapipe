"""
translator_window.py: Quiet Graphite Instrument desktop window for the
real-time BISINDO hybrid translator pipeline (PySide6).

Replaces the bare OpenCV window with a calm, borderless, tactile instrument UI
featuring a recessed live camera viewport, live subtitle fade overlay,
active prediction & Top-3 telemetry, clickable word predictions, command-pose
hold progress bar, and a collapsed-by-default shortcuts accordion.
"""

import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPainterPath, QShortcut
from src.utils.camera_gui import open_webcam_capture
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from src.ui.components import (
    CalmStatusDot,
    DraggableHeaderBar,
    FloatingCardWindow,
    KeycapBadge,
    QuietAccordion,
    QuietButton,
    QuietToggleSwitch,
    QuietViewport,
    QuietWindowButton,
    RecessedWell,
)
from src.ui.graphite_theme import Tokens, make_mono_font, make_ui_font


class _CommandHoldStrip(QFrame):
    """Subtle #202025 bottom-left strip displaying command hold progress or status."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFixedHeight(36)
        self.setStyleSheet(
            f"""
            QFrame {{
                background: {Tokens.ACCORDION_HDR};
                border-radius: {Tokens.RADIUS_WELL}px;
                border: none;
            }}
            """
        )

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 0, 12, 0)
        lay.setSpacing(10)

        self.dot = CalmStatusDot(Tokens.TEXT_MUTED, self)
        self.lbl = QLabel("Tahan pose huruf stabil untuk mengeja", self)
        self.lbl.setFont(make_ui_font(12, 400))
        self.lbl.setStyleSheet(f"color: {Tokens.TEXT_SECONDARY}; background: transparent;")

        self.bar = _FlatProgressWell(self)
        self.bar.setFixedWidth(136)
        self.bar.setVisible(False)

        lay.addWidget(self.dot)
        lay.addWidget(self.lbl, 1)
        lay.addWidget(self.bar)
        self._last_key: Optional[tuple] = None

    def update_state(
        self,
        cmd_hold: Optional[Tuple[str, float]],
        letter_hold: Optional[Tuple[str, float]],
        lockout: bool,
        toast_text: str,
        toast_alpha: float,
        paused: bool,
    ) -> None:
        if cmd_hold is not None:
            cmd_name, ratio = cmd_hold
            color = Tokens.ACCENT_POSITIVE if cmd_name == "ENTER" else Tokens.ACCENT_INFO
            lbl = "Menahan pose Enter / Kirim" if cmd_name == "ENTER" else "Menahan pose Hapus 1 huruf"
            key = ("cmd", color, lbl, round(ratio, 2), True)
        elif lockout:
            color, lbl, ratio, show_bar = Tokens.ACCENT_WARNING, "Lepas pose perintah...", 0.0, False
            key = ("lock", color, lbl, 0.0, False)
        elif letter_hold is not None:
            ch, ratio = letter_hold
            color, lbl, show_bar = Tokens.ACCENT_INFO, f"Menahan huruf {ch}", True
            key = ("let", color, lbl, round(ratio, 2), True)
        elif toast_text and toast_alpha > 0.05:
            color, lbl, ratio, show_bar = Tokens.ACCENT_POSITIVE, toast_text, 0.0, False
            key = ("toast", color, lbl, 0.0, False)
        elif paused:
            color, lbl, ratio, show_bar = Tokens.ACCENT_WARNING, "Pemutaran dijeda", 0.0, False
            key = ("pause", color, lbl, 0.0, False)
        else:
            color, lbl, ratio, show_bar = Tokens.TEXT_MUTED, "Tahan pose huruf stabil untuk mengeja", 0.0, False
            key = ("idle", color, lbl, 0.0, False)

        if key == self._last_key:
            return
        self._last_key = key
        self.dot.set_color(key[1])
        if self.lbl.text() != key[2]:
            self.lbl.setText(key[2])
        if key[4]:
            self.bar.set_progress(key[3], key[1])
            if not self.bar.isVisible():
                self.bar.setVisible(True)
        elif self.bar.isVisible():
            self.bar.setVisible(False)


class _FlatProgressWell(QWidget):
    """Recessed 6px bar with rounded fill and zero border."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFixedHeight(6)
        self._ratio = 0.0
        self._color = QColor(Tokens.ACCENT_INFO)

    def set_progress(self, ratio: float, hex_color: str) -> None:
        self._ratio = max(0.0, min(1.0, ratio))
        self._color = QColor(hex_color)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect())
        bg_path = QPainterPath()
        bg_path.addRoundedRect(rect, 3.0, 3.0)
        painter.fillPath(bg_path, QColor(Tokens.WELL))

        fill_w = rect.width() * self._ratio
        if fill_w > 1.0:
            fill_rect = QRectF(rect.left(), rect.top(), fill_w, rect.height())
            fill_path = QPainterPath()
            fill_path.addRoundedRect(fill_rect, 3.0, 3.0)
            painter.fillPath(fill_path, self._color)


class _CaptureInferenceWorker(QThread):
    """
    Decoupled producer-consumer worker:
    - Webcam mode spawns a continuous camera grabber thread so DirectShow
      buffer wait (33ms+) overlaps 100% with MediaPipe/YOLO CPU compute and
      always feeds the newest live frame without FIFO lag.
    - GUI thread remains completely non-blocking at full 60 FPS.
    """

    frame_ready = Signal()

    def __init__(self, pipeline: Any, cap: cv2.VideoCapture, is_webcam: bool, source_label: str):
        super().__init__()
        self.pipeline = pipeline
        self.cap = cap
        self.is_webcam = is_webcam
        self.source_label = source_label
        self._running = True
        self._paused = False
        self._lock = threading.Lock()
        self._raw_lock = threading.Lock()
        self._raw_event = threading.Event()
        self._raw_frame: Optional[np.ndarray] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_fps: float = 0.0

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)

    def stop(self) -> None:
        self._running = False
        self._raw_event.set()

    def take_latest(self) -> Tuple[Optional[np.ndarray], float]:
        with self._lock:
            frm = self._latest_frame
            fps = self._latest_fps
            self._latest_frame = None
        return frm, fps

    def _webcam_grab_loop(self) -> None:
        while self._running:
            if self._paused:
                time.sleep(0.025)
                continue
            ret, frame = self.cap.read()
            if not ret or frame is None:
                time.sleep(0.008)
                continue
            with self._raw_lock:
                self._raw_frame = frame
            self._raw_event.set()

    def run(self) -> None:
        grab_thread: Optional[threading.Thread] = None
        if self.is_webcam:
            grab_thread = threading.Thread(target=self._webcam_grab_loop, daemon=True)
            grab_thread.start()

        prev_time = time.perf_counter()
        fps = 0.0
        try:
            while self._running:
                if self._paused:
                    self.msleep(25)
                    continue

                if self.is_webcam:
                    if not self._raw_event.wait(timeout=0.10):
                        continue
                    self._raw_event.clear()
                    with self._raw_lock:
                        frame = self._raw_frame
                        self._raw_frame = None
                    if frame is None:
                        continue
                    if self.pipeline.mirror_mode:
                        frame = cv2.flip(frame, 1)
                else:
                    ret, frame = self.cap.read()
                    if not ret or frame is None:
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue

                now = time.perf_counter()
                fps = 0.9 * fps + 0.1 * (1.0 / max(1e-4, now - prev_time))
                prev_time = now

                annotated = self.pipeline.process_and_annotate_frame(
                    frame, fps=fps, source_label=self.source_label, render_hud=False
                )
                with self._lock:
                    self._latest_frame = annotated
                    self._latest_fps = fps
                self.frame_ready.emit()
        finally:
            if grab_thread is not None:
                grab_thread.join(timeout=1.0)


class BisindoInstrumentWindow(FloatingCardWindow):
    """Main Quiet Graphite Instrument desktop shell driving BisindoPipeline."""

    def __init__(self, pipeline: Any, source: Union[int, str]):
        super().__init__()
        self.pipeline = pipeline
        self.source = source

        # Classify source type
        self.is_image_mode = (
            isinstance(source, str)
            and Path(source).exists()
            and (Path(source).is_dir() or Path(source).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        )
        self.is_webcam = isinstance(source, int)

        self.cap: Optional[cv2.VideoCapture] = None
        self.worker: Optional[_CaptureInferenceWorker] = None
        self.image_files: List[Path] = []
        self.image_idx: int = 0
        self.paused: bool = False
        self.last_annotated: Optional[np.ndarray] = None
        self.source_label: str = ""
        self.fps: float = 0.0
        self._ui_cache: Dict[str, Any] = {}

        self.resize(1056, 676)
        self._build_ui()
        self._bind_shortcuts()
        self._init_source()

        if not self.is_image_mode and self.cap is not None:
            self.worker = _CaptureInferenceWorker(
                self.pipeline, self.cap, self.is_webcam, self.source_label
            )
            self.worker.frame_ready.connect(self._on_worker_frame, Qt.ConnectionType.QueuedConnection)
            self.worker.start()

    def _build_ui(self) -> None:
        # 1. Top Draggable Header
        hdr = DraggableHeaderBar(self, self.card)
        hdr_lay = QHBoxLayout(hdr)
        hdr_lay.setContentsMargins(0, 0, 0, 0)
        hdr_lay.setSpacing(10)

        self.hdr_dot = CalmStatusDot(Tokens.TEXT_MUTED, hdr)
        title_lbl = QLabel("Penerjemah BISINDO", hdr)
        title_lbl.setFont(make_ui_font(15, 600))
        title_lbl.setStyleSheet(f"color: {Tokens.TEXT_PRIMARY}; background: transparent;")

        self.src_lbl = QLabel("", hdr)
        self.src_lbl.setFont(make_ui_font(12, 400))
        self.src_lbl.setStyleSheet(f"color: {Tokens.TEXT_SECONDARY}; background: transparent;")

        self.fps_lbl = QLabel("0.0 FPS", hdr)
        self.fps_lbl.setFont(make_mono_font(11, 500))
        self.fps_lbl.setStyleSheet(
            f"background: {Tokens.WELL}; color: {Tokens.TEXT_SECONDARY}; "
            f"border-radius: {Tokens.RADIUS_KEYCAP}px; padding: 3px 8px;"
        )

        hdr_lay.addWidget(self.hdr_dot)
        hdr_lay.addWidget(title_lbl)
        hdr_lay.addWidget(self.src_lbl)
        hdr_lay.addStretch(1)
        hdr_lay.addWidget(self.fps_lbl)
        hdr_lay.addWidget(KeycapBadge("Esc", hdr))

        min_btn = QuietWindowButton("minimize", hdr)
        min_btn.clicked.connect(self.showMinimized)
        close_btn = QuietWindowButton("close", hdr)
        close_btn.clicked.connect(self.close)
        hdr_lay.addWidget(min_btn)
        hdr_lay.addWidget(close_btn)
        self.card_layout.addWidget(hdr)

        # 2. Main Asymmetric 2-Column Workspace
        body_row = QHBoxLayout()
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(16)

        # Left column: Recessed Viewport + Command/Toast bar
        left_col = QVBoxLayout()
        left_col.setContentsMargins(0, 0, 0, 0)
        left_col.setSpacing(10)

        self.viewport = QuietViewport(self.card)
        self.viewport.setMinimumSize(620, 440)
        self.viewport.set_empty_text("Memuat sumber input...")
        left_col.addWidget(self.viewport, 1)

        self.cmd_strip = _CommandHoldStrip(self.card)
        left_col.addWidget(self.cmd_strip)
        body_row.addLayout(left_col, 1)

        # Right column: Telemetry, Spelling/Suggestions, Controls, Accordion
        right_wrap = QWidget(self.card)
        right_wrap.setFixedWidth(308)
        right_col = QVBoxLayout(right_wrap)
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(12)

        # 2a. Prediction Card
        pred_box = QFrame(right_wrap)
        pred_box.setStyleSheet(
            f"QFrame {{ background: {Tokens.ACCORDION_HDR}; border-radius: {Tokens.RADIUS_WELL}px; border: none; }}"
        )
        p_lay = QVBoxLayout(pred_box)
        p_lay.setContentsMargins(14, 12, 14, 12)
        p_lay.setSpacing(8)

        p_top = QHBoxLayout()
        p_top.setContentsMargins(0, 0, 0, 0)
        p_cap = QLabel("Prediksi Aktif", pred_box)
        p_cap.setFont(make_ui_font(11, 500))
        p_cap.setStyleSheet(f"color: {Tokens.TEXT_MUTED}; background: transparent;")
        self.roi_meta_lbl = QLabel("Menunggu", pred_box)
        self.roi_meta_lbl.setFont(make_mono_font(11, 400))
        self.roi_meta_lbl.setStyleSheet(f"color: {Tokens.TEXT_MUTED}; background: transparent;")
        p_top.addWidget(p_cap)
        p_top.addStretch(1)
        p_top.addWidget(self.roi_meta_lbl)
        p_lay.addLayout(p_top)

        readout_row = QHBoxLayout()
        readout_row.setContentsMargins(0, 0, 0, 0)
        readout_row.setSpacing(10)
        self.letter_lbl = QLabel("-", pred_box)
        self.letter_lbl.setFont(make_ui_font(32, 600))
        self.letter_lbl.setStyleSheet(f"color: {Tokens.TEXT_PRIMARY}; background: transparent;")
        self.conf_lbl = QLabel("--", pred_box)
        self.conf_lbl.setFont(make_mono_font(13, 500))
        self.conf_lbl.setStyleSheet(f"color: {Tokens.TEXT_MUTED}; background: transparent;")
        self.disambig_lbl = QLabel("", pred_box)
        self.disambig_lbl.setFont(make_ui_font(11, 400))
        self.disambig_lbl.setStyleSheet(f"color: {Tokens.ACCENT_INFO}; background: transparent;")
        self.disambig_lbl.setWordWrap(True)

        readout_row.addWidget(self.letter_lbl)
        readout_row.addWidget(self.conf_lbl)
        readout_row.addStretch(1)
        readout_row.addWidget(self.disambig_lbl)
        p_lay.addLayout(readout_row)

        self.top3_lbl = QLabel("Top-3: -", pred_box)
        self.top3_lbl.setFont(make_mono_font(11, 400))
        self.top3_lbl.setStyleSheet(f"color: {Tokens.TEXT_SECONDARY}; background: transparent;")
        p_lay.addWidget(self.top3_lbl)
        right_col.addWidget(pred_box)

        # 2b. Spelling Draft + Clickable Word Predictions
        draft_hdr = QHBoxLayout()
        draft_hdr.setContentsMargins(2, 0, 2, 0)
        d_title = QLabel("Ejaan & Saran Kata", right_wrap)
        d_title.setFont(make_ui_font(11, 500))
        d_title.setStyleSheet(f"color: {Tokens.TEXT_MUTED}; background: transparent;")
        draft_hdr.addWidget(d_title)
        draft_hdr.addStretch(1)
        right_col.addLayout(draft_hdr)

        self.draft_well = RecessedWell(Tokens.RADIUS_WELL, right_wrap)
        self.draft_well.setMinimumHeight(52)
        d_well_lay = QVBoxLayout(self.draft_well)
        d_well_lay.setContentsMargins(12, 10, 12, 10)
        self.draft_lbl = QLabel("|", self.draft_well)
        self.draft_lbl.setFont(make_mono_font(14, 500))
        self.draft_lbl.setStyleSheet(f"color: {Tokens.TEXT_PRIMARY}; background: transparent;")
        self.draft_lbl.setWordWrap(True)
        d_well_lay.addWidget(self.draft_lbl)
        right_col.addWidget(self.draft_well)

        # Dynamic suggestion chips row
        self.sugg_row = QHBoxLayout()
        self.sugg_row.setContentsMargins(0, 0, 0, 0)
        self.sugg_row.setSpacing(6)
        self.sugg_buttons: List[QuietButton] = []
        self.sugg_placeholder = QLabel("Saran kata muncul saat mengeja", right_wrap)
        self.sugg_placeholder.setFont(make_ui_font(11, 400))
        self.sugg_placeholder.setStyleSheet(f"color: {Tokens.TEXT_MUTED}; background: transparent;")
        self.sugg_row.addWidget(self.sugg_placeholder)
        right_col.addLayout(self.sugg_row)

        self.enter_hint_lbl = QLabel("5-Jari / Enter: eja huruf untuk saran atau kirim", right_wrap)
        self.enter_hint_lbl.setFont(make_ui_font(11, 400))
        self.enter_hint_lbl.setStyleSheet(f"color: {Tokens.TEXT_MUTED}; background: transparent;")
        right_col.addWidget(self.enter_hint_lbl)

        # Edit / Commit Action Row
        edit_row = QHBoxLayout()
        edit_row.setContentsMargins(0, 0, 0, 0)
        edit_row.setSpacing(6)

        self.enter_btn: Optional[QuietButton] = None
        if self.is_image_mode:
            prev_btn = QuietButton("Sebelumnya", "secondary", "P", right_wrap)
            prev_btn.clicked.connect(self._prev_image)
            next_btn = QuietButton("Berikutnya", "primary", "N", right_wrap)
            next_btn.clicked.connect(self._next_image)
            edit_row.addWidget(prev_btn, 1)
            edit_row.addWidget(next_btn, 1)
        else:
            sp_btn = QuietButton("Spasi", "secondary", "Space", right_wrap)
            sp_btn.clicked.connect(self._on_space_action)
            bk_btn = QuietButton("Hapus", "secondary", "Bksp", right_wrap)
            bk_btn.clicked.connect(self._on_backspace)
            self.enter_btn = QuietButton("Kirim", "primary", "Enter", right_wrap)
            self.enter_btn.clicked.connect(self._on_enter)
            edit_row.addWidget(sp_btn)
            edit_row.addWidget(bk_btn)
            edit_row.addWidget(self.enter_btn, 1)
        right_col.addLayout(edit_row)

        # 2c. Tactile Toggles & Secondary Utility Row
        ctrl_box = QFrame(right_wrap)
        ctrl_box.setStyleSheet(
            f"QFrame {{ background: {Tokens.ACCORDION_HDR}; border-radius: {Tokens.RADIUS_WELL}px; border: none; }}"
        )
        c_lay = QVBoxLayout(ctrl_box)
        c_lay.setContentsMargins(14, 10, 14, 10)
        c_lay.setSpacing(10)

        # Mirror row
        m_row = QHBoxLayout()
        m_row.setContentsMargins(0, 0, 0, 0)
        m_row.setSpacing(8)
        m_lbl = QLabel("Mirror kamera", ctrl_box)
        m_lbl.setFont(make_ui_font(12, 500))
        m_lbl.setStyleSheet(f"color: {Tokens.TEXT_PRIMARY}; background: transparent;")
        self.mirror_switch = QuietToggleSwitch(checked=bool(self.pipeline.mirror_mode), parent=ctrl_box)
        self.mirror_switch.toggled.connect(self._on_mirror_toggled)
        m_row.addWidget(m_lbl, 1)
        m_row.addWidget(KeycapBadge("M", ctrl_box))
        m_row.addWidget(self.mirror_switch)
        c_lay.addLayout(m_row)

        # Command pose row
        g_row = QHBoxLayout()
        g_row.setContentsMargins(0, 0, 0, 0)
        g_row.setSpacing(8)
        g_lbl = QLabel("Pose perintah", ctrl_box)
        g_lbl.setFont(make_ui_font(12, 500))
        g_lbl.setStyleSheet(f"color: {Tokens.TEXT_PRIMARY}; background: transparent;")
        self.cmd_switch = QuietToggleSwitch(checked=bool(self.pipeline.command_poses_enabled), parent=ctrl_box)
        self.cmd_switch.toggled.connect(self._on_cmd_toggled)
        g_row.addWidget(g_lbl, 1)
        g_row.addWidget(KeycapBadge("G", ctrl_box))
        g_row.addWidget(self.cmd_switch)
        c_lay.addLayout(g_row)
        right_col.addWidget(ctrl_box)

        util_row = QHBoxLayout()
        util_row.setContentsMargins(0, 0, 0, 0)
        util_row.setSpacing(6)
        snap_btn = QuietButton("Simpan Foto", "secondary", "S", right_wrap)
        snap_btn.clicked.connect(self._save_snapshot)
        clr_btn = QuietButton("Bersihkan", "secondary", "C", right_wrap)
        clr_btn.clicked.connect(self._clear_text)
        util_row.addWidget(snap_btn, 1)
        util_row.addWidget(clr_btn, 1)
        right_col.addLayout(util_row)

        if not self.is_webcam and not self.is_image_mode:
            self.pause_btn = QuietButton("Jeda Video", "secondary", "Space", right_wrap)
            self.pause_btn.clicked.connect(self._toggle_pause)
            right_col.addWidget(self.pause_btn)

        # 2d. Borderless Collapsible Accordion (collapsed by default)
        self.guide_accordion = QuietAccordion(
            "Panduan Pose & Pintasan",
            status_text="Pose aktif" if self.pipeline.command_poses_enabled else "Nonaktif",
            expanded=False,
            parent=right_wrap,
        )
        scroll = QScrollArea(self.guide_accordion.body)
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(138)
        scroll_inner = QWidget(scroll)
        sc_lay = QVBoxLayout(scroll_inner)
        sc_lay.setContentsMargins(0, 0, 6, 0)
        sc_lay.setSpacing(6)

        guide_items = [
            ("5 Jari Terbuka", "Pilih kata / Kirim"),
            ("Pose ILY", "Hapus 1 huruf"),
            ("M", "Mirror kamera"),
            ("G", "Toggle pose perintah"),
            ("Space", "Tambah spasi / Jeda"),
            ("Bksp", "Hapus 1 huruf"),
            ("Enter", "Pilih / Kirim"),
            ("S", "Simpan tangkapan"),
            ("C", "Bersihkan teks"),
            ("Esc", "Tutup instrumen"),
        ]
        for k, desc in guide_items:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            row.addWidget(KeycapBadge(k, scroll_inner))
            dl = QLabel(desc, scroll_inner)
            dl.setFont(make_ui_font(11, 400))
            dl.setStyleSheet(f"color: {Tokens.TEXT_SECONDARY}; background: transparent;")
            row.addWidget(dl, 1)
            sc_lay.addLayout(row)
        sc_lay.addStretch(1)
        scroll.setWidget(scroll_inner)
        self.guide_accordion.body_layout.addWidget(scroll)
        right_col.addWidget(self.guide_accordion)

        right_col.addStretch(1)
        body_row.addWidget(right_wrap)
        self.card_layout.addLayout(body_row, 1)

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self.close)
        QShortcut(QKeySequence("Q"), self, activated=self.close)
        QShortcut(QKeySequence("M"), self, activated=lambda: self.mirror_switch.toggle())
        QShortcut(QKeySequence("G"), self, activated=lambda: self.cmd_switch.toggle())
        QShortcut(QKeySequence("S"), self, activated=self._save_snapshot)
        QShortcut(QKeySequence("C"), self, activated=self._clear_text)
        QShortcut(QKeySequence(Qt.Key.Key_Backspace), self, activated=self._on_backspace)
        QShortcut(QKeySequence("B"), self, activated=self._on_backspace)
        QShortcut(QKeySequence(Qt.Key.Key_Return), self, activated=self._on_enter)
        QShortcut(QKeySequence(Qt.Key.Key_Enter), self, activated=self._on_enter)
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self._on_space_action)
        if self.is_image_mode:
            QShortcut(QKeySequence("N"), self, activated=self._next_image)
            QShortcut(QKeySequence("P"), self, activated=self._prev_image)

    def _init_source(self) -> None:
        if self.is_image_mode:
            p = Path(str(self.source))
            exts = {".jpg", ".jpeg", ".png", ".bmp"}
            self.image_files = [p] if p.is_file() else [x for x in sorted(p.rglob("*")) if x.suffix.lower() in exts]
            if not self.image_files:
                self.viewport.set_empty_text("Tidak ada file citra ditemukan")
                return
            self._process_static_image()
            return

        if self.is_webcam:
            self.cap = open_webcam_capture(int(self.source), 1280, 720)
            self.source_label = f"Kamera {self.source}"
        else:
            self.cap = cv2.VideoCapture(str(self.source))
            self.source_label = f"Video: {Path(str(self.source)).name}"

        if not self.cap.isOpened():
            self.cap = None
            self.hdr_dot.set_color(Tokens.ACCENT_ERROR)
            self.src_lbl.setText(f"{self.source_label} (gagal dibuka)")
            self.viewport.set_empty_text(f"Gagal membuka sumber input: {self.source}")
            return

        self.src_lbl.setText(self.source_label)

    def _process_static_image(self) -> None:
        if not self.image_files:
            return
        cur = self.image_files[self.image_idx]
        frame = cv2.imread(str(cur))
        self.source_label = f"Citra {self.image_idx + 1}/{len(self.image_files)}: {cur.name}"
        self.src_lbl.setText(self.source_label)
        if frame is None:
            self.viewport.set_empty_text(f"Gagal membaca {cur.name}")
            return
        self.pipeline.prob_buffer.clear()
        annotated = self.pipeline.process_and_annotate_frame(
            frame, fps=0.0, source_label=self.source_label, bypass_velocity_filter=True, render_hud=False
        )
        self.last_annotated = annotated
        self.viewport.set_bgr_frame(annotated)
        self._sync_telemetry()

    def _prev_image(self) -> None:
        if self.image_files:
            self.image_idx = (self.image_idx - 1 + len(self.image_files)) % len(self.image_files)
            self._process_static_image()

    def _next_image(self) -> None:
        if self.image_files:
            self.image_idx = (self.image_idx + 1) % len(self.image_files)
            self._process_static_image()

    def _on_worker_frame(self) -> None:
        if self.worker is None:
            return
        annotated, fps = self.worker.take_latest()
        if annotated is None:
            return
        self.fps = fps
        self.last_annotated = annotated
        self.viewport.set_bgr_frame(annotated)
        self._sync_telemetry()

    def _sync_telemetry(self) -> None:
        t: Dict[str, Any] = getattr(self.pipeline, "last_telemetry", {})
        c = self._ui_cache
        state = t.get("state", "ABSENT")

        dot_color = (
            Tokens.ACCENT_POSITIVE if state == "STABLE"
            else (Tokens.ACCENT_WARNING if state == "TRANSITION" else Tokens.TEXT_MUTED)
        )
        self.hdr_dot.set_color(dot_color)

        fps_txt = f"{self.fps:.1f} FPS" if not self.is_image_mode else "Citra Statis"
        if c.get("fps_txt") != fps_txt:
            c["fps_txt"] = fps_txt
            self.fps_lbl.setText(fps_txt)

        roi_mode = t.get("roi_mode", "idle")
        speed = t.get("speed", 0.0)
        meta_txt = f"{roi_mode} · v={speed:.2f}"
        if c.get("meta_txt") != meta_txt:
            c["meta_txt"] = meta_txt
            self.roi_meta_lbl.setText(meta_txt)

        letter = t.get("letter", "-")
        conf = t.get("conf", 0.0)
        if c.get("letter") != letter:
            c["letter"] = letter
            self.letter_lbl.setText(letter)

        letter_tone = "active" if letter != "-" else "muted"
        if c.get("letter_tone") != letter_tone:
            c["letter_tone"] = letter_tone
            fg = Tokens.TEXT_PRIMARY if letter_tone == "active" else Tokens.TEXT_MUTED
            self.letter_lbl.setStyleSheet(f"color: {fg}; background: transparent;")

        conf_txt = f"{conf * 100:.0f}%" if letter != "-" else "--"
        if c.get("conf_txt") != conf_txt:
            c["conf_txt"] = conf_txt
            self.conf_lbl.setText(conf_txt)

        conf_col = (
            Tokens.ACCENT_POSITIVE if (letter != "-" and conf >= 0.65)
            else (Tokens.ACCENT_WARNING if letter != "-" else Tokens.TEXT_MUTED)
        )
        if c.get("conf_col") != conf_col:
            c["conf_col"] = conf_col
            self.conf_lbl.setStyleSheet(f"color: {conf_col}; background: transparent;")

        note = t.get("disambig_note") or ""
        if c.get("note") != note:
            c["note"] = note
            self.disambig_lbl.setText(note)

        top3 = t.get("top3", [])
        top3_txt = "  ".join(f"{ch} {p * 100:.0f}%" for ch, p in top3) if top3 else "Top-3: -"
        if c.get("top3_txt") != top3_txt:
            c["top3_txt"] = top3_txt
            self.top3_lbl.setText(top3_txt)

        draft = "".join(self.pipeline.recognized_letters)
        draft_txt = f"{draft[-48:]}|" if draft else "|"
        if c.get("draft_txt") != draft_txt:
            c["draft_txt"] = draft_txt
            self.draft_lbl.setText(draft_txt)

        # Update suggestion chips only when changed
        suggs = list(self.pipeline.current_suggestions)
        if c.get("suggs") != suggs:
            c["suggs"] = suggs
            self._render_suggestions(suggs)

        # Update live fading subtitle & toast directly
        now = time.perf_counter()
        sub_txt = self.pipeline.subtitle_text
        sub_alpha = (
            min(1.0, (self.pipeline.subtitle_until - now) / 1.2)
            if (sub_txt and now < self.pipeline.subtitle_until)
            else 0.0
        )
        toast_txt = self.pipeline.toast_text
        toast_alpha = (
            min(1.0, (self.pipeline.toast_until - now) / 0.5)
            if (toast_txt and now < self.pipeline.toast_until)
            else 0.0
        )

        # Cache Enter action clarity label + button text
        enter_kind, enter_target = self.pipeline._get_enter_action_summary()
        enter_key = (enter_kind, enter_target)
        if c.get("enter_key") != enter_key:
            c["enter_key"] = enter_key
            if enter_kind == "complete" and enter_target:
                self.enter_hint_lbl.setText(f"5-Jari / Enter: lengkapi -> {enter_target}")
                self.enter_hint_lbl.setStyleSheet(f"color: {Tokens.ACCENT_INFO}; background: transparent;")
                if self.enter_btn is not None:
                    self.enter_btn.set_button_text(f"Pilih {enter_target[:10]}")
            elif enter_kind == "submit":
                self.enter_hint_lbl.setText("5-Jari / Enter: kirim kalimat ke subtitle")
                self.enter_hint_lbl.setStyleSheet(f"color: {Tokens.ACCENT_POSITIVE}; background: transparent;")
                if self.enter_btn is not None:
                    self.enter_btn.set_button_text("Kirim")
            else:
                self.enter_hint_lbl.setText("5-Jari / Enter: eja huruf untuk saran atau kirim")
                self.enter_hint_lbl.setStyleSheet(f"color: {Tokens.TEXT_MUTED}; background: transparent;")
                if self.enter_btn is not None:
                    self.enter_btn.set_button_text("Kirim")

        self.viewport.set_subtitle(sub_txt if sub_alpha > 0.0 else "", sub_alpha)
        self.cmd_strip.update_state(
            t.get("cmd_hold"),
            t.get("letter_hold"),
            bool(t.get("lockout", False)),
            toast_txt if toast_alpha > 0.0 else "",
            toast_alpha,
            self.paused,
        )

    def _render_suggestions(self, suggs: List[str]) -> None:
        existing = [b.button_text() for b in self.sugg_buttons]
        if existing == suggs and ((len(suggs) > 0) != self.sugg_placeholder.isVisible()):
            return

        for b in self.sugg_buttons:
            self.sugg_row.removeWidget(b)
            b.hide()
            b.setParent(None)
            b.deleteLater()
        self.sugg_buttons.clear()

        if not suggs:
            self.sugg_placeholder.setVisible(True)
            return

        self.sugg_placeholder.setVisible(False)
        for idx, word in enumerate(suggs[:3]):
            btn = QuietButton(word, variant="secondary", keycap="Enter" if idx == 0 else None, parent=self.card)
            btn.setFixedHeight(28)
            btn.clicked.connect(lambda _=False, w=word: self._accept_word(w))
            self.sugg_row.addWidget(btn)
            self.sugg_buttons.append(btn)

    def _accept_word(self, word: str) -> None:
        self.pipeline.accept_suggestion(word)
        self._sync_telemetry()

    def _on_mirror_toggled(self, checked: bool) -> None:
        self.pipeline.mirror_mode = checked
        self.pipeline.prob_buffer.clear()
        self.pipeline.velocity_filter.reset()

    def _on_cmd_toggled(self, checked: bool) -> None:
        self.pipeline.command_poses_enabled = checked
        self.pipeline._reset_cmd_hold()
        self.guide_accordion.set_status_text("Pose aktif" if checked else "Nonaktif")

    def _on_space_action(self) -> None:
        if self.is_webcam:
            self.pipeline.recognized_letters.append(" ")
            self.pipeline._update_suggestions()
            self._sync_telemetry()
        elif not self.is_image_mode:
            self._toggle_pause()

    def _toggle_pause(self) -> None:
        self.paused = not self.paused
        if self.worker is not None:
            self.worker.set_paused(self.paused)
        if hasattr(self, "pause_btn"):
            self.pause_btn.set_button_text("Lanjutkan" if self.paused else "Jeda Video")
        self._sync_telemetry()

    def _on_backspace(self) -> None:
        self.pipeline._trigger_backspace()
        self._sync_telemetry()

    def _on_enter(self) -> None:
        self.pipeline._trigger_enter()
        self._sync_telemetry()

    def _clear_text(self) -> None:
        self.pipeline.recognized_letters.clear()
        self.pipeline.last_stable_letter = ""
        self.pipeline.stable_letter_frames = 0
        self.pipeline.current_suggestions = []
        self.pipeline.subtitle_text = ""
        self.pipeline.subtitle_until = 0.0
        self.pipeline._show_toast("Teks dibersihkan", 1.2)
        self._sync_telemetry()

    def _save_snapshot(self) -> None:
        if self.last_annotated is None:
            return
        name = f"snapshot_{int(time.time())}.jpg"
        cv2.imwrite(name, self.last_annotated)
        self.pipeline._show_toast(f"Tersimpan: {name}", 1.6)
        self._sync_telemetry()

    def closeEvent(self, event) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(1500)
            self.worker = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.pipeline.detector.close()
        super().closeEvent(event)


def launch_translator_window(pipeline: Any, source: Union[int, str]) -> None:
    """Runs the Quiet Graphite Instrument translator desktop window."""
    app = QApplication.instance()
    owns_app = app is None
    if owns_app:
        app = QApplication(["bisindo-translator"])

    win = BisindoInstrumentWindow(pipeline, source)
    win.show()

    screen = app.primaryScreen()
    if screen is not None:
        avail = screen.availableGeometry()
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
