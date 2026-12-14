"""
components.py: Reusable PySide6 widgets implementing the
"Quiet Graphite Instrument" design system.

Every widget adheres strictly to:
- Zero borders or outline strokes anywhere
- Depth exclusively through neutral surface steps and painted shadows
- 4px spacing grid and nested radius hierarchy (16 / 10 / 8 / 5)
- Max font weight 600, calm real-state semantic accents, clean concise copy
"""

from typing import List, Optional, Tuple
import numpy as np

from PySide6.QtCore import (
    QEasingCurve,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    Property,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.ui.graphite_theme import (
    GLOBAL_BORDERLESS_QSS,
    Tokens,
    apply_airy_drop_shadow,
    make_mono_font,
    make_ui_font,
    paint_inner_shadow,
)


class GraphiteCardShell(QFrame):
    """Main floating surface with #1c1c20 -> #18181b vertical shift and 16px radius."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("GraphiteCardShell")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect())
        grad = QLinearGradient(0.0, 0.0, 0.0, rect.height())
        grad.setColorAt(0.0, QColor(Tokens.CARD_TOP))
        grad.setColorAt(1.0, QColor(Tokens.CARD_BOTTOM))
        path = QPainterPath()
        path.addRoundedRect(rect, Tokens.RADIUS_CARD, Tokens.RADIUS_CARD)
        painter.fillPath(path, grad)


def _bake_card_shadow_pixmap(win_w: int, win_h: int, card_geom, dpr: float) -> QPixmap:
    """
    Renders the exact airy drop shadow (blur 28px, offset (0, 8), alpha 64) ONCE
    per window size so live video frames incur 0ms Gaussian blur overhead.
    """
    from PySide6.QtWidgets import QGraphicsDropShadowEffect, QGraphicsPixmapItem, QGraphicsScene

    pw = max(1, int(round(win_w * dpr)))
    ph = max(1, int(round(win_h * dpr)))
    shape_pix = QPixmap(pw, ph)
    shape_pix.setDevicePixelRatio(dpr)
    shape_pix.fill(Qt.GlobalColor.transparent)

    p = QPainter(shape_pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    path = QPainterPath()
    path.addRoundedRect(QRectF(card_geom), Tokens.RADIUS_CARD, Tokens.RADIUS_CARD)
    p.fillPath(path, QColor(20, 20, 24, 255))
    p.end()

    scene = QGraphicsScene()
    item = QGraphicsPixmapItem(shape_pix)
    eff = QGraphicsDropShadowEffect(scene)
    eff.setBlurRadius(28)
    eff.setOffset(0, 8)
    eff.setColor(QColor(0, 0, 0, 64))
    item.setGraphicsEffect(eff)
    scene.addItem(item)

    out_pix = QPixmap(pw, ph)
    out_pix.setDevicePixelRatio(dpr)
    out_pix.fill(Qt.GlobalColor.transparent)
    sp = QPainter(out_pix)
    sp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    scene.render(sp, QRectF(0, 0, win_w, win_h), QRectF(0, 0, win_w, win_h))
    sp.end()
    return out_pix


class FloatingCardWindow(QWidget):
    """
    Frameless translucent desktop window housing a GraphiteCardShell
    with 26px outer shadow clearance and cached drop shadow.
    """

    closed = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowMinimizeButtonHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setStyleSheet(GLOBAL_BORDERLESS_QSS)

        self._drag_offset: Optional[QPoint] = None
        self._shadow_pixmap: Optional[QPixmap] = None
        self._shadow_key = None

        outer = QVBoxLayout(self)
        m = Tokens.OUTER_SHADOW_MARGIN
        outer.setContentsMargins(m, m, m, m)
        outer.setSpacing(0)

        self.card = GraphiteCardShell(self)
        outer.addWidget(self.card)

        self.card_layout = QVBoxLayout(self.card)
        self.card_layout.setContentsMargins(
            Tokens.CARD_PAD_H, Tokens.CARD_PAD_V, Tokens.CARD_PAD_H, Tokens.CARD_PAD_V
        )
        self.card_layout.setSpacing(Tokens.GROUP_GAP)

    def paintEvent(self, event) -> None:
        cg = self.card.geometry()
        if cg.width() <= 0 or cg.height() <= 0:
            return
        dpr = max(1.0, float(self.devicePixelRatioF()))
        key = (self.width(), self.height(), cg.x(), cg.y(), cg.width(), cg.height(), dpr)
        if self._shadow_pixmap is None or self._shadow_key != key:
            self._shadow_pixmap = _bake_card_shadow_pixmap(self.width(), self.height(), cg, dpr)
            self._shadow_key = key
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._shadow_pixmap)

    def begin_drag(self, global_pos: QPoint) -> None:
        self._drag_offset = global_pos - self.frameGeometry().topLeft()

    def move_drag(self, global_pos: QPoint) -> None:
        if self._drag_offset is not None:
            self.move(global_pos - self._drag_offset)

    def end_drag(self) -> None:
        self._drag_offset = None

    def closeEvent(self, event) -> None:
        self.closed.emit()
        super().closeEvent(event)


class DraggableHeaderBar(QWidget):
    """Borderless draggable top bar with calm dot, title, subtitle, and icon controls."""

    def __init__(self, window_host: FloatingCardWindow, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._host = window_host
        self.setCursor(Qt.CursorShape.ArrowCursor)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._host.begin_drag(event.globalPosition().toPoint())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._host.move_drag(event.globalPosition().toPoint())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._host.end_drag()
        super().mouseReleaseEvent(event)


class RecessedWell(QFrame):
    """Recessed #101012 container (10px radius) with subtle top and left inner shadow."""

    def __init__(self, radius: int = Tokens.RADIUS_WELL, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._radius = radius
        self._bg_color = QColor(Tokens.WELL)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def set_well_color(self, hex_color: str) -> None:
        self._bg_color = QColor(hex_color)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect())
        path = QPainterPath()
        path.addRoundedRect(rect, self._radius, self._radius)
        painter.fillPath(path, self._bg_color)
        paint_inner_shadow(painter, rect, self._radius)


class QuietLineEdit(RecessedWell):
    """Borderless text input recessed inside a #101012 well with subtle focus step."""

    textChanged = Signal(str)

    def __init__(self, placeholder: str = "", parent: Optional[QWidget] = None):
        super().__init__(radius=Tokens.RADIUS_WELL, parent=parent)
        self.setFixedHeight(Tokens.BTN_HEIGHT)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 0, 12, 0)
        layout.setSpacing(6)

        self.edit = QLineEdit(self)
        self.edit.setPlaceholderText(placeholder)
        self.edit.setFont(make_ui_font(12, 400))
        self.edit.setStyleSheet(
            f"""
            QLineEdit {{
                background: transparent;
                color: {Tokens.TEXT_PRIMARY};
                border: none;
                padding: 0px;
                selection-background-color: {Tokens.ACCENT_INFO};
                selection-color: #0f1115;
            }}
            """
        )
        self.edit.textChanged.connect(self.textChanged.emit)
        self.edit.installEventFilter(self)
        layout.addWidget(self.edit)

    def eventFilter(self, obj, event) -> bool:
        if obj is self.edit:
            t = event.type()
            if t == event.Type.FocusIn:
                self.set_well_color("#141418")
            elif t == event.Type.FocusOut:
                self.set_well_color(Tokens.WELL)
        return super().eventFilter(obj, event)

    def text(self) -> str:
        return self.edit.text()

    def setText(self, value: str) -> None:
        self.edit.setText(value)


class QuietViewport(RecessedWell):
    """
    Recessed #101012 rounded camera/image viewport with soft inner shadow overlay
    and optional bottom-centered borderless fading subtitle bar.
    """

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(radius=Tokens.RADIUS_WELL, parent=parent)
        self._pixmap: Optional[QPixmap] = None
        self._empty_text: str = "Memindai kamera..."
        self._subtitle_text: str = ""
        self._subtitle_alpha: float = 0.0

    def set_empty_text(self, text: str) -> None:
        self._pixmap = None
        self._empty_text = text
        self.update()

    def set_bgr_frame(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr is None or frame_bgr.size == 0:
            return
        if not frame_bgr.flags["C_CONTIGUOUS"]:
            frame_bgr = np.ascontiguousarray(frame_bgr)
        h, w = frame_bgr.shape[:2]
        qimg = QImage(frame_bgr.data, w, h, frame_bgr.strides[0], QImage.Format.Format_BGR888)
        self._pixmap = QPixmap.fromImage(qimg)
        self.update()

    def set_subtitle(self, text: str, alpha: float) -> None:
        clamped = max(0.0, min(1.0, alpha))
        if self._subtitle_text == text and abs(self._subtitle_alpha - clamped) < 0.015:
            return
        self._subtitle_text = text
        self._subtitle_alpha = clamped
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = QRectF(self.rect())
        clip_path = QPainterPath()
        clip_path.addRoundedRect(rect, self._radius, self._radius)

        painter.save()
        painter.setClipPath(clip_path)
        painter.fillRect(rect, QColor(Tokens.WELL))

        if self._pixmap is not None and not self._pixmap.isNull():
            pw = self._pixmap.width()
            ph = self._pixmap.height()
            if pw > 0 and ph > 0:
                scale = min(rect.width() / pw, rect.height() / ph)
                tw = pw * scale
                th = ph * scale
                tx = (rect.width() - tw) * 0.5
                ty = (rect.height() - th) * 0.5
                painter.drawPixmap(QRectF(tx, ty, tw, th), self._pixmap, QRectF(0, 0, pw, ph))
        else:
            painter.setFont(make_ui_font(13, 400))
            painter.setPen(QColor(Tokens.TEXT_MUTED))
            painter.drawText(rect.adjusted(20, 12, -20, -12), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._empty_text)

        # Fading live subtitle overlay inside bottom of viewport
        if self._subtitle_text and self._subtitle_alpha > 0.02:
            sub_font = make_ui_font(18, 600)
            painter.setFont(sub_font)
            fm = painter.fontMetrics()
            max_w = max(120, int(rect.width()) - 48)
            elided = fm.elidedText(self._subtitle_text, Qt.TextElideMode.ElideLeft, max_w - 28)
            text_w = fm.horizontalAdvance(elided)
            pill_w = min(max_w, text_w + 32)
            pill_h = 38
            px = (rect.width() - pill_w) * 0.5
            py = rect.height() - pill_h - 16
            pill_rect = QRectF(px, py, pill_w, pill_h)
            pill_path = QPainterPath()
            pill_path.addRoundedRect(pill_rect, Tokens.RADIUS_WELL, Tokens.RADIUS_WELL)
            bg_alpha = int(224 * self._subtitle_alpha)
            fg_alpha = int(245 * self._subtitle_alpha)
            painter.fillPath(pill_path, QColor(16, 16, 18, bg_alpha))
            painter.setPen(QColor(237, 237, 237, fg_alpha))
            painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, elided)

        painter.restore()

        # Paint soft top & left inner shadow on top of edge so viewport reads recessed
        paint_inner_shadow(painter, rect, self._radius)


class CalmStatusDot(QWidget):
    """Solid 8px circle indicating real active state with zero glow and zero pulse."""

    def __init__(self, color: str = Tokens.TEXT_MUTED, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._color = QColor(color)
        self.setFixedSize(8, 8)

    def set_color(self, hex_color: str) -> None:
        new_c = QColor(hex_color)
        if new_c != self._color:
            self._color = new_c
            self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._color)
        painter.drawEllipse(QRectF(0.0, 0.0, 8.0, 8.0))


class KeycapBadge(QLabel):
    """Borderless #222226 pill (5px radius) in Cascadia Mono / Consolas 11px."""

    def __init__(self, key_text: str, parent: Optional[QWidget] = None):
        super().__init__(key_text, parent)
        self.setFont(make_mono_font(11, 500))
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet(
            f"""
            QLabel {{
                background: {Tokens.KEYCAP};
                color: {Tokens.TEXT_SECONDARY};
                border-radius: {Tokens.RADIUS_KEYCAP}px;
                padding: 2px 6px;
                border: none;
            }}
            """
        )


class QuietButton(QPushButton):
    """
    Borderless 32px tactile button with surface-step hover/pressed/focus states
    and optional crisp inline keycap badge rendered with exact sizeHint calculation.
    variant: 'secondary' | 'primary' | 'ghost'
    """

    def __init__(
        self,
        text: str = "",
        variant: str = "secondary",
        keycap: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(text, parent)
        self._variant = variant
        self._label_text = text
        self._keycap = keycap
        self._hovered = False
        self._pressed = False
        self._weight = 600 if variant == "primary" else 500

        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(Tokens.BTN_HEIGHT)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFont(make_ui_font(12, self._weight))

    def button_text(self) -> str:
        return self._label_text

    def set_button_text(self, text: str) -> None:
        self._label_text = text
        self.setText(text)
        self.updateGeometry()
        self.update()

    def sizeHint(self) -> QSize:
        from PySide6.QtGui import QFontMetrics
        ui_fm = QFontMetrics(make_ui_font(12, self._weight))
        w = ui_fm.horizontalAdvance(self._label_text) + 24
        if self._keycap:
            cap_fm = QFontMetrics(make_mono_font(11, 500))
            cap_w = cap_fm.horizontalAdvance(self._keycap) + 12
            w += 8 + cap_w
        return QSize(max(44, w), self.height() if self.height() > 0 else Tokens.BTN_HEIGHT)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self._pressed = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._pressed = False
        self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:
        from PySide6.QtGui import QFontMetrics
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect())

        enabled = self.isEnabled()
        active = self._hovered or self.hasFocus()
        if self._variant == "primary":
            if not enabled:
                bg = QColor(Tokens.CONTROL)
                fg = QColor(Tokens.TEXT_MUTED)
            elif self._pressed:
                bg = QColor(Tokens.CTA_PRESSED)
                fg = QColor(Tokens.CTA_FG)
            elif active:
                bg = QColor(Tokens.CTA_HOVER)
                fg = QColor(Tokens.CTA_FG)
            else:
                bg = QColor(Tokens.CTA_BG)
                fg = QColor(Tokens.CTA_FG)
        elif self._variant == "ghost":
            fg = QColor(Tokens.TEXT_PRIMARY if active else Tokens.TEXT_SECONDARY)
            if self._pressed:
                bg = QColor(Tokens.CONTROL_PRESSED)
            elif active:
                bg = QColor(Tokens.CONTROL)
            else:
                bg = QColor(0, 0, 0, 0)
        else:
            fg = QColor(Tokens.TEXT_MUTED if not enabled else Tokens.TEXT_PRIMARY)
            if not enabled:
                bg = QColor(Tokens.ACCORDION_HDR)
            elif self._pressed:
                bg = QColor(Tokens.CONTROL_PRESSED)
            elif active:
                bg = QColor(Tokens.CONTROL_HOVER)
            else:
                bg = QColor(Tokens.CONTROL)

        if bg.alpha() > 0:
            path = QPainterPath()
            path.addRoundedRect(rect, Tokens.RADIUS_CONTROL, Tokens.RADIUS_CONTROL)
            painter.fillPath(path, bg)

        ui_font = make_ui_font(12, self._weight)
        ui_fm = QFontMetrics(ui_font)
        txt_w = ui_fm.horizontalAdvance(self._label_text)

        if self._keycap:
            cap_font = make_mono_font(11, 500)
            cap_fm = QFontMetrics(cap_font)
            cap_w = cap_fm.horizontalAdvance(self._keycap) + 12
            total_w = txt_w + 8 + cap_w
            start_x = max(10.0, (rect.width() - total_w) * 0.5)

            painter.setFont(ui_font)
            painter.setPen(fg)
            painter.drawText(
                QRectF(start_x, 0.0, txt_w + 2, rect.height()),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                self._label_text,
            )

            cap_h = 20.0
            cap_rect = QRectF(start_x + txt_w + 8.0, (rect.height() - cap_h) * 0.5, cap_w, cap_h)
            cap_path = QPainterPath()
            cap_path.addRoundedRect(cap_rect, Tokens.RADIUS_KEYCAP, Tokens.RADIUS_KEYCAP)
            cap_bg = QColor("#d4d4d8" if self._variant == "primary" else Tokens.KEYCAP)
            cap_fg = QColor(Tokens.CTA_FG if self._variant == "primary" else Tokens.TEXT_SECONDARY)
            painter.fillPath(cap_path, cap_bg)
            painter.setFont(cap_font)
            painter.setPen(cap_fg)
            painter.drawText(cap_rect, Qt.AlignmentFlag.AlignCenter, self._keycap)
        else:
            painter.setFont(ui_font)
            painter.setPen(fg)
            painter.drawText(rect.adjusted(10, 0, -10, 0), Qt.AlignmentFlag.AlignCenter, self._label_text)


class QuietWindowButton(QAbstractButton):
    """Crisp 28x28 borderless geometric window control (minimize or close) with surface hover."""

    def __init__(self, kind: str = "close", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._kind = kind
        self._hovered = False
        self._pressed = False
        self.setFixedSize(28, 28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self._pressed = False
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._pressed = False
        self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect())

        if self._pressed:
            bg = QColor(Tokens.CONTROL_PRESSED)
        elif self._hovered:
            bg = QColor(Tokens.CONTROL_HOVER)
        else:
            bg = QColor(0, 0, 0, 0)

        if bg.alpha() > 0:
            path = QPainterPath()
            path.addRoundedRect(rect, Tokens.RADIUS_CONTROL, Tokens.RADIUS_CONTROL)
            painter.fillPath(path, bg)

        stroke = QColor(Tokens.TEXT_PRIMARY if self._hovered else Tokens.TEXT_SECONDARY)
        pen = QPen(stroke, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)

        cx, cy = rect.center().x(), rect.center().y()
        if self._kind == "close":
            painter.drawLine(QPointF(cx - 4.0, cy - 4.0), QPointF(cx + 4.0, cy + 4.0))
            painter.drawLine(QPointF(cx + 4.0, cy - 4.0), QPointF(cx - 4.0, cy + 4.0))
        else:
            painter.drawLine(QPointF(cx - 4.5, cy + 1.0), QPointF(cx + 4.5, cy + 1.0))


class QuietToggleSwitch(QAbstractButton):
    """
    Signature 42x22px borderless toggle switch:
    - OFF: #101012 track with top+left inner shadow + #8e8e96 thumb
    - ON:  #5ca8e6 track + #0f1115 thumb
    """

    def __init__(self, checked: bool = False, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setFixedSize(42, 22)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._thumb_pos = 1.0 if checked else 0.0
        self._anim = QPropertyAnimation(self, b"thumbPos", self)
        self._anim.setDuration(140)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.toggled.connect(self._animate_to)

    def get_thumb_pos(self) -> float:
        return self._thumb_pos

    def set_thumb_pos(self, val: float) -> None:
        self._thumb_pos = float(val)
        self.update()

    thumbPos = Property(float, get_thumb_pos, set_thumb_pos)

    def _animate_to(self, checked: bool) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._thumb_pos)
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()

    def setChecked(self, checked: bool) -> None:
        super().setChecked(checked)
        self._thumb_pos = 1.0 if checked else 0.0
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.0, 0.0, 42.0, 22.0)
        radius = 11.0

        track_path = QPainterPath()
        track_path.addRoundedRect(rect, radius, radius)

        if self.isChecked():
            track_color = QColor(Tokens.ACCENT_INFO)
            painter.fillPath(track_path, track_color)
        else:
            painter.fillPath(track_path, QColor(Tokens.WELL))
            paint_inner_shadow(painter, rect, radius)

        # Interpolate thumb travel and color cleanly
        t = self._thumb_pos
        thumb_d = 16.0
        x = 3.0 + t * (42.0 - thumb_d - 6.0)
        y = 3.0
        c_off = QColor(Tokens.THUMB_OFF)
        c_on = QColor(Tokens.THUMB_ON)
        thumb_color = QColor(
            int(c_off.red() + (c_on.red() - c_off.red()) * t),
            int(c_off.green() + (c_on.green() - c_off.green()) * t),
            int(c_off.blue() + (c_on.blue() - c_off.blue()) * t),
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(thumb_color)
        painter.drawEllipse(QRectF(x, y, thumb_d, thumb_d))


class QuietSegmentedRow(RecessedWell):
    """Recessed #101012 segmented tab strip with raised #252529 active tab and zero borders."""

    changed = Signal(str)

    def __init__(self, options: List[Tuple[str, str]], initial: str, parent: Optional[QWidget] = None):
        super().__init__(radius=Tokens.RADIUS_WELL, parent=parent)
        self.setFixedHeight(36)
        self._buttons: dict = {}
        self._current = initial

        lay = QHBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(4)

        for key, label in options:
            btn = QPushButton(label, self)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedHeight(30)
            btn.setFont(make_ui_font(12, 500))
            btn.clicked.connect(lambda _=False, k=key: self.set_current(k, emit=True))
            lay.addWidget(btn)
            self._buttons[key] = btn

        self._refresh_styles()

    def current(self) -> str:
        return self._current

    def set_current(self, key: str, emit: bool = False) -> None:
        if key not in self._buttons:
            return
        self._current = key
        self._refresh_styles()
        if emit:
            self.changed.emit(key)

    def _refresh_styles(self) -> None:
        for key, btn in self._buttons.items():
            active = (key == self._current)
            if active:
                btn.setStyleSheet(
                    f"""
                    QPushButton {{
                        background: {Tokens.CONTROL};
                        color: {Tokens.TEXT_PRIMARY};
                        border-radius: {Tokens.RADIUS_CONTROL}px;
                        padding: 0px 12px;
                        border: none;
                    }}
                    QPushButton:hover {{
                        background: {Tokens.CONTROL_HOVER};
                    }}
                    """
                )
            else:
                btn.setStyleSheet(
                    f"""
                    QPushButton {{
                        background: transparent;
                        color: {Tokens.TEXT_SECONDARY};
                        border-radius: {Tokens.RADIUS_CONTROL}px;
                        padding: 0px 12px;
                        border: none;
                    }}
                    QPushButton:hover {{
                        color: {Tokens.TEXT_PRIMARY};
                        background: #18181c;
                    }}
                    """
                )


class _QuietSelectPopup(QWidget):
    """Custom borderless frameless popup menu replacing OS-framed combobox popups."""

    selected = Signal(int)

    def __init__(self, items: List[str], active_idx: int, parent: Optional[QWidget] = None):
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setStyleSheet(GLOBAL_BORDERLESS_QSS)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 8, 12, 16)

        surface = QFrame(self)
        surface.setStyleSheet(
            f"""
            QFrame {{
                background: {Tokens.ACCORDION_HDR};
                border-radius: {Tokens.RADIUS_WELL}px;
                border: none;
            }}
            """
        )
        apply_airy_drop_shadow(surface)
        outer.addWidget(surface)

        col = QVBoxLayout(surface)
        col.setContentsMargins(6, 6, 6, 6)
        col.setSpacing(2)

        for idx, text in enumerate(items):
            btn = QPushButton(text, surface)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedHeight(30)
            btn.setFont(make_ui_font(12, 500 if idx == active_idx else 400))
            bg = Tokens.CONTROL if idx == active_idx else "transparent"
            fg = Tokens.ACCENT_INFO if idx == active_idx else Tokens.TEXT_PRIMARY
            btn.setStyleSheet(
                f"""
                QPushButton {{
                    text-align: left;
                    background: {bg};
                    color: {fg};
                    border-radius: {Tokens.RADIUS_CONTROL}px;
                    padding: 0px 10px;
                    border: none;
                }}
                QPushButton:hover {{
                    background: {Tokens.ACCORDION_HDR_HOVER};
                    color: {Tokens.TEXT_PRIMARY};
                }}
                """
            )
            btn.clicked.connect(lambda _=False, i=idx: self._pick(i))
            col.addWidget(btn)

    def _pick(self, idx: int) -> None:
        self.selected.emit(idx)
        self.close()


class QuietSelect(QPushButton):
    """Borderless raised selector opening a custom frameless Graphite popup menu."""

    indexChanged = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._items: List[str] = []
        self._current_idx: int = -1
        self._hovered: bool = False
        self._popup: Optional[_QuietSelectPopup] = None

        self.setFixedHeight(Tokens.BTN_HEIGHT)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFont(make_ui_font(12, 400))
        self.clicked.connect(self._open_popup)

    def set_items(self, items: List[str], index: int = 0) -> None:
        self._items = list(items)
        self._current_idx = index if 0 <= index < len(items) else (0 if items else -1)
        self.update()

    def current_index(self) -> int:
        return self._current_idx

    def set_current_index(self, index: int, emit: bool = False) -> None:
        if 0 <= index < len(self._items):
            self._current_idx = index
            self.update()
            if emit:
                self.indexChanged.emit(index)

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()

    def _open_popup(self) -> None:
        if not self._items:
            return
        popup = _QuietSelectPopup(self._items, self._current_idx, self)
        popup.selected.connect(lambda idx: self.set_current_index(idx, emit=True))
        popup.setMinimumWidth(self.width() + 24)
        global_pt = self.mapToGlobal(QPoint(-12, self.height() - 2))
        popup.move(global_pt)
        popup.show()
        self._popup = popup

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect())
        bg = QColor(
            Tokens.CONTROL_HOVER if (self._hovered or self.hasFocus()) else Tokens.CONTROL
        )
        path = QPainterPath()
        path.addRoundedRect(rect, Tokens.RADIUS_CONTROL, Tokens.RADIUS_CONTROL)
        painter.fillPath(path, bg)

        label = self._items[self._current_idx] if 0 <= self._current_idx < len(self._items) else "Tidak ada pilihan"
        painter.setFont(self.font())
        painter.setPen(QColor(Tokens.TEXT_PRIMARY if self._items else Tokens.TEXT_MUTED))
        text_rect = rect.adjusted(12, 0, -28, 0)
        elided = painter.fontMetrics().elidedText(label, Qt.TextElideMode.ElideRight, int(text_rect.width()))
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)

        # Crisp 1.6px geometric down chevron on the right
        pen = QPen(QColor(Tokens.TEXT_SECONDARY), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        cx = rect.right() - 15.0
        cy = rect.center().y() + 1.0
        painter.drawLine(QPointF(cx - 3.5, cy - 2.0), QPointF(cx, cy + 2.0))
        painter.drawLine(QPointF(cx, cy + 2.0), QPointF(cx + 3.5, cy - 2.0))


class _AccordionHeaderButton(QAbstractButton):
    """40px #202025 header with 1.6px geometric chevron, left title, muted right status."""

    def __init__(self, title: str, status_text: str = "", expanded: bool = False, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._title = title
        self._status_text = status_text
        self._expanded = expanded
        self._hovered = False
        self.setFixedHeight(Tokens.ACCORDION_HEIGHT)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = expanded
        self.update()

    def set_status_text(self, text: str) -> None:
        self._status_text = text
        self.update()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect())
        bg = QColor(Tokens.ACCORDION_HDR_HOVER if (self._hovered or self.hasFocus()) else Tokens.ACCORDION_HDR)
        path = QPainterPath()
        path.addRoundedRect(rect, Tokens.RADIUS_WELL, Tokens.RADIUS_WELL)
        painter.fillPath(path, bg)

        # Crisp 1.6px geometric chevron (v expanded, > collapsed)
        pen = QPen(QColor(Tokens.TEXT_SECONDARY), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        cx = 16.0
        cy = rect.center().y()
        if self._expanded:
            painter.drawLine(QPointF(cx - 3.5, cy - 2.0), QPointF(cx, cy + 2.0))
            painter.drawLine(QPointF(cx, cy + 2.0), QPointF(cx + 3.5, cy - 2.0))
        else:
            painter.drawLine(QPointF(cx - 2.0, cy - 3.5), QPointF(cx + 2.0, cy))
            painter.drawLine(QPointF(cx + 2.0, cy), QPointF(cx - 2.0, cy + 3.5))

        # Left Title (weight 500)
        painter.setFont(make_ui_font(12, 500))
        painter.setPen(QColor(Tokens.TEXT_PRIMARY))
        status_reserve = 115 if self._status_text else 12
        painter.drawText(
            rect.adjusted(28, 0, -status_reserve, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self._title,
        )

        # Muted real-time status text on right
        if self._status_text:
            painter.setFont(make_ui_font(11, 400))
            painter.setPen(QColor(Tokens.TEXT_MUTED))
            painter.drawText(
                rect.adjusted(120, 0, -14, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                self._status_text,
            )


class QuietAccordion(QWidget):
    """Borderless collapsible accordion collapsed by default."""

    toggled = Signal(bool)

    def __init__(self, title: str, status_text: str = "", expanded: bool = False, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._expanded = expanded

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        self.header = _AccordionHeaderButton(title, status_text, expanded=expanded, parent=self)
        self.header.clicked.connect(self.toggle)
        root.addWidget(self.header)

        self.body = QFrame(self)
        self.body.setStyleSheet(
            f"""
            QFrame {{
                background: {Tokens.ACCORDION_HDR};
                border-radius: {Tokens.RADIUS_WELL}px;
                border: none;
            }}
            """
        )
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(14, 12, 14, 12)
        self.body_layout.setSpacing(Tokens.ROW_GAP)
        self.body.setVisible(expanded)
        root.addWidget(self.body)

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded)
        self.header.set_expanded(self._expanded)
        self.body.setVisible(self._expanded)
        self.toggled.emit(self._expanded)
        # Adjust parent floating window height cleanly when toggled
        win = self.window()
        if win is not None:
            win.adjustSize()

    def set_status_text(self, text: str) -> None:
        self.header.set_status_text(text)


class QuietInlineAlert(QFrame):
    """Calm inline feedback banner using surface step + 8px semantic dot (zero borders)."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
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
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(8)

        self.dot = CalmStatusDot(Tokens.ACCENT_ERROR, self)
        self.label = QLabel("", self)
        self.label.setFont(make_ui_font(12, 400))
        self.label.setStyleSheet(f"color: {Tokens.TEXT_SECONDARY}; background: transparent; border: none;")
        self.label.setWordWrap(True)

        lay.addWidget(self.dot)
        lay.addWidget(self.label, 1)
        self.setVisible(False)

    def show_message(self, text: str, tone: str = "error") -> None:
        color = {
            "error": Tokens.ACCENT_ERROR,
            "warning": Tokens.ACCENT_WARNING,
            "info": Tokens.ACCENT_INFO,
            "positive": Tokens.ACCENT_POSITIVE,
        }.get(tone, Tokens.TEXT_MUTED)
        self.dot.set_color(color)
        self.label.setText(text)
        self.setVisible(True)

    def clear_message(self) -> None:
        self.label.setText("")
        self.setVisible(False)
