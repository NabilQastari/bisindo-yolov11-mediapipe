"""
graphite_theme.py: Design tokens, typography helpers, and borderless QSS
for the "Quiet Graphite Instrument" desktop interface.

Strict rules:
- Zero borders or outlines anywhere (no solid border strokes, no focus rings, no OS frames)
- Depth exclusively via neutral surface steps and subtle painted shadows
- Typography: Segoe UI Variable Text / Segoe UI (weights 400, 500, 600 max)
- Mono: Cascadia Mono / Consolas
"""

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QLinearGradient
from PySide6.QtWidgets import QGraphicsDropShadowEffect, QWidget


class Tokens:
    # Surface Steps (Graphite Neutral Ramp)
    CARD_TOP = "#1c1c20"
    CARD_BOTTOM = "#18181b"
    WELL = "#101012"
    ACCORDION_HDR = "#202025"
    ACCORDION_HDR_HOVER = "#27272d"
    CONTROL = "#252529"
    CONTROL_HOVER = "#2e2e34"
    CONTROL_PRESSED = "#1f1f23"
    KEYCAP = "#222226"

    # Primary CTA
    CTA_BG = "#ededed"
    CTA_HOVER = "#ffffff"
    CTA_PRESSED = "#d4d4d8"
    CTA_FG = "#141415"

    # Text Roles
    TEXT_PRIMARY = "#ededed"
    TEXT_SECONDARY = "#a1a1a6"
    TEXT_MUTED = "#85858b"

    # Semantic Accents (real state only)
    ACCENT_INFO = "#5ca8e6"
    ACCENT_POSITIVE = "#4cc38a"
    ACCENT_WARNING = "#e6a23c"
    ACCENT_ERROR = "#e5484d"

    # Toggle Thumb
    THUMB_OFF = "#8e8e96"
    THUMB_ON = "#0f1115"

    # Scrollbar Handle
    SCROLL_HANDLE = "#2e2e34"
    SCROLL_HANDLE_HOVER = "#3a3a42"

    # Radii (Nested Hierarchy)
    RADIUS_CARD = 16
    RADIUS_WELL = 10
    RADIUS_CONTROL = 8
    RADIUS_KEYCAP = 5

    # Spacing & Sizing (4px scale)
    OUTER_SHADOW_MARGIN = 26
    CARD_PAD_V = 16
    CARD_PAD_H = 20
    GROUP_GAP = 14
    ROW_GAP = 10
    BTN_HEIGHT = 32
    ACCORDION_HEIGHT = 40

    # Fonts
    UI_FONT_FAMILIES = ("Segoe UI Variable Text", "Segoe UI", "Inter", "sans-serif")
    MONO_FONT_FAMILIES = ("Cascadia Mono", "Consolas", "monospace")


def make_ui_font(px: int = 13, weight: int = 400) -> QFont:
    """Builds the primary UI font clamped to weights 400/500/600."""
    clamped = min(600, max(400, weight))
    qt_weight = (
        QFont.Weight.DemiBold if clamped >= 575
        else (QFont.Weight.Medium if clamped >= 475 else QFont.Weight.Normal)
    )
    font = QFont()
    font.setFamilies(list(Tokens.UI_FONT_FAMILIES))
    font.setPixelSize(px)
    font.setWeight(qt_weight)
    return font


def make_mono_font(px: int = 11, weight: int = 400) -> QFont:
    """Builds the monospace font for numbers, codes, and keycaps."""
    clamped = min(600, max(400, weight))
    qt_weight = (
        QFont.Weight.DemiBold if clamped >= 575
        else (QFont.Weight.Medium if clamped >= 475 else QFont.Weight.Normal)
    )
    font = QFont()
    font.setFamilies(list(Tokens.MONO_FONT_FAMILIES))
    font.setPixelSize(px)
    font.setWeight(qt_weight)
    return font


def apply_airy_drop_shadow(widget: QWidget) -> QGraphicsDropShadowEffect:
    """Applies outer card airy drop shadow: blur 28px, offset (0, 8px), rgba(0,0,0,0.25)."""
    effect = QGraphicsDropShadowEffect(widget)
    effect.setBlurRadius(28)
    effect.setOffset(0, 8)
    effect.setColor(QColor(0, 0, 0, 64))
    widget.setGraphicsEffect(effect)
    return effect


def paint_inner_shadow(painter: QPainter, rect, radius: float) -> None:
    """
    Paints the soft recessed inner shadow inside wells, viewports, and inactive switch tracks:
    - Top edge: rgba(0, 0, 0, 0.27) -> transparent over 8px
    - Left edge: rgba(0, 0, 0, 0.13) -> transparent over 5px
    """
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    clip_path = QPainterPath()
    clip_path.addRoundedRect(rect, radius, radius)
    painter.setClipPath(clip_path)

    # Top-down 8px inner shadow
    top_grad = QLinearGradient(rect.left(), rect.top(), rect.left(), rect.top() + 8.0)
    top_grad.setColorAt(0.0, QColor(0, 0, 0, 69))
    top_grad.setColorAt(1.0, QColor(0, 0, 0, 0))
    painter.fillRect(rect.left(), rect.top(), rect.width(), 8.5, top_grad)

    # Left-edge 5px inner shadow
    left_grad = QLinearGradient(rect.left(), rect.top(), rect.left() + 5.0, rect.top())
    left_grad.setColorAt(0.0, QColor(0, 0, 0, 33))
    left_grad.setColorAt(1.0, QColor(0, 0, 0, 0))
    painter.fillRect(rect.left(), rect.top(), 5.5, rect.height(), left_grad)

    painter.restore()


GLOBAL_BORDERLESS_QSS = f"""
* {{
    border: none;
    outline: none;
    font-family: "Segoe UI Variable Text", "Segoe UI", "Inter", sans-serif;
    color: {Tokens.TEXT_PRIMARY};
}}

QScrollArea {{
    background: transparent;
    border: none;
}}

QScrollArea > QWidget > QWidget {{
    background: transparent;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 6px;
    margin: 2px 0px 2px 0px;
    border: none;
}}

QScrollBar::handle:vertical {{
    background: {Tokens.SCROLL_HANDLE};
    min-height: 28px;
    border-radius: 3px;
    border: none;
}}

QScrollBar::handle:vertical:hover {{
    background: {Tokens.SCROLL_HANDLE_HOVER};
}}

QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical {{
    height: 0px;
    width: 0px;
    background: transparent;
    border: none;
}}

QScrollBar::add-page:vertical,
QScrollBar::sub-page:vertical {{
    background: transparent;
    border: none;
}}

QScrollBar:horizontal {{
    background: transparent;
    height: 6px;
    margin: 0px 2px 0px 2px;
    border: none;
}}

QScrollBar::handle:horizontal {{
    background: {Tokens.SCROLL_HANDLE};
    min-width: 28px;
    border-radius: 3px;
    border: none;
}}

QScrollBar::add-line:horizontal,
QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal,
QScrollBar::sub-page:horizontal {{
    height: 0px;
    width: 0px;
    background: transparent;
    border: none;
}}
"""
