"""Dark theme: Fusion style, a full dark palette, the application font and the shared style sheet.

Widgets opt into looks through object names (QFrame#Card, QPushButton#Primary, ...) and dynamic
properties (QPushButton#Chip[ready], QLabel#StateDot[state]). Qt does not re-evaluate property
selectors by itself, so call `repolish(widget)` after changing such a property.
"""

from __future__ import annotations

from string import Template

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication, QWidget

FONT_FAMILY = "Malgun Gothic"
FONT_POINT_SIZE = 10

COLORS: dict[str, str] = {
    "bg": "#15171c",
    "surface": "#1d2027",
    "raised": "#272b34",
    "border": "#353b47",
    "text": "#e8ebf0",
    "muted": "#98a1b2",
    "accent": "#4c8dff",
    "accent_hover": "#6ba0ff",
    "danger": "#f0616d",
    "ok": "#3fcf8e",
    "warn": "#f2b84b",
    "input_bg": "#111318",
}

# Shades derived from COLORS that only the palette and the style sheet need.
_SHADES: dict[str, str] = {
    "hover": "#30353f",
    "pressed": "#20242b",
    "border_strong": "#4a5161",
    "disabled_text": "#5e6676",
    "placeholder": "#737c8d",
    "idle": "#6b7280",
    "accent_pressed": "#3b78e6",
    "accent_disabled": "#283550",
    "accent_disabled_text": "#7d8aa3",
    "danger_border": "#5c2c34",
    "danger_hover": "#3a1f25",
    "danger_pressed": "#2c181c",
    "scroll_handle": "#3a404c",
    "scroll_handle_hover": "#4b5261",
    "minibar_bg": "rgba(21, 23, 28, 245)",
}

_STYLE_SHEET = Template("""
QToolTip {
    color: $text;
    background-color: $raised;
    border: 1px solid $border;
    padding: 4px 6px;
}

QFrame#Card {
    background-color: $surface;
    border: 1px solid $border;
    border-radius: 10px;
}
QLabel#SectionTitle {
    color: $muted;
    font-size: 9pt;
    font-weight: bold;
}
QLabel#Muted {
    color: $muted;
}
QLabel#ErrorText {
    color: $danger;
}
QLabel#EmptyTitle {
    color: $text;
    font-size: 15pt;
    font-weight: bold;
}

QPushButton {
    color: $text;
    background-color: $raised;
    border: 1px solid $border;
    border-radius: 6px;
    padding: 5px 14px;
    min-height: 20px;
}
QPushButton:hover {
    background-color: $hover;
    border-color: $border_strong;
}
QPushButton:pressed {
    background-color: $pressed;
}
QPushButton:default {
    border-color: $accent;
}
QPushButton:disabled {
    color: $disabled_text;
    background-color: $surface;
    border-color: $raised;
}
QPushButton#Primary {
    color: #ffffff;
    background-color: $accent;
    border-color: $accent;
    font-weight: bold;
}
QPushButton#Primary:hover {
    background-color: $accent_hover;
    border-color: $accent_hover;
}
QPushButton#Primary:pressed {
    background-color: $accent_pressed;
    border-color: $accent_pressed;
}
QPushButton#Primary:disabled {
    color: $accent_disabled_text;
    background-color: $accent_disabled;
    border-color: $accent_disabled;
}
QPushButton#Danger {
    color: $danger;
    background-color: transparent;
    border-color: $danger_border;
}
QPushButton#Danger:hover {
    background-color: $danger_hover;
    border-color: $danger;
}
QPushButton#Danger:pressed {
    background-color: $danger_pressed;
}
QPushButton#Danger:disabled {
    color: $disabled_text;
    background-color: transparent;
    border-color: $raised;
}

QPushButton#Chip {
    color: $text;
    background-color: $raised;
    border: 1px solid $border;
    border-radius: 14px;
    padding: 4px 12px;
    min-height: 18px;
}
QPushButton#Chip:hover {
    background-color: $hover;
    border-color: $accent;
}
QPushButton#Chip:pressed {
    background-color: $pressed;
}
QPushButton#Chip[ready="false"] {
    color: $muted;
    background-color: $surface;
    border: 1px dashed $border_strong;
}
QPushButton#Chip[ready="false"]:hover {
    color: $text;
    border-color: $accent;
}
QPushButton#Chip:disabled {
    color: $disabled_text;
    background-color: $surface;
    border-color: $raised;
}

QToolButton#IconButton {
    color: $muted;
    background-color: transparent;
    border: none;
    border-radius: 6px;
    padding: 4px;
}
QToolButton#IconButton:hover {
    color: $text;
    background-color: $raised;
}
QToolButton#IconButton:pressed {
    background-color: $hover;
}
QToolButton#IconButton:disabled {
    color: $disabled_text;
    background-color: transparent;
}

QLabel#StateDot {
    min-width: 10px;
    max-width: 10px;
    min-height: 10px;
    max-height: 10px;
    border-radius: 5px;
    background-color: $idle;
}
QLabel#StateDot[state="ready"] {
    background-color: $ok;
}
QLabel#StateDot[state="loading"] {
    background-color: $warn;
}
QLabel#StateDot[state="error"] {
    background-color: $danger;
}
QLabel#StateDot[state="no_voice"] {
    background-color: $idle;
}
QLabel#StateDot[state="speaking"] {
    background-color: $accent;
}

QLineEdit, QPlainTextEdit, QTextEdit {
    color: $text;
    background-color: $input_bg;
    border: 1px solid $border;
    border-radius: 6px;
    padding: 5px 8px;
    selection-background-color: $accent;
    selection-color: #ffffff;
}
QPlainTextEdit, QTextEdit {
    padding: 3px 4px;
}
QLineEdit:hover, QPlainTextEdit:hover, QTextEdit:hover {
    border-color: $border_strong;
}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus {
    border-color: $accent;
}
QLineEdit:disabled, QPlainTextEdit:disabled, QTextEdit:disabled {
    color: $disabled_text;
    background-color: $surface;
    border-color: $raised;
}
QAbstractSpinBox QLineEdit, QComboBox QLineEdit {
    background-color: transparent;
    border: none;
    border-radius: 0px;
    padding: 0px;
}
QTextBrowser {
    background-color: $surface;
    border: none;
    padding: 0px;
}

QFrame#MiniBarFrame {
    background-color: $minibar_bg;
    border: 1px solid $border;
    border-radius: 12px;
}
QLineEdit#MiniBarEdit {
    font-size: 12pt;
    padding: 7px 10px;
    border-radius: 8px;
}

QComboBox {
    color: $text;
    background-color: $raised;
    border: 1px solid $border;
    border-radius: 6px;
    padding: 4px 10px;
    min-height: 20px;
}
QComboBox:hover {
    border-color: $border_strong;
}
QComboBox:focus, QComboBox:on {
    border-color: $accent;
}
QComboBox:disabled {
    color: $disabled_text;
    background-color: $surface;
    border-color: $raised;
}
QComboBox QAbstractItemView {
    color: $text;
    background-color: $raised;
    border: 1px solid $border;
    outline: none;
    padding: 4px;
    selection-background-color: $accent;
    selection-color: #ffffff;
}

QCheckBox, QRadioButton {
    spacing: 8px;
}

QSlider::groove:horizontal {
    height: 4px;
    background: $border;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: $accent;
    border-radius: 2px;
}
QSlider::add-page:horizontal {
    background: $border;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: $text;
    border: none;
    width: 14px;
    height: 14px;
    margin: -5px 0px;
    border-radius: 7px;
}
QSlider::handle:horizontal:hover {
    background: #ffffff;
}
QSlider::sub-page:horizontal:disabled {
    background: $disabled_text;
}
QSlider::handle:horizontal:disabled {
    background: $disabled_text;
}

QProgressBar {
    color: $text;
    background-color: $input_bg;
    border: 1px solid $border;
    border-radius: 5px;
    text-align: center;
    min-height: 16px;
}
QProgressBar::chunk {
    background-color: $accent;
    border-radius: 4px;
}

QStatusBar {
    color: $muted;
    background-color: $surface;
    border-top: 1px solid $border;
}
QStatusBar::item {
    border: none;
}
QStatusBar QLabel {
    color: $muted;
}

QMenu {
    color: $text;
    background-color: $raised;
    border: 1px solid $border;
    padding: 4px;
}
QMenu::item {
    padding: 6px 28px 6px 12px;
    border-radius: 4px;
    background-color: transparent;
}
QMenu::item:selected {
    color: #ffffff;
    background-color: $accent;
}
QMenu::item:disabled {
    color: $disabled_text;
    background-color: transparent;
}
QMenu::separator {
    height: 1px;
    background: $border;
    margin: 4px 6px;
}

QScrollBar:vertical {
    background: transparent;
    width: 10px;
    margin: 0px;
}
QScrollBar::handle:vertical {
    background: $scroll_handle;
    min-height: 28px;
    border-radius: 3px;
    margin: 2px;
}
QScrollBar:horizontal {
    background: transparent;
    height: 10px;
    margin: 0px;
}
QScrollBar::handle:horizontal {
    background: $scroll_handle;
    min-width: 28px;
    border-radius: 3px;
    margin: 2px;
}
QScrollBar::handle:hover {
    background: $scroll_handle_hover;
}
QScrollBar::add-line, QScrollBar::sub-line {
    width: 0px;
    height: 0px;
    border: none;
    background: none;
}
QScrollBar::add-page, QScrollBar::sub-page {
    background: none;
}
""")


def style_sheet() -> str:
    """The application style sheet with the theme colors filled in."""
    return _STYLE_SHEET.substitute(COLORS, **_SHADES)


def build_palette() -> QPalette:
    """A dark palette for every color role, with dimmer colors in the disabled group."""
    roles = QPalette.ColorRole
    palette = QPalette()
    colors = {
        roles.Window: COLORS["bg"],
        roles.WindowText: COLORS["text"],
        roles.Base: COLORS["input_bg"],
        roles.AlternateBase: COLORS["surface"],
        roles.ToolTipBase: COLORS["raised"],
        roles.ToolTipText: COLORS["text"],
        roles.PlaceholderText: _SHADES["placeholder"],
        roles.Text: COLORS["text"],
        roles.Button: COLORS["raised"],
        roles.ButtonText: COLORS["text"],
        roles.BrightText: "#ffffff",
        roles.Light: "#3b4150",
        roles.Midlight: "#2f343e",
        roles.Mid: "#23272f",
        roles.Dark: "#0e1014",
        roles.Shadow: "#000000",
        roles.Highlight: COLORS["accent"],
        roles.HighlightedText: "#ffffff",
        roles.Link: COLORS["accent"],
        roles.LinkVisited: "#a48bff",
        roles.Accent: COLORS["accent"],
    }
    for role, color in colors.items():
        palette.setColor(role, QColor(color))  # all color groups

    disabled = {
        roles.WindowText: _SHADES["disabled_text"],
        roles.Text: _SHADES["disabled_text"],
        roles.ButtonText: _SHADES["disabled_text"],
        roles.PlaceholderText: "#4a5160",
        roles.Base: COLORS["surface"],
        roles.Button: COLORS["surface"],
        roles.Highlight: "#3a4252",
        roles.HighlightedText: COLORS["muted"],
        roles.Link: _SHADES["disabled_text"],
        roles.LinkVisited: _SHADES["disabled_text"],
        roles.Accent: "#3a4252",
        roles.BrightText: COLORS["muted"],
    }
    for role, color in disabled.items():
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(color))
    return palette


def build_indicator_palette() -> QPalette:
    """Palette for check boxes and radio buttons, whose indicators Fusion draws itself.

    Fusion outlines the indicator with Window.darker(140), which vanishes on a dark window color.
    These widgets never paint Window as a background, so a lighter Window here only brightens
    the outline; Base fills the box.
    """
    roles = QPalette.ColorRole
    palette = build_palette()
    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        palette.setColor(group, roles.Window, QColor("#8a93a3"))
        palette.setColor(group, roles.Base, QColor(COLORS["surface"]))
    palette.setColor(QPalette.ColorGroup.Disabled, roles.Window, QColor("#4f5664"))
    palette.setColor(QPalette.ColorGroup.Disabled, roles.Base, QColor(COLORS["bg"]))
    return palette


def apply(app: QApplication) -> None:
    """Install the Fusion style, the dark palette, the application font and the style sheet."""
    app.setStyle("Fusion")
    app.setPalette(build_palette())
    indicator_palette = build_indicator_palette()
    for class_name in ("QCheckBox", "QRadioButton"):
        app.setPalette(indicator_palette, class_name)
    app.setFont(QFont(FONT_FAMILY, FONT_POINT_SIZE))
    app.setStyleSheet(style_sheet())


def repolish(widget: QWidget) -> None:
    """Re-apply the style sheet to `widget` after one of its dynamic properties changed."""
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()
