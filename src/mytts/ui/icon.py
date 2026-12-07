"""The app icon, drawn in code: a blue rounded square with white sound-wave bars.

`app_icon()` is the window and taskbar icon. `write_ico()` writes the multi-size .ico file that
PyInstaller embeds in MyTTS.exe:

    python -m mytts.ui.icon packaging/output/mytts.ico

Bar positions and heights are snapped to whole pixels so the small sizes stay sharp.
"""

from __future__ import annotations

import argparse
import struct
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QImage, QLinearGradient, QPainter, QPixmap

# Sizes put into the QIcon: 16-48 px at 100-250% display scaling, plus large ones for Alt+Tab.
ICON_SIZES: tuple[int, ...] = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)
# Sizes written to the .ico file embedded in MyTTS.exe.
ICO_SIZES: tuple[int, ...] = (16, 24, 32, 48, 64, 128, 256)

_GRADIENT_TOP = QColor("#74a8ff")
_GRADIENT_BOTTOM = QColor("#2f6fe8")
_BAR_COLOR = QColor("#ffffff")
_CORNER_RADIUS = 0.22  # of the tile side
_WAVE_HEIGHT = 0.62  # tallest bar, of the tile side
# Bar heights relative to the tallest bar, left to right. Small icons get fewer, wider bars.
_WAVE = (0.42, 0.72, 1.0, 0.72, 0.42)
_WAVE_SMALL = (0.6, 1.0, 0.6)
_SMALL_TILE = 24  # tiles narrower than this use _WAVE_SMALL

# ICONDIR (reserved, type 1 = icon, image count) and ICONDIRENTRY (width, height, palette size,
# reserved, colour planes, bits per pixel, data size, data offset). 0 means 256 for width/height.
_ICONDIR = struct.Struct("<HHH")
_ICONDIRENTRY = struct.Struct("<BBBBHHII")


def _even_parity_with(value: int, reference: int) -> int:
    """`value`, or `value + 1`, so that `reference - result` is even (centres on a pixel edge)."""
    return value if (reference - value) % 2 == 0 else value + 1


def _bar_rects(size: int) -> tuple[list[QRectF], float]:
    """Pixel-aligned rectangles of the sound-wave bars and their corner radius."""
    margin = size // 32
    tile = size - 2 * margin
    wave = _WAVE_SMALL if tile < _SMALL_TILE else _WAVE
    if tile < _SMALL_TILE:
        bar_width, gap = 2, 2
    else:
        bar_width = max(2, 2 * round(tile * 0.085 / 2))
        gap = max(1, round(tile * 0.06))
    count = len(wave)
    total_width = count * bar_width + (count - 1) * gap
    if (tile - total_width) % 2:
        bar_width += 1  # an odd bar count makes this flip the parity of the total width
        total_width += count
    left = margin + (tile - total_width) // 2
    tallest = round(tile * _WAVE_HEIGHT)
    rects = []
    for index, fraction in enumerate(wave):
        height = _even_parity_with(max(bar_width, round(tallest * fraction)), tile)
        x = left + index * (bar_width + gap)
        y = margin + (tile - height) // 2
        rects.append(QRectF(x, y, bar_width, height))
    # Rounded ends look soft below 3 px, so narrow bars stay square.
    radius = bar_width / 2 if bar_width >= 3 else 0.0
    return rects, radius


def draw_icon(size: int) -> QImage:
    """Render the icon as a `size` x `size` ARGB image with a transparent background."""
    if size < 1:
        raise ValueError(f"Icon size must be positive, got {size}")
    image = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)

    margin = size // 32
    tile = size - 2 * margin
    gradient = QLinearGradient(QPointF(margin, margin), QPointF(margin + tile, margin + tile))
    gradient.setColorAt(0.0, _GRADIENT_TOP)
    gradient.setColorAt(1.0, _GRADIENT_BOTTOM)

    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(gradient)
        corner = tile * _CORNER_RADIUS
        painter.drawRoundedRect(QRectF(margin, margin, tile, tile), corner, corner)

        rects, radius = _bar_rects(size)
        painter.setBrush(_BAR_COLOR)
        for rect in rects:
            if radius > 0:
                painter.drawRoundedRect(rect, radius, radius)
            else:
                painter.drawRect(rect)
    finally:
        painter.end()
    return image


def app_icon() -> QIcon:
    """The application icon in all sizes from 16 to 256 px. Needs a QGuiApplication."""
    icon = QIcon()
    for size in ICON_SIZES:
        icon.addPixmap(QPixmap.fromImage(draw_icon(size)))
    return icon


def _png_bytes(image: QImage) -> bytes:
    buffer = QBuffer()
    if not buffer.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError("Could not open an in-memory buffer for the icon")
    try:
        if not image.save(buffer, "PNG"):
            raise OSError("Could not encode the icon as PNG")
        return bytes(buffer.data().data())
    finally:
        buffer.close()


def write_ico(path: str | Path, sizes: Iterable[int] = ICO_SIZES) -> Path:
    """Write a multi-size .ico file with PNG-compressed images (Windows Vista and later)."""
    unique_sizes = sorted({int(size) for size in sizes})
    if not unique_sizes:
        raise ValueError("At least one icon size is required")
    for size in unique_sizes:
        if not 1 <= size <= 256:
            raise ValueError(f"Icon sizes must be between 1 and 256 px, got {size}")

    images = [_png_bytes(draw_icon(size)) for size in unique_sizes]
    offset = _ICONDIR.size + _ICONDIRENTRY.size * len(images)
    parts = [_ICONDIR.pack(0, 1, len(images))]
    for size, data in zip(unique_sizes, images, strict=True):
        dimension = 0 if size == 256 else size
        parts.append(_ICONDIRENTRY.pack(dimension, dimension, 0, 0, 1, 32, len(data), offset))
        offset += len(data)
    parts.extend(images)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"".join(parts))
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mytts.ui.icon",
        description="Write the MyTTS icon as a multi-size .ico file.",
    )
    parser.add_argument("output", type=Path, help="path of the .ico file to write")
    args = parser.parse_args(argv)

    # QPainter wants a GUI application object. Off-screen, so no window system is needed.
    _app = QGuiApplication.instance() or QGuiApplication([sys.argv[0], "-platform", "offscreen"])
    target = write_ico(args.output)
    print(f"Wrote {target} ({', '.join(str(size) for size in ICO_SIZES)} px)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
