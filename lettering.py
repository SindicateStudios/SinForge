"""Draws titles on images: outline, glow and any font, with the spelling exactly as typed."""
import os
import re
import shutil
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OWN_FONTS = Path(__file__).resolve().parent / "fonts"
KINDS = (".ttf", ".otf", ".ttc")
FAVOURITES = ("Impact", "Arial Black", "Bahnschrift", "Segoe UI Black", "Segoe UI Bold", "Arial Bold", "DejaVu Sans Bold")
PLACES = ["Top left", "Top", "Top right", "Left", "Middle", "Right", "Bottom left", "Bottom", "Bottom right"]


def fonts() -> dict[str, str]:
    """Font name -> file: the person's own fonts first, then the ones installed on this computer."""
    own = {path.stem: str(path) for path in sorted(OWN_FONTS.glob("*")) if path.suffix.lower() in KINDS}
    installed = _windows_fonts() if os.name == "nt" else {
        path.stem: str(path) for path in Path("/usr/share/fonts").rglob("*") if path.suffix.lower() in KINDS}
    return {**own, **{name: file for name, file in sorted(installed.items()) if name not in own}}


def _windows_fonts() -> dict[str, str]:
    import winreg

    folder = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    found = {}
    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            key = winreg.OpenKey(root, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts")
        except OSError:
            continue
        with key:
            for index in range(winreg.QueryInfoKey(key)[1]):
                name, file, _ = winreg.EnumValue(key, index)
                path = folder / str(file)  # an absolute path replaces the folder by itself
                if path.suffix.lower() in KINDS and path.is_file():
                    found[re.sub(r"\s*\((TrueType|OpenType)\)$", "", name)] = str(path)
    return found


def favourite(available) -> str | None:
    return next((name for name in FAVOURITES if name in available), next(iter(available), None))


def add_font(source: str) -> str:
    path = Path(source)
    try:
        ImageFont.truetype(str(path), 20)
    except OSError:
        raise ValueError("That isn't a font file this app can use. Try a .ttf or .otf file.") from None
    OWN_FONTS.mkdir(exist_ok=True)
    shutil.copyfile(path, OWN_FONTS / path.name)
    return path.stem


@lru_cache(maxsize=64)
def _font(file: str, size: int):
    return ImageFont.truetype(file, size)


def colour(text: str) -> tuple[int, int, int]:
    """The colour picker gives "#f43f5e" or "rgba(244.2, 63, 94, 1)"."""
    text = str(text or "").strip()
    if re.fullmatch(r"#[0-9a-fA-F]{6}", text):
        return tuple(int(text[i:i + 2], 16) for i in (1, 3, 5))
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    if text.startswith("rgb") and len(numbers) >= 3:
        return tuple(min(255, round(float(value))) for value in numbers[:3])
    return 255, 255, 255


def draw(image: Image.Image, text: str, font_file: str, size: float, place: str, fill: str,
         outline: str, outline_width: float, glow: str, glow_size: float) -> Image.Image:
    """Sizes are percentages of the image height, so a title looks the same on any size."""
    image = image.convert("RGB")
    text = "\n".join(line.strip() for line in text.strip().splitlines())
    if not text:
        return image
    margin = round(min(image.size) * 0.04)
    align = "left" if "left" in place.lower() else "right" if "right" in place.lower() else "center"
    pen = ImageDraw.Draw(image)
    points = max(8, round(image.height * size / 100))
    while True:  # shrink until it fits inside the margins
        font = _font(font_file, points)
        stroke = round(points * outline_width / 100)
        options = dict(font=font, stroke_width=stroke, align=align, spacing=round(points * 0.12))
        left, top, right, bottom = pen.multiline_textbbox((0, 0), text, **options)
        fits = right - left <= image.width - 2 * margin and bottom - top <= image.height - 2 * margin
        if fits or points <= 8:
            break
        points = max(8, int(points * 0.95))
    x = {"left": margin, "right": image.width - margin - (right - left)}.get(align, (image.width - right + left) // 2)
    y = margin if place.startswith("Top") else image.height - margin - (bottom - top) if place.startswith("Bottom") \
        else (image.height - bottom + top) // 2
    spot = (x - left, y - top)
    if glow_size > 0:
        halo = Image.new("L", image.size, 0)
        ImageDraw.Draw(halo).multiline_text(spot, text, fill=255, stroke_fill=255, **options)
        halo = halo.filter(ImageFilter.GaussianBlur(max(1, points * glow_size / 100)))
        halo = halo.point(lambda value: min(255, round(value * 1.8)))
        image.paste(Image.new("RGB", image.size, colour(glow)), mask=halo)
    pen.multiline_text(spot, text, fill=colour(fill), stroke_fill=colour(outline), **options)
    return image
