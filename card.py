"""Looks at the graphics card and picks the models and settings that suit it. The same program runs on all of them."""
import os
from dataclasses import dataclass
from pathlib import Path

GB = 2**30
FULL = "full"  # the image models as their makers released them, not compressed


@dataclass(frozen=True)
class Level:
    name: str
    images: str  # which version of the image models: a compression level, or FULL
    video: str
    full_reader: bool  # use the description reader uncompressed
    stay: bool  # keep the image model on the card between images, instead of moving parts in and out
    largest: int  # pixels; the biggest image that can be redrawn
    refined: int  # pixels; the biggest result of Sharpen the detail
    untiled: int  # pixels; above this, the finished image is decoded in tiles
    fine_decoder: bool  # turn the result into pixels at FP32, for the smoothest gradients (twice the memory)
    download_gb: int


SMALL = Level("8 GB models", "Q5_K_M", "Q5_K_M", False, False, 1536**2, 1344**2, 1_400_000, False, 40)
MEDIUM = Level("near full-quality models", "Q8_0", "Q8_0", False, False, 1792**2, 1536**2, 1_400_000, False, 45)
MEDIUM_PLUS = Level(MEDIUM.name, "Q8_0", "Q8_0", False, True, 1920**2, 1792**2, 1_700_000, False, 45)
LARGE = Level("full-size models", FULL, "Q8_0", True, True, 2048**2, 2048**2, 1_400_000, True, 55)

SIZES = {  # added to the usual ones when the card has room
    "Large square 1536 × 1536": (1536, 1536),
    "Full HD 1920 × 1088": (1920, 1088),
    "Tall full HD 1088 × 1920": (1088, 1920),
}
LARGEST_SIZES = {"Extra large square 2048 × 2048": (2048, 2048)}


def memory_gb() -> float:
    """The card's own memory. 0 without an NVIDIA card. SINFORGE_CARD_GB pretends, for testing."""
    pretend = os.environ.get("SINFORGE_CARD_GB")
    if pretend:
        return float(pretend)
    import torch

    return torch.cuda.get_device_properties(0).total_memory / GB if torch.cuda.is_available() else 0.0


def ram_gb() -> float:
    try:
        import psutil

        return psutil.virtual_memory().total / GB
    except Exception:
        return 32.0


def name() -> str:
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No NVIDIA card"


def level(card: float | None = None, ram: float | None = None) -> Level:
    card = memory_gb() if card is None else card
    ram = ram_gb() if ram is None else ram
    if card >= 19.5 and ram >= 23:  # the full-size parts pass through normal memory on their way to the card
        return LARGE
    if card >= 14.5:
        return MEDIUM_PLUS
    if card >= 10.5:
        return MEDIUM
    return SMALL


def sizes(chosen: Level) -> dict:
    extra = {}
    if chosen.stay:
        extra.update(SIZES)
    if chosen.largest >= 2048**2:
        extra.update(LARGEST_SIZES)
    return extra


# ---------- finding what is downloaded ----------
def full_folder(folder: Path) -> Path | None:
    """The uncompressed model in Hugging Face's layout, if every piece of it is there."""
    import json

    index = folder / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
    try:
        pieces = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    except (OSError, ValueError, KeyError):
        return None
    return folder / "transformer" if all((index.parent / piece).is_file() for piece in pieces) else None


def weights(folder: Path, wanted: str) -> Path | None:
    """The best downloaded version of an image model that isn't heavier than `wanted`, or else the lightest."""
    if wanted == FULL:
        whole = full_folder(folder) or next(folder.rglob("*bf16.safetensors"), None)
        if whole:
            return whole
    packed = sorted(folder.glob("*.gguf"), key=lambda path: path.stat().st_size)
    if not packed:
        return None
    exact = [path for path in packed if wanted in path.name]
    if exact:
        return exact[0]
    return packed[-1] if wanted in (FULL, "Q8_0") else packed[0]


def has_best(models: Path, chosen: Level) -> bool:
    """Whether the versions this card can use are the ones that are downloaded."""
    for folder in ("accurate", "fast"):
        found = weights(models / folder, chosen.images)
        if not found or (".gguf" in found.name and chosen.images not in found.name):
            return False
    film = weights(models / "video", chosen.video)
    return film is None or chosen.video in film.name


def describe(models: Path, chosen: Level) -> str:
    size = memory_gb()
    line = f"**Graphics card:** {name()}, {size:.0f} GB. "
    if has_best(models, chosen):
        return line + f"SinForge is using the {chosen.name}, the best for this card."
    return line + f"It can run the {chosen.name}, but smaller ones are installed. Get them with the button below."
