"""Cuts a person or object out of its background. Runs on the processor, so it never fights over graphics memory."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

SIDE = 1024


@lru_cache(maxsize=1)
def _model(path: str):
    if not Path(path).is_file():
        raise FileNotFoundError("The cut-out model isn't downloaded yet. Close this, run setup.bat and try again.")
    import onnxruntime

    return onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])


def cut_out(image: Image.Image, model: Path) -> Image.Image:
    session = _model(str(model))
    image = image.convert("RGB")
    small = np.asarray(image.resize((SIDE, SIDE), Image.LANCZOS), dtype=np.float32)
    small = small / max(small.max(), 1.0) - 0.5
    found = session.run(None, {session.get_inputs()[0].name: small.transpose(2, 0, 1)[None]})[0][0, 0]
    found = (found - found.min()) / max(found.max() - found.min(), 1e-6)
    # Drop the faint haze it leaves in the background, and fill the last percent of the subject.
    found = np.clip((found - 0.04) / 0.92, 0, 1)
    if found.mean() < 0.002:
        raise ValueError("No clear person or object was found in this image.")
    shape = Image.fromarray((found * 255).astype(np.uint8)).resize(image.size, Image.LANCZOS)
    return _clean_edges(image, shape)


def _fill_inside(shape: Image.Image) -> Image.Image:
    """Only edges and hair may be see-through. A half-clear patch inside dark clothing is a mistake."""
    reach = max(9, round(min(shape.size) / 90)) // 2 * 2 + 1
    thickest = shape.filter(ImageFilter.MinFilter(reach))  # the lowest value nearby
    alpha, low = np.asarray(shape, dtype=np.float32), np.asarray(thickest, dtype=np.float32)
    return Image.fromarray(np.where(low > 70, np.maximum(alpha, 255 * np.clip((low - 70) / 25, 0, 1)), alpha).astype(np.uint8))


def _clean_edges(image: Image.Image, shape: Image.Image) -> Image.Image:
    """Soft edges and hair still hold background colour. Swap it for the nearest colour of the subject."""
    pixels = np.asarray(image, dtype=np.float32)
    alpha = np.asarray(_fill_inside(shape), dtype=np.float32) / 255
    solid = (alpha > 0.95).astype(np.float32)
    reach = max(2, round(min(image.size) / 170))

    def spread(layer):
        """The average over a small square around each pixel."""
        side = 2 * reach + 1
        padded = np.pad(layer, ((reach + 1, reach), (reach + 1, reach)), mode="edge")
        total = padded.cumsum(0, dtype=np.float64).cumsum(1)
        return ((total[side:, side:] - total[:-side, side:] - total[side:, :-side] + total[:-side, :-side])
                / side**2).astype(np.float32)

    weight = spread(solid)
    near = np.stack([spread(pixels[..., c] * solid) for c in range(3)], -1) / np.maximum(weight, 1e-3)[..., None]
    mix = ((1 - alpha) * (weight > 0.02))[..., None]
    result = pixels * (1 - mix) + near * mix
    result[alpha < 0.004] = 0  # nothing of the old background stays hidden in the file
    return Image.fromarray(np.dstack([result.clip(0, 255), alpha * 255]).round().astype(np.uint8), "RGBA")
