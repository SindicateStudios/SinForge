"""Looks at finished images while 18+ mode is off, because a model can undress someone nobody asked it to.

Runs on the processor in a fraction of a second. Nothing leaves this computer.
The checker is NudeNet 320n (https://github.com/notAI-tech/NudeNet, AGPL-3.0; see NudeNet-LICENSE.txt).
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

MODEL = Path(__file__).resolve().parent / "covered.onnx"
SIDE = 320
# Where each kind sits in the model's output, and how sure it has to be.
# Tight beige sweaters reach 0.58 on the first one, real nudity starts around 0.83.
SHOWN = {3: 0.7, 4: 0.5, 14: 0.5, 6: 0.5, 2: 0.7}  # breasts, vulva, penis, anus, buttocks


class Uncovered(ValueError):
    """Nudity in an image made with 18+ mode off. It isn't kept."""


@lru_cache(maxsize=1)
def _model():
    import onnxruntime

    return onnxruntime.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])


def scores(image: Image.Image) -> dict[int, float]:
    image = image.convert("RGB")
    side = max(image.size)
    square = Image.new("RGB", (side, side))
    square.paste(image)
    pixels = np.asarray(square.resize((SIDE, SIDE), Image.BILINEAR), dtype=np.float32) / 255
    session = _model()
    found = session.run(None, {session.get_inputs()[0].name: pixels.transpose(2, 0, 1)[None]})[0][0]
    return {kind: float(found[4 + kind].max()) for kind in SHOWN}


def shows_nudity(image: Image.Image) -> bool:
    return any(score >= SHOWN[kind] for kind, score in scores(image).items())


def check(image: Image.Image):
    if shows_nudity(image):
        raise Uncovered("It came out with nudity while 18+ mode is off, so it wasn't kept. "
                        "Try again, describe more clothing, or switch on 18+ mode.")
