"""A quick, rough picture of an image that is still being made."""
import base64
import io

import torch
from PIL import Image

# How much red, green and blue each of the 16 latent channels stands for. This skips the slow decoder.
_COLOURS = torch.tensor([
    [-0.0346, 0.0244, 0.0681], [0.0034, 0.0210, 0.0687], [0.0275, -0.0668, -0.0433], [-0.0174, 0.0160, 0.0617],
    [0.0859, 0.0721, 0.0329], [0.0004, 0.0383, 0.0115], [0.0405, 0.0861, 0.0915], [-0.0236, -0.0185, -0.0259],
    [-0.0245, 0.0250, 0.1180], [0.1008, 0.0755, -0.0421], [-0.0515, 0.0201, 0.0011], [0.0428, -0.0012, -0.0036],
    [0.0817, 0.0765, 0.0749], [-0.1264, -0.0522, -0.1103], [-0.0280, -0.0881, -0.0499], [-0.1262, -0.0982, -0.0778],
])
_BASE = torch.tensor([-0.0329, -0.0718, -0.0851])


class Guess:
    """Works out from two steps in a row where the image is heading."""

    def __init__(self, sigmas):
        self._sigmas = [float(sigma) for sigma in sigmas]
        self._before = None

    def picture(self, index: int, latents: torch.Tensor) -> Image.Image | None:
        now, before = latents.detach()[0].float(), self._before
        self._before = now
        sigma, after = self._sigmas[index], self._sigmas[index + 1]
        if after == 0:
            clean = now
        elif before is None or sigma == after:
            return None
        else:
            clean = now - after * (now - before) / (after - sigma)
        pixels = torch.einsum("chw,cr->hwr", clean, _COLOURS.to(clean)) + _BASE.to(clean)
        return Image.fromarray(((pixels + 1) / 2).clamp(0, 1).mul(255).byte().cpu().numpy())


# The same for the 4 latent channels of SDXL and SD 1.5 models.
_SDXL_COLOURS = torch.tensor([[0.3651, 0.4232, 0.4341], [-0.2533, -0.0042, 0.1068],
                              [0.1076, 0.1111, -0.0362], [-0.3165, -0.2492, -0.2188]])
_SDXL_BASE = torch.tensor([0.1084, -0.0175, -0.0011])


_SD15_COLOURS = torch.tensor([[0.3512, 0.2297, 0.3227], [0.3250, 0.4974, 0.2350],
                              [-0.2829, 0.1762, 0.2721], [-0.2120, -0.2616, -0.7177]])


def checkpoint_picture(latents: torch.Tensor, kind: str) -> Image.Image:
    now = latents.detach()[0].float()
    colours, base = (_SDXL_COLOURS, _SDXL_BASE) if kind == "sdxl" else (_SD15_COLOURS, torch.zeros(3))
    pixels = torch.einsum("chw,cr->hwr", now, colours.to(now)) + base.to(now)
    return Image.fromarray(((pixels + 1) / 2).clamp(0, 1).mul(255).byte().cpu().numpy())


def as_link(image: Image.Image) -> str:
    """The picture as text, so it never needs its own file or web address."""
    file = io.BytesIO()
    image.save(file, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(file.getvalue()).decode()
