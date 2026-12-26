"""Enlarges a finished image 2 or 4 times with Real-ESRGAN (BSD licence, by Xintao Wang and others)."""
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

TILE = 256  # pixels of the original worked on at a time, so it fits beside everything else in 8 GB
EDGE = 16  # extra pixels around each tile, thrown away afterwards, which hides the seams


class _Dense(nn.Module):
    def __init__(self, width=64, growth=32):
        super().__init__()
        for number in range(1, 6):
            out = growth if number < 5 else width
            setattr(self, f"conv{number}", nn.Conv2d(width + (number - 1) * growth, out, 3, 1, 1))

    def forward(self, x):
        seen = [x]
        for number in range(1, 5):
            seen.append(F.leaky_relu(getattr(self, f"conv{number}")(torch.cat(seen, 1)), 0.2))
        return self.conv5(torch.cat(seen, 1)) * 0.2 + x


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = _Dense(), _Dense(), _Dense()

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class _Net(nn.Module):
    """The layer names match the published weights file."""

    def __init__(self, width=64, blocks=23):
        super().__init__()
        self.conv_first = nn.Conv2d(3, width, 3, 1, 1)
        self.body = nn.Sequential(*[_Block() for _ in range(blocks)])
        self.conv_body = nn.Conv2d(width, width, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(width, width, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(width, width, 3, 1, 1)
        self.conv_hr = nn.Conv2d(width, width, 3, 1, 1)
        self.conv_last = nn.Conv2d(width, 3, 3, 1, 1)

    def forward(self, x):
        x = self.conv_first(x)
        x = x + self.conv_body(self.body(x))
        x = F.leaky_relu(self.conv_up1(F.interpolate(x, scale_factor=2)), 0.2)
        x = F.leaky_relu(self.conv_up2(F.interpolate(x, scale_factor=2)), 0.2)
        return self.conv_last(F.leaky_relu(self.conv_hr(x), 0.2))


def load(path) -> nn.Module:
    if not path.is_file():
        raise FileNotFoundError(f"The enlarging model is missing. It belongs in {path}")
    weights = torch.load(path, map_location="cpu", weights_only=True)
    net = _Net()
    net.load_state_dict(weights.get("params_ema", weights))
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def enlarge(net: nn.Module, image: Image.Image, scale: int, device: str, dtype, on_tile=None) -> Image.Image:
    """`on_tile(done, total)` may raise to stop early."""
    net.to(device, dtype)
    try:
        pixels = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)[None].float() / 255
        pixels = F.pad(pixels, (EDGE,) * 4, mode="reflect")
        width, height = image.size
        result = Image.new("RGB", (width * scale, height * scale))
        corners = [(x, y) for y in range(0, height, TILE) for x in range(0, width, TILE)]
        for number, (x, y) in enumerate(corners, 1):
            w, h = min(TILE, width - x), min(TILE, height - y)
            part = pixels[:, :, y:y + h + 2 * EDGE, x:x + w + 2 * EDGE].to(device, dtype)
            big = net(part)[0, :, EDGE * 4:(EDGE + h) * 4, EDGE * 4:(EDGE + w) * 4].float().clamp(0, 1)
            tile = Image.fromarray((big * 255).round().byte().permute(1, 2, 0).cpu().numpy())
            if scale != 4:
                tile = tile.resize((w * scale, h * scale), Image.LANCZOS)
            result.paste(tile, (x * scale, y * scale))
            if on_tile:
                on_tile(number, len(corners))
        return result
    finally:
        net.to("cpu")
