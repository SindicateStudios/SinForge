"""The pose model: an add-on for Fast mode that follows a stick figure, and can also fill in missing parts."""
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

# The "lite" version steers three of the main layers and both early ones.
SHAPE = dict(control_layers_places=[0, 10, 20], control_refiner_layers_places=[0, 1], control_in_dim=33,
             add_control_noise_refiner="control_noise_refiner")


def load(path: Path, device: str, dtype, shape: dict | None = None):
    if not path.is_file():
        raise FileNotFoundError("The pose model isn't downloaded yet. Close this, run setup.bat and try again.")
    from accelerate import init_empty_weights
    from diffusers import ZImageControlNetModel
    from safetensors.torch import load_file

    with init_empty_weights():
        model = ZImageControlNetModel(**(shape or SHAPE))
    weights = {name: value.to(dtype) for name, value in load_file(path).items()}
    model.load_state_dict(weights, strict=True, assign=True)
    if device == "cuda":
        _pack(model, dtype)  # from 2 GB to about 0.6 GB, so it fits next to the main model
    return model.eval().requires_grad_(False)


def _pack(module: nn.Module, dtype):
    import bitsandbytes as bnb

    for name, child in module.named_children():
        if isinstance(child, nn.Linear) and name not in ("before_proj", "after_proj") and child.weight.numel() > 1e6:
            small = bnb.nn.Linear4bit(child.in_features, child.out_features, bias=child.bias is not None,
                                      compute_dtype=dtype, quant_type="nf4", device="meta")
            small.weight = bnb.nn.Params4bit(child.weight.data, requires_grad=False, quant_type="nf4")
            small.bias = child.bias
            setattr(module, name, small)
        else:
            _pack(child, dtype)


class Hint:
    """Swaps what the pose model is shown: the stick figure, or an image with a part still to be drawn."""

    def __init__(self, model, hint: torch.Tensor, vae):
        self._model, self._hint, self._forward = model, hint, model.forward
        self._vae, self._encode = vae, vae.encode

    def __enter__(self):
        self._model.forward = lambda x, t, words, _hint, **options: self._forward(
            x, t, words, self._hint.repeat(len(x), 1, 1, 1, 1), **options)
        # The pipeline would encode a picture we don't use, and that needs memory the main model wants.
        nothing = self._hint[:, :16, 0]
        self._vae.encode = lambda _: SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: nothing))

    def __exit__(self, *_):
        self._model.forward = self._forward
        self._vae.encode = self._encode
