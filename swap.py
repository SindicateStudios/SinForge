"""Runs a model that is bigger than the free graphics memory, by passing its last layers through one at a time."""
import torch
from torch import nn

GB = 2**30


def size(module: nn.Module) -> int:
    return sum(part.nbytes for part in [*module.parameters(), *module.buffers()])


def layers_to_swap(layers: nn.ModuleList, resident: int, work: float, device: str) -> int:
    """How many layers won't fit. `resident` is everything that must stay, in bytes; `work` is spare room, in GB."""
    if device != "cuda":
        return 0
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0]
    missing = resident + work * GB - free
    if missing <= 0:
        return 0
    return min(len(layers) - 2, int(missing / size(layers[-1])) + 1)


class Swap:
    """While open, the model is in graphics memory except its last `count` layers, which visit when it's their turn."""

    def __init__(self, model: nn.Module, layers: nn.ModuleList, count: int, device: str):
        self._model, self._device, self._hooks = model, device, []
        self._resting = list(layers)[len(layers) - count:] if count else []

    def __enter__(self):
        inside = {id(part) for layer in self._resting for part in layer.modules()}

        def move(module):
            if id(module) in inside:
                return
            for part in [*module.parameters(recurse=False), *module.buffers(recurse=False)]:
                part.data = part.data.to(self._device)
            for child in module.children():
                move(child)

        move(self._model)
        for layer in self._resting:
            home = [(part, part.data) for part in [*layer.parameters(), *layer.buffers()]]
            self._hooks += [layer.register_forward_pre_hook(lambda *_, home=home: self._visit(home)),
                            layer.register_forward_hook(lambda *_, home=home: self._leave(home), always_call=True)]

    def _visit(self, home):
        for part, data in home:
            part.data = data.to(self._device)

    @staticmethod
    def _leave(home):
        for part, data in home:  # nothing changed, so there is no need to copy it back
            part.data = data

    def __exit__(self, *_):
        for hook in self._hooks:
            hook.remove()
        self._model.to("cpu")
