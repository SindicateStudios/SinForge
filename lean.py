"""A memory-saving way to run the video model. Same result, about a third of the working memory.

When a video starts from a picture, every patch is either "finished" (the first frame) or "still noisy" (the rest).
The library stores the time information for each patch separately, which takes gigabytes. Two copies are enough.
"""
import types

import numpy as np
import torch

PIECE = 4096  # patches worked on at a time, where the order doesn't matter


def slim(transformer, first: int):
    """`first` is how many patches belong to the first frame."""
    embedder = transformer.condition_embedder
    original = embedder.forward

    def embed(timestep, *args, timestep_seq_len=None, **options):
        both = torch.stack([timestep[0], timestep[-1]])
        time, steps, *rest = original(both, *args, timestep_seq_len=2, **options)
        rows = torch.ones(timestep_seq_len, dtype=torch.long, device=time.device)
        rows[:first] = 0
        return time[:, rows], steps, *rest

    embedder.forward = embed
    for block in transformer.blocks:
        block.forward = types.MethodType(_block, block)
        block._first = first


def _block(self, hidden, words, time, rotary):
    parts = self.scale_shift_table.unsqueeze(0) + time.float()  # 1, 2 kinds of patch, 6, width
    count, first = hidden.shape[1], self._first
    pieces = [(slice(start, min(start + PIECE, stop)), parts[:, kind])
              for kind, (begin, stop) in enumerate(((0, first), (first, count)))
              for start in range(begin, stop, PIECE)]

    def adjusted(norm, where, part, shift):
        return (norm(hidden[:, where].float()) * (1 + part[:, shift + 1:shift + 2]) + part[:, shift:shift + 1]).to(hidden.dtype)

    ready = torch.empty_like(hidden)
    for where, part in pieces:
        ready[:, where] = adjusted(self.norm1, where, part, 0)
    found = self.attn1(ready, None, None, rotary)
    del ready
    result = torch.empty_like(hidden)
    for where, part in pieces:
        result[:, where] = (hidden[:, where].float() + found[:, where] * part[:, 2:3]).to(hidden.dtype)
    hidden = result
    del found

    hidden = hidden + self.attn2(self.norm2(hidden.float()).type_as(hidden), words, None, None)

    for where, part in pieces:
        more = self.ffn(adjusted(self.norm3, where, part, 3))
        hidden[:, where] = (hidden[:, where].float() + more.float() * part[:, 5:6]).to(hidden.dtype)
    return hidden


TILE, OVERLAP = 24, 4  # in latent pixels, 16 to one in the video


def _starts(length: int) -> list[int]:
    if length <= TILE:
        return [0]
    count = -(-(length - OVERLAP) // (TILE - OVERLAP))
    return [round(index * (length - TILE) / (count - 1)) for index in range(count)]


def _fade(size: int, begin: bool, end: bool, overlap: int) -> np.ndarray:
    ramp = (np.arange(overlap, dtype=np.float32) + 0.5) / overlap
    weight = np.ones(size, dtype=np.float32)
    if not begin:
        weight[:overlap] = ramp
    if not end:
        weight[size - overlap:] = np.minimum(weight[size - overlap:], ramp[::-1])
    return weight


@torch.no_grad()
def decode(vae, latents: torch.Tensor, on_part) -> np.ndarray:
    """Turn latents into frames, one tile at a time, and keep the finished tiles in normal memory.

    `on_part(done, total)` may raise to stop early.
    """
    from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify

    _, _, length, height, width = latents.shape
    zoom = vae.config.scale_factor_spatial
    frames = (length - 1) * vae.config.scale_factor_temporal + 1
    total = np.zeros((frames, height * zoom, width * zoom, 3), dtype=np.float32)
    shares = np.zeros((height * zoom, width * zoom), dtype=np.float32)
    tops, lefts = _starts(height), _starts(width)
    done, parts = 0, len(tops) * len(lefts) * length
    for top in tops:
        for left in lefts:
            vae.clear_cache()
            pieces = []
            for index in range(length):
                vae._conv_idx = [0]
                part = vae.post_quant_conv(latents[:, :, index:index + 1, top:top + TILE, left:left + TILE])
                pieces.append(vae.decoder(part, feat_cache=vae._feat_map, feat_idx=vae._conv_idx, first_chunk=index == 0))
                done += 1
                on_part(done, parts)
            tile = torch.cat(pieces, dim=2)
            if vae.config.patch_size is not None:
                tile = unpatchify(tile, patch_size=vae.config.patch_size)
            tile = tile[0].clamp(-1, 1).permute(1, 2, 3, 0).float().cpu().numpy()
            rows, columns = tile.shape[1:3]
            weight = np.outer(_fade(rows, top == tops[0], top == tops[-1], OVERLAP * zoom),
                              _fade(columns, left == lefts[0], left == lefts[-1], OVERLAP * zoom))
            area = (slice(top * zoom, top * zoom + rows), slice(left * zoom, left * zoom + columns))
            shares[area] += weight
            for frame in range(frames):
                total[(frame, *area)] += tile[frame] * weight[..., None]
    vae.clear_cache()
    finished = np.empty(total.shape, dtype=np.uint8)
    for frame in range(frames):
        finished[frame] = ((total[frame] / shares[..., None] + 1) * 127.5).round().clip(0, 255)
    return finished
