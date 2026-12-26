"""Short videos from one image, with Wan 2.2 5B Turbo. Made to fit in 8 GB, one part at a time."""
import gc
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from engine import LEVEL, VIDEO, Cancelled, Engine, Job, open_flat
import card
import covered
import lean
import store
import swap

RATE = 24
LENGTHS = {"2 seconds": 49, "3 seconds": 73, "5 seconds": 121}
CHAINED = {"30 seconds": 6, "1 minute": 12}  # that many 5-second parts, each going on from the last
CHOICES = [*LENGTHS, *CHAINED]
QUALITY = {"Quick": 480 * 832, "Best": 704 * 1280}
STEPS = 4


# Brightness and colour, worked out separately, so colour can be held without flattening the light.
_TO_YCC = np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]], np.float32)
_TO_RGB = np.linalg.inv(_TO_YCC).astype(np.float32)


def colour_of(frames) -> tuple[np.ndarray, np.ndarray]:
    """Average and spread of brightness and colour over a few frames."""
    picks = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, min(9, len(frames)))]
    pixels = np.concatenate([np.asarray(f, np.float32)[::4, ::4].reshape(-1, 3) for f in picks]) @ _TO_YCC.T
    return pixels.mean(0), pixels.std(0) + 1e-3


class ColourLock:
    """Each part of a long video starts from the last frame of the one before, so small colour shifts add up
    until the whole picture turns one colour. This pulls every part back to the colours of the very first frame,
    with one correction per part, so lights that flash and sweep within a part still do."""

    def __init__(self, first):
        self.mean, self.spread = colour_of([first])

    def fix(self, frames) -> list:
        mean, spread = colour_of(frames)
        scale = np.clip(self.spread / spread, 0.75, 1.33)
        scale[0] = 1 + (scale[0] - 1) * 0.5  # brightness changes on purpose more than colour does
        shift = self.mean - mean * scale
        shift[0] *= 0.5
        fixed = []
        for frame in frames:
            ycc = np.asarray(frame, np.float32) @ _TO_YCC.T
            fixed.append(np.clip((ycc * scale + shift) @ _TO_RGB.T, 0, 255).astype(np.uint8))
        return fixed


def frame_size(width: int, height: int, quality: str) -> tuple[int, int]:
    """The closest size the video model can draw: the same shape, with both sides divisible by 32."""
    scale = (QUALITY[quality] / (width * height)) ** 0.5
    return tuple(max(256, round(side * scale / 32) * 32) for side in (width, height))


class Filmer:
    def __init__(self, engine: Engine):
        self.engine = engine
        self._note = ""

    def make(self, source: Path | None, job: Job, scene: str, moves: list[str], length: str, quality: str,
             seed: int, on_phase, on_step, on_part=lambda number: None, on_part_done=lambda: None,
             after: Path | None = None, name: str = "") -> Path:
        """One clip, or several joined end to end: each starts from the last frame of the one before.

        `after` is an earlier video to carry on from; the new file holds it and then the new part.
        """
        if not any(VIDEO.glob("*.gguf")) or not (VIDEO / "vae").is_dir():
            raise FileNotFoundError("The video model isn't downloaded yet. Close this, run setup.bat and try again.")
        import imageio.v2 as imageio

        device, dtype = self.engine.device, self.engine.dtype
        if after:
            with imageio.get_reader(str(after)) as reader:
                for last in reader:
                    pass
            first = Image.fromarray(np.asarray(last).astype(np.uint8))
        else:
            image = open_flat(source)
            covered.check(image)
            first = ImageOps.fit(image, frame_size(*image.size, quality), Image.LANCZOS)
        width, height = first.size
        if after:  # hold the colours of where the video began, not where it ended
            with imageio.get_reader(str(after)) as reader:
                lock = ColourLock(Image.fromarray(np.asarray(reader.get_data(0)).astype(np.uint8)))
        else:
            lock = ColourLock(first)
        parts, count = CHAINED.get(length, 1), LENGTHS.get(length, LENGTHS["5 seconds"])
        started = time.perf_counter()
        self.engine.unload()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        path, writer = self._open(job, name or moves[0])
        try:
            if after:
                with imageio.get_reader(str(after)) as reader:
                    for frame in reader:
                        writer.append_data(frame)
            for part in range(parts):
                on_part(part)
                words = f"{moves[part % len(moves)].rstrip('. ')}. {scene}".strip(" .") + "."
                on_phase("Reading the description")
                embeds = self._read(words, device, dtype)
                self._check()
                on_phase("Loading the video model")
                frames = self._draw(first, embeds, count, seed + part, device, dtype, on_phase, on_step)
                self._check()
                for number in np.linspace(0, len(frames) - 1, 9).astype(int):
                    covered.check(Image.fromarray(np.asarray(frames[number]).astype(np.uint8)))
                if part > 0 or after:  # the first part starts from the picture itself, so it can't have drifted yet
                    frames = lock.fix(frames)
                on_phase("Saving")
                joined = part > 0 or after is not None  # its first frame is the last one already written
                for frame in frames[1 if joined else 0:]:
                    writer.append_data(frame)
                first = Image.fromarray(np.asarray(frames[-1]).astype(np.uint8))
                del frames
                self._clean(device)
                on_part_done()
            writer.close()
        except BaseException:
            writer.close()
            path.unlink(missing_ok=True)  # half a video is no use to anyone
            raise
        finally:
            self._clean(device)
        line = f"Video, {length}{' added' if after else ''}, {width} x {height}: {time.perf_counter() - started:.0f} seconds"
        if device == "cuda":
            line += f", used up to {torch.cuda.max_memory_reserved() / 2**30:.1f} GB graphics memory{self._note}"
        print(line, flush=True)
        return path

    def _check(self):
        if self.engine._stop.is_set():
            raise Cancelled

    @staticmethod
    def _clean(device):
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    def _read(self, words: str, device, dtype) -> torch.Tensor:
        from transformers import AutoTokenizer, BitsAndBytesConfig, UMT5EncoderModel

        small = VIDEO / "text_encoder_4bit"
        options = dict(dtype=dtype, local_files_only=True)
        if (small / "ready.txt").is_file():
            folder = small
        else:
            folder = VIDEO / "text_encoder"
            if device == "cuda" and not LEVEL.full_reader:
                options["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=dtype)
        if device == "cuda":
            options["device_map"] = {"": 0}
        encoder = UMT5EncoderModel.from_pretrained(folder, **options)
        tokenizer = AutoTokenizer.from_pretrained(VIDEO / "tokenizer", local_files_only=True)
        tokens = tokenizer([words], padding="max_length", max_length=512, truncation=True, return_tensors="pt")
        with torch.no_grad():
            found = encoder(tokens.input_ids.to(device), tokens.attention_mask.to(device)).last_hidden_state
        found = found * tokens.attention_mask.to(device)[..., None]  # the model expects plain zeros after the text
        found = found.to("cpu", dtype)
        del encoder
        self._clean(device)
        return found

    def _draw(self, first, embeds, count, seed, device, dtype, on_phase, on_step) -> np.ndarray:
        from diffusers import (AutoencoderKLWan, FlowMatchLCMScheduler, GGUFQuantizationConfig,
                               WanImageToVideoPipeline, WanTransformer3DModel)

        vae = AutoencoderKLWan.from_pretrained(VIDEO / "vae", torch_dtype=dtype, local_files_only=True)
        transformer = WanTransformer3DModel.from_single_file(
            str(card.weights(VIDEO, LEVEL.video)), config=str(VIDEO), subfolder="transformer",
            quantization_config=GGUFQuantizationConfig(compute_dtype=dtype), torch_dtype=dtype, local_files_only=True)

        class Scheduler(FlowMatchLCMScheduler):  # the model learned to work in four big steps, with fresh noise between
            def set_timesteps(self, steps, device=None, **_):
                super().set_timesteps(steps, device, sigmas=[1 - index / steps for index in range(steps)])

        scheduler = Scheduler(shift=5.0)
        torch.manual_seed(seed)

        class Pipeline(WanImageToVideoPipeline):
            _execution_device = torch.device(device)  # the parts come and go, so say where the work happens

        pipe = Pipeline(tokenizer=None, text_encoder=None, vae=vae, scheduler=scheduler,
                        transformer=transformer, expand_timesteps=True)
        pipe.set_progress_bar_config(disable=True)

        encode = vae.encode

        def visit(pixels, **options):  # the decoder only comes in for the first picture, then makes room
            vae.to(device)
            found = encode(pixels.to(device), **options)
            vae.to("cpu")
            self._clean(device)
            return found

        vae.encode = visit

        lean.slim(transformer, first.height * first.width // 1024)
        on_phase("Drawing the first frames")
        patches = ((count - 1) // 4 + 1) * first.height * first.width / 1024
        count_out = swap.layers_to_swap(transformer.blocks, swap.size(transformer), patches * 7e-5 + 0.7, device)
        self._note = f", {count_out} of {len(transformer.blocks)} layers swapped" if count_out else ""
        drawn = STEPS * len(transformer.blocks)
        whole = round(drawn * 1.6)  # decoding takes about that much longer
        ticks = iter(range(1, drawn + 1))

        def block_done(*_):  # each step takes a while, so count its parts
            self._check()
            on_step(next(ticks), whole)

        for block in transformer.blocks:
            block.register_forward_hook(block_done)
        with swap.Swap(transformer, transformer.blocks, count_out, device):
            latents = pipe(
                image=first, prompt_embeds=embeds.to(device), height=first.height, width=first.width,
                num_frames=count, num_inference_steps=STEPS, guidance_scale=1.0,
                generator=torch.Generator("cpu").manual_seed(seed), output_type="latent",
            ).frames
        self._check()
        on_phase("Turning it into a video")
        self._clean(device)
        vae.to(device)
        shape = (1, vae.config.z_dim, 1, 1, 1)
        mean = torch.tensor(vae.config.latents_mean).view(shape).to(device, dtype)
        spread = torch.tensor(vae.config.latents_std).view(shape).to(device, dtype)

        def part_done(done, total):
            self._check()
            on_step(round(drawn + (whole - drawn) * done / total), whole, "Turning it into a video")

        return lean.decode(vae, latents.to(device, dtype) * spread + mean, part_done)

    @staticmethod
    def _open(job: Job, words: str):
        import imageio.v2 as imageio

        folder = store.images_folder() / "Videos"
        folder.mkdir(parents=True, exist_ok=True)
        name = store.file_words(words) or "video"
        path = store.unused(folder / f"{time.strftime('%Y-%m-%d %H%M%S')}_{name}.mp4")
        writer = imageio.get_writer(
            str(path), fps=RATE, codec="libx264", macro_block_size=None, ffmpeg_log_level="error",
            output_params=["-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                           "-metadata", "comment=SinForge (AI generated)"])
        return path, writer
