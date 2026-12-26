"""Loads the models and makes images. Fits in 8 GB of graphics memory, and uses more when the card has it."""
import gc
import inspect
import json
import os
import random
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

# The libraries would otherwise look online for optional speed-ups, which fails offline.
os.environ["USE_HUB_KERNELS"] = "NO"

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from PIL.PngImagePlugin import PngInfo

import card
import checkpoints
import covered
import poses
import previews
import store
import swap
from safety import NOT_SHOWN, plain

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
UPSCALER = MODELS / "upscale" / "RealESRGAN_x4plus.pth"
CUTOUT = MODELS / "cutout" / "isnet-general-use.onnx"
POSE = MODELS / "pose" / "Z-Image-Turbo-Fun-Controlnet-Union-2.1-lite-2602-8steps.safetensors"
VIDEO = MODELS / "video"
LEVEL = card.level()  # what this graphics card can do
LARGEST = LEVEL.largest  # pixels; the most that can be redrawn
REFINED = LEVEL.refined  # pixels; above this, redrawing spills out of the card and takes three times as long
SHARED = MODELS / "shared"  # text encoder, tokenizer and VAE, used by both modes


@dataclass(frozen=True)
class Mode:
    folder: str
    steps: int
    guidance: float
    kind: str = "z-image"  # or "sdxl" or "sd15": a checkpoint from models\sdxl
    file: str = ""
    sampler: str = ""
    speed_up: bool = False  # merge in DMD2 when it loads
    adult_ok: bool = True  # False: this model refuses 18+ mode
    clip_skip: int = 0

    @property
    def checkpoint(self) -> bool:
        return self.kind != "z-image"


BEFORE_WORK: list = []  # called when an image or video job starts

BUILT_IN = {
    "Accurate": Mode("accurate", 36, 4.0),
    "Fast": Mode("fast", 9, 0.0),
}
MODES = dict(BUILT_IN)  # plus every SDXL checkpoint that is downloaded; see refresh_models()


def refresh_models() -> list[str]:
    """Look again for SDXL checkpoints. The same dictionary is kept, so every part of the app sees the change."""
    found = {model.name: Mode("", model.steps, model.guidance, model.kind, str(model.file), model.sampler,
                              model.speed_up, model.adult_ok, model.clip_skip)
             for model in checkpoints.found() if model.name not in BUILT_IN}
    MODES.clear()
    MODES.update(BUILT_IN)
    MODES.update(found)
    return list(MODES)


def mode_of(name: str) -> Mode:
    """The settings for a model, or Fast's if that model has since been deleted."""
    return MODES.get(name) or MODES["Fast"]


def uses_negative(mode: str, guidance: float | None = None) -> bool:
    """Whether the Keep out list does anything. SDXL ignores it at prompt strength 1 or lower."""
    preset = mode_of(mode)
    guidance = preset.guidance if guidance is None else guidance
    return guidance > (1.0 if preset.checkpoint else 0.0)


refresh_models()

STYLES = {
    "None": "",
    "Photo": "Realistic photograph, natural skin texture, sharp focus, true-to-life lighting.",
    "Cinematic": "Cinematic film still, dramatic lighting, shallow depth of field, rich colour grading.",
    "Anime": "High-quality anime illustration, clean line art, expressive colour.",
    "Digital painting": "Detailed digital painting, visible brushwork, strong composition.",
    "Game concept art": "Video game concept art, clear silhouettes, atmospheric environment design.",
    "Boudoir photo (18+)": "Intimate boudoir photograph of a nude or lingerie subject, 85mm lens, soft window "
                           "light, real skin with visible pores and fine hair, natural body, muted warm tones.",
    "Fine-art nude (18+)": "Fine-art nude photograph, sculptural side light, deep clean shadows, elegant pose, "
                           "natural proportions, real skin texture, museum-quality print.",
    "Black and white nude (18+)": "Black and white fine-art nude photograph, dramatic low-key light, rich "
                                  "contrast, fine film grain, graceful lines of the body.",
    "Film nude (18+)": "Nude photograph shot on 35mm colour film, gentle grain, slightly faded colours, "
                       "candid and relaxed mood, natural skin.",
    "3D render": "Polished 3D render, physically based materials, soft studio lighting.",
}

SIZES = {
    "Square 1024 × 1024": (1024, 1024),
    "Wide 1280 × 720 (YouTube thumbnail)": (1280, 720),
    "Tall 720 × 1280 (Shorts, Reels)": (720, 1280),
    "Portrait 896 × 1152": (896, 1152),
    "Landscape 1152 × 896": (1152, 896),
    "Small test 768 × 768": (768, 768),
    **card.sizes(LEVEL),
}

ADULT_CUE = "mature adult, grown-up adult proportions, adult face"

DEFAULT_NEGATIVE = (
    "blurry, low quality, deformed hands, extra fingers, extra limbs, bad anatomy, "
    "distorted face, watermark, text, logo, jpeg artifacts, plastic skin, airbrushed, long neck, fused fingers, "
    "twisted torso, uneven breasts"
)


class Cancelled(Exception):
    pass


@dataclass
class Job:
    prompt: str
    mode: str
    negative: str = ""
    width: int = 1024
    height: int = 1024
    steps: int = 36
    guidance: float = 4.0
    seed: int = 0
    adult: bool = False
    lineage: str = ""  # descriptions of the images this one was made from
    uploaded: bool = False  # an uploaded photo, or made from one
    typed: str = ""  # what was in the description box, so Undo can bring it back
    who: str = ""  # the character and style picked; empty on images from older versions
    style: str = ""
    batch: str = ""  # images made by one click share this
    pose: str = ""  # a ready-made pose, if one was picked
    pose_flip: bool = False
    pose_strength: float = 0.8
    view: str = ""  # camera angle | facing | position | framing | lens
    sampler: str = ""  # SDXL models only


_started = [time.perf_counter()]  # when the work behind the next saved image began


def _timed(method):
    def run(*args, **kwargs):
        _started[0] = time.perf_counter()
        return method(*args, **kwargs)
    run.__name__, run.__doc__ = method.__name__, method.__doc__
    return run


def new_seed() -> int:
    return random.randint(0, 2**31 - 1)


def _one_at_a_time(transformer):
    """Accurate mode needs two drawings per step: with the prompt and with the keep-out list.

    Both together overflow an 8 GB card, which makes every step crawl. One after the other
    gives the same picture and fits.
    """
    together = transformer.forward

    def forward(x, t, cap_feats, *args, **kwargs):
        kwargs["return_dict"] = False
        results = []
        for index in range(len(x)):
            part = slice(index, index + 1)
            results += list(together(x[part], t[part], cap_feats[part], *args, **kwargs)[0])
        return (results,)

    transformer.forward = forward


class Engine:
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.pipe = None
        self.mode = None
        self._shared = None
        self._embeds = {}
        self._upscaler = None
        self._control = None  # the pose model, loaded the first time it is needed
        self._note = ""
        self.preview = None  # a rough picture of the image being made
        self._stop = threading.Event()
        self._sampler = ""
        self._stay = LEVEL.stay and self.device == "cuda"  # turned off if the card runs out anyway
        self._full_reader = LEVEL.full_reader and self.device == "cuda"
        self._fine_decoder = LEVEL.fine_decoder and self.device == "cuda"

    # ---------- loading ----------
    def _load_shared(self):
        if self._shared is None:
            from diffusers import AutoencoderKL
            from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3Model

            options = {"dtype": self.dtype, "local_files_only": True}
            if self.device == "cuda" and not self._full_reader:
                options["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=self.dtype,
                )
                options["device_map"] = {"": 0}
            encoder = Qwen3Model.from_pretrained(SHARED / "text_encoder", **options)
            tokenizer = AutoTokenizer.from_pretrained(SHARED / "tokenizer", local_files_only=True)
            vae = AutoencoderKL.from_pretrained(SHARED / "vae",
                                                torch_dtype=torch.float32 if self._fine_decoder else self.dtype)
            if self._fine_decoder:  # the rest works in BF16, so bring what comes in up to the decoder's precision
                encode = vae.encode
                vae.encode = lambda pixels, *args, **options: encode(pixels.to(torch.float32), *args, **options)
            self._shared = dict(text_encoder=encoder, tokenizer=tokenizer, vae=vae)
        return self._shared

    def _load(self, mode: str):
        if self.mode == mode:
            return
        if mode_of(mode).checkpoint:
            return self._load_checkpoint(mode)
        from diffusers import (
            FlowMatchEulerDiscreteScheduler,
            GGUFQuantizationConfig,
            ZImagePipeline,
            ZImageTransformer2DModel,
        )

        self._release()
        shared = self._load_shared()
        folder = MODELS / MODES[mode].folder
        weights = card.weights(folder, LEVEL.images)
        if not weights:
            raise FileNotFoundError(f"The {mode} model isn't downloaded. Run setup again.")
        if weights.is_dir():
            transformer = ZImageTransformer2DModel.from_pretrained(weights, torch_dtype=self.dtype, local_files_only=True)
        else:
            packed = {"quantization_config": GGUFQuantizationConfig(compute_dtype=self.dtype)} \
                if weights.suffix == ".gguf" else {}
            transformer = ZImageTransformer2DModel.from_single_file(
                str(weights), config=str(SHARED), subfolder="transformer", torch_dtype=self.dtype,
                local_files_only=True, **packed)
        print(f"{mode}: using {weights.name if weights.is_file() else 'the full-size model'}", flush=True)
        _one_at_a_time(transformer)
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(folder / "scheduler")
        self.pipe = ZImagePipeline(scheduler=scheduler, transformer=transformer, **shared)
        self._place(self.pipe)
        self.mode = mode

    def _load_checkpoint(self, mode: str):
        """An SDXL or SD 1.5 checkpoint. Z-Image's word reader is let go too, so the whole card is free for it."""
        from diffusers import AutoencoderKL, StableDiffusionPipeline, StableDiffusionXLPipeline

        preset = MODES[mode]
        self._release()
        self._shared = None
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        file = Path(preset.file)
        kind = StableDiffusionXLPipeline if preset.kind == "sdxl" else StableDiffusionPipeline
        extra = {} if preset.kind == "sdxl" else {"safety_checker": None, "feature_extractor": None,
                                                    "requires_safety_checker": False}
        if preset.kind == "sd15" and not checkpoints.has_decoder(file):  # some leave the image decoder out
            extra["vae"] = AutoencoderKL.from_pretrained(checkpoints.BASE15 / "vae", torch_dtype=self.dtype,
                                                         local_files_only=True)
        if file.is_dir():  # Hugging Face's folder layout
            pipe = kind.from_pretrained(file, torch_dtype=self.dtype, local_files_only=True, **extra)
        else:
            base = checkpoints.BASE if preset.kind == "sdxl" else checkpoints.BASE15
            pipe = kind.from_single_file(str(file), config=str(base), torch_dtype=self.dtype, local_files_only=True,
                                         **extra)
        if preset.speed_up:
            changed = checkpoints.merge_speed_up(pipe)
            print(f"Merged the DMD2 speed-up into {changed} layers", flush=True)
        if preset.kind == "sd15" and not hasattr(pipe.text_encoder, "text_model"):
            # The SD 1.5 pipeline looks for an older layout of the word reader when skipping its last layer.
            # Pointing that name back at the reader itself is all it needs; it isn't added as a second copy.
            object.__setattr__(pipe.text_encoder, "text_model", pipe.text_encoder)
        pipe.scheduler = sampler(preset.sampler, pipe.scheduler.config)
        self._sampler = preset.sampler
        self.pipe = pipe
        self._place(pipe)
        self.mode = mode

    def _place(self, pipe):
        """Small cards: only the part that is working is in graphics memory, and the rest waits in RAM.
        Big cards: the image model stays put, and a full-size description reader only visits."""
        pipe.set_progress_bar_config(disable=True)
        if self._stay:
            for name, part in pipe.components.items():
                if isinstance(part, torch.nn.Module) and not getattr(part, "is_quantized", False) \
                        and not (name == "text_encoder" and self._visits(part)):
                    part.to(self.device)
        elif self.device == "cuda":
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(self.device)

    def _visits(self, reader) -> bool:
        """A full-size description reader that nothing else is already moving in and out."""
        return self._full_reader and self._shared is not None and reader is self._shared["text_encoder"] \
            and not hasattr(reader, "_hf_hook")

    @contextmanager
    def reader_on_card(self):
        """While open, the description reader is in graphics memory, ready to work."""
        reader = self._shared["text_encoder"] if self._shared else None
        visiting = reader is not None and self._visits(reader)
        if visiting:
            reader.to(self.device)
        try:
            yield
        finally:
            if visiting:
                reader.to("cpu")
                torch.cuda.empty_cache()

    def unload(self):
        """Give back all memory, so the video model has room."""
        self._release()
        self._shared = None
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def _release(self):
        if self.pipe is not None:
            self.pipe.remove_all_hooks()
        self.pipe = None
        self._control = None  # it shares parts with the main model
        self.mode = None
        self._embeds.clear()
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()

    # ---------- generating ----------
    def begin(self):
        self._stop.clear()
        for hook in BEFORE_WORK:  # for example, ending the voice maker so its graphics memory is free
            hook()

    def stop(self):
        self._stop.set()

    def _encode(self, job: Job):
        unwanted = job.negative if job.adult else ", ".join(filter(None, [job.negative, NOT_SHOWN]))
        if mode_of(job.mode).checkpoint:
            return self._encode_checkpoint(job, unwanted)
        key = (job.prompt, unwanted, job.guidance > 0)
        if key not in self._embeds:
            self._embeds.clear()
            with torch.no_grad(), self.reader_on_card():
                self._embeds[key] = self.pipe.encode_prompt(
                    job.prompt,
                    negative_prompt=unwanted,
                    do_classifier_free_guidance=job.guidance > 0,
                )
        return self._embeds[key]

    def _encode_checkpoint(self, job: Job, unwanted: str) -> dict:
        """SDXL and SD 1.5 read 75 word-pieces at a time. A longer description is read in parts and joined,
        so nothing past the 75th piece is lost."""
        both = job.guidance > 1
        preset = mode_of(job.mode)
        key = ("checkpoint", job.mode, job.prompt, unwanted if both else "", both)
        if key in self._embeds:
            return self._embeds[key]
        self._embeds.clear()
        pipe = self.pipe
        text = job.prompt
        if job.adult:
            # These models often ignore the Keep out list (always at prompt strength 1), and anime ones lean
            # young by default, so 18+ images also say "adult" in the description itself. Not a setting.
            text = f"{ADULT_CUE}, {text}"
        wanted = word_parts(pipe.tokenizer, text)
        avoid = word_parts(pipe.tokenizer, unwanted) if both else [""]
        count = max(len(wanted), len(avoid)) if both else len(wanted)
        wanted += [""] * (count - len(wanted))
        avoid += [""] * (count - len(avoid))
        parts = []
        with torch.no_grad():
            for text, other in zip(wanted, avoid):
                parts.append(pipe.encode_prompt(text, device=pipe._execution_device, num_images_per_prompt=1,
                                                do_classifier_free_guidance=both, negative_prompt=other if both else None,
                                                clip_skip=preset.clip_skip or None))
        embeds = {"prompt_embeds": torch.cat([part[0] for part in parts], dim=1)}
        if both:
            embeds["negative_prompt_embeds"] = torch.cat([part[1] for part in parts], dim=1)
        if preset.kind == "sdxl":  # SDXL also has one summary of the whole description
            embeds["pooled_prompt_embeds"] = parts[0][2]
            if both:
                embeds["negative_pooled_prompt_embeds"] = parts[0][3]
        self._embeds[key] = embeds
        return embeds

    def _run(self, pipe, job: Job, steps: int, on_step, after_step=None, **extra) -> Image.Image:
        try:
            return self._run_once(pipe, job, steps, on_step, after_step, **extra)
        except torch.cuda.OutOfMemoryError:
            if not self._stay or "control_image" in extra:
                raise
        # Something else is using the card. Work the small-card way from here on: slower, but it fits.
        print("The graphics card is full, so SinForge is switching to its memory-saving way of working.", flush=True)
        self._stay = False
        for part in pipe.components.values():
            if isinstance(part, torch.nn.Module) and not getattr(part, "is_quantized", False):
                part.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        self._place(pipe)
        return self._run_once(pipe, job, steps, on_step, after_step, **extra)

    def _run_once(self, pipe, job: Job, steps: int, on_step, after_step=None, **extra) -> Image.Image:
        if self._stop.is_set():
            raise Cancelled
        big = job.width * job.height > (LEVEL.untiled if self._stay else 1_400_000)
        pipe.vae.enable_tiling() if big else pipe.vae.disable_tiling()

        guess = None
        own = mode_of(job.mode)
        sdxl = own.checkpoint and "control_image" not in extra  # the pose model is always Z-Image

        def step_done(_pipe, index, _t, values):
            nonlocal guess
            if self._stop.is_set():
                raise Cancelled
            if after_step:
                values["latents"] = after_step(index, values["latents"])
            if sdxl:
                picture = (previews.checkpoint_picture(values["latents"], own.kind)
                           if index + 1 >= 0.4 * pipe.num_timesteps else None)
            else:
                guess = guess or previews.Guess(pipe.scheduler.sigmas)
                picture = guess.picture(index, values["latents"])
            if picture and (job.adult or not covered.shows_nudity(picture)):
                self.preview = previews.as_link(picture)
            if on_step:
                on_step(index + 1, pipe.num_timesteps)
            return values

        started = time.perf_counter()
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        try:
            if sdxl:
                words = self._encode(job)
            else:
                positive, negative = self._encode(job)
                words = {"prompt_embeds": list(positive), "negative_prompt_embeds": list(negative)}
            if sdxl and "width" not in inspect.signature(pipe.__call__).parameters:
                words = {**words, "original_size": (job.height, job.width)} if own.kind == "sdxl" else words
                size = {}  # the redraw pipelines take their size from the image
            else:
                size = {"width": job.width, "height": job.height}
            image = pipe(
                **words,
                **size,
                num_inference_steps=steps,
                guidance_scale=job.guidance,
                generator=torch.Generator(self.device).manual_seed(job.seed),
                callback_on_step_end=step_done,
                **extra,
            ).images
            image = image[0] if isinstance(image, list) else self._decode(pipe, image)
            self._report(job, steps, time.perf_counter() - started, control="control_image" in extra)
            return image
        finally:
            # Also runs after Stop or an out-of-memory error, so the next image starts clean.
            self.preview = None
            pipe.maybe_free_model_hooks()
            if self.device == "cuda":
                torch.cuda.empty_cache()

    def _report(self, job: Job, steps: int, seconds: float, what: str = "", control: bool = False):
        what = what or f"{job.mode}{', pose model' if control else ''}, {steps} steps"
        line = f"{what}, {job.width} x {job.height}: {seconds:.0f} seconds"
        if self.device == "cuda":
            used = torch.cuda.max_memory_reserved() / 2**30
            total = torch.cuda.get_device_properties(0).total_memory / 2**30
            line += f", used up to {used:.1f} of {total:.1f} GB graphics memory"
        if self._note:
            line += f", {self._note}"
        print(line, flush=True)

    def generate(self, job: Job, on_step=None) -> tuple[Path, Job]:
        for attempts_left in (1, 0):
            try:
                return self._generate(job, on_step)
            except covered.Uncovered:  # with 18+ mode off: one more go with another seed, then give up
                if not attempts_left:
                    raise
                job = replace(job, seed=new_seed())
                if on_step:
                    on_step(0, job.steps)

    def _ready(self, job: Job, keep_size: bool = False) -> Job:
        """Load the job's model. An SDXL model also gets the sampler picked for it under Advanced."""
        self._load(job.mode)
        preset = mode_of(job.mode)
        if not preset.checkpoint:
            return job
        if job.adult and not preset.adult_ok:
            raise ValueError(f"{job.mode} is only for images with 18+ mode off. Pick another model for 18+ images.")
        if preset.sampler != self._sampler:
            self.pipe.scheduler = sampler(preset.sampler, self.pipe.scheduler.config)
            self._sampler = preset.sampler
        if preset.kind == "sd15" and not keep_size:  # SD 1.5 makes doubled bodies above about 0.4 megapixels
            scale = min(1.0, (448_000 / (job.width * job.height)) ** 0.5)
            job = replace(job, width=round(job.width * scale / 8) * 8, height=round(job.height * scale / 8) * 8)
        if preset.kind == "sdxl" and not keep_size and job.width * job.height > 1_600_000:  # and SDXL above this
            scale = (1_500_000 / (job.width * job.height)) ** 0.5
            job = replace(job, width=round(job.width * scale / 8) * 8, height=round(job.height * scale / 8) * 8)
        return replace(job, sampler=preset.sampler)

    def _generate(self, job: Job, on_step) -> tuple[Path, Job]:
        job = self._ready(job)
        if job.pose:
            figure = poses.draw(job.pose, job.width, job.height, job.pose_flip)
            image = self._controlled(job, max(job.steps, 9), job.pose_strength, on_step, figure=figure)
            return save(image, job, tag="pose"), job
        image = self._run(self.pipe, job, job.steps, on_step)
        return save(image, job), job

    # ---------- the pose model ----------
    def _decode(self, pipe, latents: torch.Tensor) -> Image.Image:
        """Turn latents into a picture. The main model moves out first, because both at once don't fit."""
        pipe.transformer.to("cpu")
        if self.device == "cuda":
            torch.cuda.empty_cache()
        vae = pipe.vae
        with torch.no_grad():
            latents = latents.to(vae.dtype) / vae.config.scaling_factor + vae.config.shift_factor
            return pipe.image_processor.postprocess(vae.decode(latents, return_dict=False)[0], output_type="pil")[0]

    def _latents(self, pipe, image: Image.Image) -> torch.Tensor:
        with torch.no_grad():
            pixels = pipe.image_processor.preprocess(image).to(self.device, pipe.vae.dtype)
            latents = pipe.vae.encode(pixels).latent_dist.mode()
        return (latents - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor

    def _controlled(self, job: Job, steps: int, strength: float, on_step, figure: Image.Image | None = None,
                    known: Image.Image | None = None, missing: Image.Image | None = None) -> Image.Image:
        """Draw with the pose model: follow `figure`, or fill the `missing` (white) part of `known`."""
        import control
        from diffusers import ZImageControlNetPipeline

        self._load("Fast")
        job = replace(job, guidance=0.0, negative="")
        self._encode(job)
        self.pipe.maybe_free_model_hooks()
        self.pipe.remove_all_hooks()
        for part in ("text_encoder", "transformer", "vae"):  # the word reader would otherwise stay behind
            getattr(self.pipe, part).to("cpu")
        if self.device == "cuda":
            torch.cuda.empty_cache()
        if self._control is None:
            self._control = control.load(POSE, self.device, self.dtype)
        parts = self.pipe.components
        pipe = ZImageControlNetPipeline(
            scheduler=parts["scheduler"], vae=parts["vae"], text_encoder=None, tokenizer=None,
            transformer=parts["transformer"], controlnet=self._control)
        pipe.set_progress_bar_config(disable=True)
        try:
            pipe.vae.to(self.device)
            if known is not None:
                mask = missing.convert("L").resize(known.size)
                hint, after_step = self._fill_hint(pipe, job, known, mask)
            else:
                drawn = self._latents(pipe, figure)
                empty = torch.zeros_like(drawn)
                hint = torch.cat([drawn, empty[:, :1], empty], dim=1).unsqueeze(2)
                after_step = None
            self._control.to(self.device)
            main = pipe.transformer
            spare = 1.3 * job.width * job.height / 1024**2 + 0.5
            count = swap.layers_to_swap(main.layers, swap.size(main), spare, self.device)
            self._note = f"{count} of {len(main.layers)} layers swapped" if count else ""
            blank = figure or Image.new("RGB", (job.width, job.height))
            with control.Hint(self._control, hint.to(self.dtype), pipe.vae), \
                    swap.Swap(main, main.layers, count, self.device):
                return self._run(pipe, job, steps, on_step, after_step, control_image=blank,
                                 controlnet_conditioning_scale=strength, output_type="latent")
        finally:
            self._note = ""
            self._control.to("cpu")
            pipe.transformer.to("cpu")
            pipe.vae.to("cpu")
            self._place(self.pipe)

    def _fill_hint(self, pipe, job: Job, known: Image.Image, mask: Image.Image):
        hole = torch.from_numpy(np.array(mask, dtype=np.float32))[None, None].to(self.device) / 255
        hole = (hole > 0.5).float()
        original = self._latents(pipe, known)
        grey = Image.composite(Image.new("RGB", known.size, (128, 128, 128)), known, mask.point(lambda v: 255 * (v > 127)))
        seen = self._latents(pipe, grey)
        small = torch.nn.functional.interpolate(hole, size=original.shape[-2:], mode="area").to(original)
        hint = torch.cat([torch.zeros_like(original), (small < 0.5).to(original), seen], dim=1).unsqueeze(2)
        noise = torch.randn(original.shape, generator=torch.Generator(self.device).manual_seed(job.seed),
                            device=self.device, dtype=torch.float32)

        def after_step(index, latents):
            # Keep the known part true to the original at every step, so the new part has to fit to it.
            sigma = float(pipe.scheduler.sigmas[index + 1])
            kept = (1 - sigma) * original.float() + sigma * noise
            return (latents * small.float() + kept * (1 - small.float())).to(latents.dtype)

        return hint, after_step

    def extend(self, source: Path, job: Job, shape: tuple[int, int], place: str, on_step=None) -> tuple[Path, Job]:
        """Make the picture wider or taller by drawing more scene around it. The original stays as it was."""
        image = open_flat(source)
        width, height = shape
        scale = min(width / image.width, height / image.height)
        inner = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
        spare_x, spare_y = width - inner.width, height - inner.height
        if spare_x < 48 and spare_y < 48:
            raise ValueError("The image already has that shape. Pick another one.")
        slide = {"Start": 0.0, "Middle": 0.5, "End": 1.0}[place]
        x, y = round(spare_x * slide), round(spare_y * slide)
        canvas = Image.new("RGB", shape)
        canvas.paste(inner, (x, y))
        # Redraw a thin strip of the original too, so the new part grows out of it without a seam.
        lap = 24
        keep = Image.new("L", shape, 0)
        box = [x + lap * (x > 0), y + lap * (y > 0),
               x + inner.width - lap * (x + inner.width < width), y + inner.height - lap * (y + inner.height < height)]
        keep.paste(255, box)
        job = replace(job, width=width, height=height, mode="Fast", steps=max(job.steps if job.mode == "Fast" else 0, 12))
        drawn = self._controlled(job, job.steps, 0.9, on_step, known=canvas, missing=ImageOps.invert(keep))
        soft = keep.filter(ImageFilter.GaussianBlur(lap / 2.5))
        soft = Image.composite(soft, Image.new("L", shape, 0), _inside(shape, (x, y), inner.size))
        return save(Image.composite(canvas, drawn, soft), job, tag="extended"), job

    def cut_out(self, source: Path, job: Job) -> tuple[Path, Job]:
        import cutout

        return save(cutout.cut_out(open_flat(source), CUTOUT), job, tag="cutout"), job

    def vary(self, source: Path, job: Job, strength: float, on_step=None) -> tuple[Path, Job]:
        """Make a new image that starts from one of our own instead of from nothing."""
        job = self._ready(job)
        return save(self._redraw(source, job, strength, on_step), job, tag="from-image"), job

    def refine(self, source: Path, job: Job, on_step=None, strength=0.35) -> tuple[Path, Job]:
        """Enlarge one of our own images a little and redraw its fine detail."""
        job = self._ready(job, keep_size=True)
        scale = min(1.5, (REFINED / (job.width * job.height)) ** 0.5)
        if scale < 1.1:
            raise ValueError("This image is already too big to refine. Refine the original first, then enlarge it.")
        width, height = (round(side * scale / 16) * 16 for side in (job.width, job.height))
        bigger = replace(job, width=width, height=height)
        return save(self._redraw(source, bigger, strength, on_step, least=6), bigger, tag="refined"), bigger

    def enlarge(self, source: Path, job: Job, scale: int, on_step=None) -> tuple[Path, Job]:
        """Make it bigger and crisper without changing the picture."""
        import upscale

        if job.width * job.height * scale**2 > 70_000_000:
            raise ValueError(f"{job.width * scale} × {job.height * scale} is too big. Pick 2× or a smaller image.")
        if self._upscaler is None:
            self._upscaler = upscale.load(UPSCALER)

        def tile_done(done, total):
            if self._stop.is_set():
                raise Cancelled
            if on_step:
                on_step(done, total)

        started = time.perf_counter()
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        try:
            with Image.open(source) as opened:
                image = upscale.enlarge(self._upscaler, opened, scale, self.device, self.dtype, tile_done)
                if "A" in opened.getbands():  # a cut-out stays cut out
                    image.putalpha(opened.getchannel("A").resize(image.size, Image.LANCZOS))
        finally:
            if self.device == "cuda":
                torch.cuda.empty_cache()
        bigger = replace(job, width=image.width, height=image.height)
        self._report(bigger, scale, time.perf_counter() - started, what=f"Enlarged {scale}x")
        return save(image, bigger, tag=f"{scale}x"), bigger

    def edit(self, source: Path, job: Job, mask: Image.Image, strength: float, on_step=None) -> tuple[Path, Job]:
        """Redraw only the painted area. Everything else stays exactly as it was."""
        job = self._ready(job, keep_size=True)
        original = ImageOps.fit(open_flat(source), (job.width, job.height), Image.LANCZOS)
        painted = mask.convert("L").resize(original.size).point(lambda value: 255 if value > 8 else 0)
        if not painted.getbbox():
            raise ValueError("Paint over the part you want to change first.")
        # A slightly wider area with a soft edge hides the seam.
        wider = painted.filter(ImageFilter.MaxFilter(13))
        drawn = self._redraw(source, job, strength, on_step, mask=wider)
        result = Image.composite(drawn, original, wider.filter(ImageFilter.GaussianBlur(4)))
        return save(result, job, tag="edited"), job

    def sharpen(self, source: Path, job: Job, mask: Image.Image, strength: float, on_step=None, detail="") -> tuple[Path, Job]:
        """Zoom in on the painted area, redraw it at full size, and put it back."""
        job = self._ready(job, keep_size=True)
        original = ImageOps.fit(open_flat(source), (job.width, job.height), Image.LANCZOS)
        painted = mask.convert("L").resize(original.size).point(lambda value: 255 if value > 8 else 0)
        box = painted.getbbox()
        if not box:
            raise ValueError("Paint over the part you want to sharpen first.")
        left, top, right, bottom = box
        # A square with some surroundings, so the new detail matches the rest of the picture.
        side = min(max(int(max(right - left, bottom - top) * 1.5), 256), job.width, job.height)
        x = min(max((left + right - side) // 2, 0), job.width - side)
        y = min(max((top + bottom - side) // 2, 0), job.height - side)
        if right - left > side or bottom - top > side or side > 900:
            raise ValueError("That area is too big to sharpen. Paint just the face or one hand.")
        region = (x, y, x + side, y + side)
        close = replace(job, prompt=detail or job.prompt, width=1024, height=1024)
        wider = painted.filter(ImageFilter.MaxFilter(13))
        drawn = self._redraw(original.crop(region), close, strength, on_step, mask=wider.crop(region).resize((1024, 1024)))
        result = original.copy()
        result.paste(drawn.resize((side, side), Image.LANCZOS), (x, y),
                     wider.filter(ImageFilter.GaussianBlur(5)).crop(region))
        return save(result, job, tag="sharpened"), job

    def _redraw(self, source: Path | Image.Image, job: Job, strength: float, on_step, mask=None, least=8) -> Image.Image:
        from diffusers import (StableDiffusionImg2ImgPipeline, StableDiffusionInpaintPipeline,
                               StableDiffusionXLImg2ImgPipeline, StableDiffusionXLInpaintPipeline,
                               ZImageImg2ImgPipeline, ZImageInpaintPipeline)

        wanted = (job.width, job.height)
        job = self._ready(job)  # SD 1.5 draws smaller; the result is brought back to the size asked for
        sdxl = mode_of(job.mode).checkpoint
        if sdxl and mode_of(job.mode).steps <= 12:
            least = 4  # a few-step model only needs a few
        size = (job.width, job.height)
        if isinstance(source, Image.Image):
            image = ImageOps.fit(source, size, Image.LANCZOS)
        else:
            image = ImageOps.fit(open_flat(source), size, Image.LANCZOS)
        # Only `strength` of the steps actually run; make sure that is at least `least`.
        steps = max(job.steps, round(least / strength))
        extra = {"image": image, "strength": strength}
        if mask is not None:
            extra["mask_image"] = mask.resize(size) if mask.size != size else mask
        if sdxl:
            if mode_of(job.mode).kind == "sdxl":
                kind = StableDiffusionXLImg2ImgPipeline if mask is None else StableDiffusionXLInpaintPipeline
            else:
                kind = StableDiffusionImg2ImgPipeline if mask is None else StableDiffusionInpaintPipeline
            pipe = kind.from_pipe(self.pipe)
        else:
            pipe = (ZImageImg2ImgPipeline if mask is None else ZImageInpaintPipeline)(**self.pipe.components)
        self._place(pipe)
        try:
            drawn = self._run(pipe, job, steps, on_step, **extra)
            return drawn if drawn.size == wanted else drawn.resize(wanted, Image.LANCZOS)
        finally:
            pipe.remove_all_hooks()
            self._place(self.pipe)


def sampler(name: str, config):
    """Turn a sampler name, as other apps call it, into its scheduler."""
    from diffusers import (DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler, EulerDiscreteScheduler,
                           LCMScheduler)

    if name == "LCM":
        return LCMScheduler.from_config(config)
    if name == "Euler a":
        return EulerAncestralDiscreteScheduler.from_config(config)
    if name == "Euler":
        return EulerDiscreteScheduler.from_config(config)
    if name == "DPM++ 2M SDE Karras":
        return DPMSolverMultistepScheduler.from_config(config, algorithm_type="sde-dpmsolver++", use_karras_sigmas=True)
    return DPMSolverMultistepScheduler.from_config(config, use_karras_sigmas=True)  # DPM++ 2M Karras


def word_parts(tokenizer, text: str, size: int = 75) -> list[str]:
    """Split a description into parts of at most `size` word-pieces, breaking at commas where it can."""
    def count(piece):
        return len(tokenizer(piece, add_special_tokens=False).input_ids)

    pieces = []
    for piece in (p.strip() for p in re.split(r"(?<=[,.;:!?])\s+", text or "")):
        if not piece:
            continue
        if count(piece) <= size:
            pieces.append(piece)
            continue
        words, line = piece.split(), []
        for word in words:  # a very long phrase with no commas: break it between words
            if line and count(" ".join(line + [word])) > size:
                pieces.append(" ".join(line))
                line = []
            line.append(word)
        if line:
            pieces.append(" ".join(line))
    parts, current = [], []
    for piece in pieces:
        if current and count(" ".join(current + [piece])) > size:
            parts.append(" ".join(current))
            current = []
        current.append(piece)
    if current:
        parts.append(" ".join(current))
    return parts or [""]


def open_flat(source: Path) -> Image.Image:
    """An image without transparency. A cut-out gets a plain light background."""
    with Image.open(source) as opened:
        if "A" not in opened.getbands():
            return opened.convert("RGB")
        flat = Image.new("RGB", opened.size, (235, 235, 235))
        flat.paste(opened.convert("RGB"), mask=opened.getchannel("A"))
        return flat


def _inside(shape, corner, size) -> Image.Image:
    area = Image.new("L", shape, 0)
    area.paste(255, (*corner, corner[0] + size[0], corner[1] + size[1]))
    return area


def add_photo(source: str) -> tuple[Path, Job]:
    """Bring in a photo to start from. It is marked as uploaded for good."""
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    scale = min(1, (1_400_000 / (image.width * image.height)) ** 0.5)
    width, height = (max(256, round(side * scale / 16) * 16) for side in image.size)
    job = Job("Uploaded photo", "Fast", "", width, height, MODES["Fast"].steps, 0.0, uploaded=True)
    return save(ImageOps.fit(image, (width, height), Image.LANCZOS), job), job


def recent(adult: bool, limit: int = 24, only: set[str] | None = None, words: str = "", who: str = "",
           days: int = 0) -> list[tuple[str, Job]]:
    """The newest images this app has made, newest first.

    `only` limits it to these file names, `words` must all be in the description or file name, `who` is a
    character, and `days` is how far back to look.
    """
    folder = store.adult_folder() if adult else store.images_folder() / "General"
    files = [(path.stat().st_mtime, path) for path in folder.rglob("*.png") if only is None or path.name in only]
    if days:
        files = [item for item in files if item[0] > time.time() - days * 86400]
    files = [path for _, path in sorted(files, reverse=True)]
    wanted = words.lower().split()
    known = {field.name for field in fields(Job)}
    found = []
    for path in files:
        try:
            with Image.open(path) as opened:
                details = json.loads(opened.info["Parameters"])
            job = Job(**{k: v for k, v in details.items() if k in known})
            text = f"{path.name} {job.prompt} {job.typed} {job.who} {job.style} {job.pose} {job.view} {job.seed}".lower()
            if (who and job.who != who) or not all(word in text for word in wanted):
                continue
            found.append((str(path), job))
        except (OSError, KeyError, ValueError, TypeError):
            continue  # not one of ours
        if len(found) == limit:
            break
    return found


for _name in ("generate", "extend", "cut_out", "vary", "refine", "enlarge", "edit", "sharpen"):
    setattr(Engine, _name, _timed(getattr(Engine, _name)))


def save(image: Image.Image, job: Job, tag: str = "") -> Path:
    if not job.adult:
        covered.check(image)
    folder = store.adult_folder() if job.adult else store.images_folder() / "General"
    folder.mkdir(parents=True, exist_ok=True)
    words = store.file_words(plain(job.prompt)) or "image"
    name = "_".join(filter(None, [time.strftime("%Y-%m-%d %H%M%S"), words, str(job.seed), tag]))
    path = store.unused(folder / f"{name}.png")
    info = PngInfo()
    original = job.uploaded and not job.lineage and job.prompt == "Uploaded photo"
    info.add_text("Software", "SinForge" if original else "SinForge (AI generated)")
    details = {**asdict(job), "seconds": round(time.perf_counter() - _started[0], 1),
               "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    info.add_text("Parameters", json.dumps(details))
    image.save(path, pnginfo=info)
    return path
