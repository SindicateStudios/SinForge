"""Extra models: any SDXL or SD 1.5 checkpoint (realistic, anime, Illustrious, Pony...) in models\\sdxl.

Three come ready to download. The "DMD2" ones are the normal checkpoint with the DMD2 speed-up merged
in when it loads, which is what lets them make an image in 8 steps.
"""
import json
import os
import re
import shutil
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import store

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "models" / "sdxl"
BASE = FOLDER / "_base"  # SDXL's settings and word lists; the weights come from each checkpoint
SPEED = FOLDER / "_speed" / "dmd2_sdxl_4step_lora_fp16.safetensors"
BASE_SOURCE = "stabilityai/stable-diffusion-xl-base-1.0"
BASE_FILES = ["model_index.json", "scheduler/*.json", "text_encoder/config.json", "text_encoder_2/config.json",
              "tokenizer/*", "tokenizer_2/*", "unet/config.json", "vae/config.json"]
SPEED_SOURCE = ("tianweiy/DMD2", SPEED.name)
BASE15 = FOLDER / "_base15"  # the same for SD 1.5, plus its image decoder for checkpoints that leave it out
BASE15_SOURCE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
BASE15_FILES = ["model_index.json", "scheduler/*.json", "text_encoder/config.json", "tokenizer/*", "unet/config.json",
                "vae/config.json", "vae/diffusion_pytorch_model.safetensors", "feature_extractor/*.json"]

SAMPLERS = ["LCM", "Euler a", "Euler", "DPM++ 2M Karras", "DPM++ 2M SDE Karras"]
FAST_WORDS = ("dmd2", "lightning", "hyper", "turbo", "lcm")  # in a file name: a few-step model


@dataclass(frozen=True)
class Offer:
    name: str
    file: str
    url: str
    size_gb: float
    page: str
    speed_up: bool = True
    kind: str = "sdxl"
    adult_ok: bool = True  # False: refused in 18+ mode
    settings: tuple = ()


OFFERS = [
    Offer("CyberRealistic v10 DMD2 (realistic)", "CyberRealisticXLPlay_V10.0_FP16.safetensors",
          # The creator's own copy: CivitAI asks for a login for this one
          "https://huggingface.co/cyberdelia/CyberRealisticXL/resolve/main/CyberRealisticXLPlay_V10.0_FP16.safetensors",
          6.9, "https://civitai.com/models/312530"),
    Offer("Illustrious v16 DMD2 (anime)", "waiIllustriousSDXL_v160.safetensors",
          "https://civitai.com/api/download/models/2514310", 6.9, "https://civitai.com/models/827184"),
    # Its whole style is very young-looking, so it is only for images with 18+ mode off. Not a setting.
    Offer("CuteYukiMix (cute anime, not for 18+)", "Cuteyukimix-kemiaomiao.safetensors",
          "https://civitai.com/api/download/models/265102", 2.2, "https://civitai.com/models/28169",
          speed_up=False, kind="sd15", adult_ok=False,
          settings=(("steps", 28), ("guidance", 7.0), ("sampler", "DPM++ 2M Karras"), ("clip_skip", 1))),
]
FAST = {"steps": 8, "guidance": 1.0, "sampler": "LCM"}
NORMAL = {"steps": 30, "guidance": 5.0, "sampler": "DPM++ 2M Karras"}
NORMAL15 = {"steps": 28, "guidance": 7.0, "sampler": "DPM++ 2M Karras", "clip_skip": 1}


@dataclass(frozen=True)
class Checkpoint:
    name: str
    file: Path
    steps: int
    guidance: float
    sampler: str
    speed_up: bool  # merge in DMD2 when loading
    kind: str = "sdxl"  # or "sd15"
    adult_ok: bool = True
    clip_skip: int = 0  # 1 = what other apps call Clip skip 2


def kind_of(path: Path) -> str:
    """SDXL or SD 1.5, from the names inside the file. Only the file's short header is read."""
    if path.is_dir():
        return "sdxl" if (path / "text_encoder_2").is_dir() else "sd15"
    from safetensors import safe_open

    try:
        with safe_open(str(path), "pt") as file:
            names = list(file.keys())
    except Exception:
        return ""
    if any(name.startswith("conditioner.embedders.1") for name in names):
        return "sdxl"
    if any(name.startswith("cond_stage_model.") for name in names):
        return "sd15"
    return ""  # a LoRA, an SD3/Flux model or something else SinForge can't use


def has_decoder(path: Path) -> bool:
    if path.is_dir():
        return (path / "vae").is_dir()
    from safetensors import safe_open

    with safe_open(str(path), "pt") as file:
        return any(name.startswith("first_stage_model.decoder.") for name in file.keys())


def _settings_file(path: Path) -> Path:
    return path.with_suffix(".sinforge.json")


def found() -> list[Checkpoint]:
    """Every SDXL checkpoint that is downloaded and ready."""
    if not FOLDER.is_dir():
        return []
    offers = {offer.file.lower(): offer for offer in OFFERS}
    ready = {"sdxl": (BASE / "unet" / "config.json").is_file(), "sd15": (BASE15 / "unet" / "config.json").is_file()}
    candidates = [*FOLDER.glob("*.safetensors"),
                  *(folder for folder in FOLDER.iterdir() if (folder / "model_index.json").is_file()
                    and not folder.name.startswith("_"))]
    models = []
    for path in sorted(candidates, key=lambda p: p.name.lower()):
        offer = offers.get(path.name.lower())
        kind = offer.kind if offer else kind_of(path)
        if not kind or not ready[kind] or (offer and offer.speed_up and not SPEED.is_file()):
            continue  # not a checkpoint it can use, or its helper files aren't downloaded yet
        fast = bool(offer and offer.speed_up) or any(word in path.stem.lower() for word in FAST_WORDS)
        details = {**(FAST if fast else NORMAL15 if kind == "sd15" else NORMAL), **dict(offer.settings if offer else ()),
                   "name": offer.name if offer else _nice(path.stem)}
        details.update(store._read(_settings_file(path)))  # someone's own settings for this model
        models.append(Checkpoint(
            str(details["name"]), path, int(details["steps"]), float(details["guidance"]), str(details["sampler"]),
            bool(offer and offer.speed_up), kind, offer.adult_ok if offer else True, int(details.get("clip_skip", 0))))
    return models


def _nice(stem: str) -> str:
    return re.sub(r"[_]+", " ", stem).strip() or stem


def save_sampler(model: Checkpoint, sampler: str):
    path = _settings_file(model.file)
    store._write(path, {**store._read(path), "sampler": sampler})


# ---------- merging in the DMD2 speed-up ----------
def merge_speed_up(pipe, path: Path = SPEED, scale: float = 1.0) -> int:
    """Add the speed-up straight into the model's own weights. Returns how many layers it changed."""
    import torch
    from diffusers import StableDiffusionXLPipeline
    from diffusers.utils.state_dict_utils import convert_unet_state_dict_to_peft

    weights, alphas = StableDiffusionXLPipeline.lora_state_dict(str(path), unet_config=pipe.unet.config)
    weights = {key[5:]: value for key, value in weights.items() if key.startswith("unet.")} or weights
    weights = convert_unet_state_dict_to_peft(weights)
    named = {}  # layer -> alpha. Their names can be in an older layout, so they go through the same renaming.
    for key, value in (alphas or {}).items():
        key = key.removeprefix("unet.").removesuffix(".alpha")
        if key.endswith("down.weight"):
            key = next(iter(convert_unet_state_dict_to_peft({key: None}))).removesuffix(".lora_A.weight")
        named[key] = float(value)
    return merge(pipe.unet, weights, named, scale)


def merge(unet, weights: dict, alphas: dict, scale: float = 1.0) -> int:
    import torch

    layers = dict(unet.named_modules())
    changed, missing = 0, []
    for key, down in weights.items():
        if not key.endswith(".lora_A.weight"):
            continue
        name = key[: -len(".lora_A.weight")]
        up = weights.get(f"{name}.lora_B.weight")
        layer = layers.get(name)
        if up is None or layer is None or not hasattr(layer, "weight"):
            missing.append(name)
            continue
        rank = down.shape[0]
        alpha = alphas.get(name)
        factor = scale * (alpha / rank if alpha else 1.0)
        with torch.no_grad():
            target = layer.weight
            if down.dim() == 4:  # a convolution
                if down.shape[2:] == (1, 1):
                    delta = (up.float().flatten(1) @ down.float().flatten(1)).reshape(target.shape)
                else:
                    delta = torch.nn.functional.conv2d(down.float().permute(1, 0, 2, 3), up.float()).permute(1, 0, 2, 3)
            else:
                delta = up.float() @ down.float()
            target.copy_((target.float() + factor * delta.reshape(target.shape)).to(target.dtype))
        changed += 1
    if not changed:
        raise ValueError("The speed-up file doesn't fit this model.")
    if missing:
        print(f"Speed-up: {len(missing)} layers didn't match, for example {missing[0]}", flush=True)
    return changed


# ---------- downloading ----------
def _contexts():
    import download_models

    return list(download_models._contexts())


class LoginNeeded(Exception):
    pass


def civitai_link(text: str) -> str:
    """A CivitAI page or download link -> its download link. Other links are used as they are."""
    text = text.strip()
    version = re.search(r"modelVersionId=(\d+)", text) or re.search(r"/api/download/models/(\d+)", text)
    if version:
        return f"https://civitai.com/api/download/models/{version.group(1)}"
    model = re.search(r"civitai\.(?:com|red)/models/(\d+)", text)
    if model:
        return f"https://civitai.com/api/v1/models/{model.group(1)}"  # looked up for its newest version
    if re.fullmatch(r"\d+", text):
        return f"https://civitai.com/api/download/models/{text}"
    if text.startswith("https://"):
        return text
    raise ValueError("Paste a CivitAI link, or a direct link to a .safetensors file.")


def _open(url: str, start: int = 0):
    token = store.settings().get("civitai_key", "").strip()
    if token and "civitai." in urllib.parse.urlparse(url).netloc:
        url += ("&" if "?" in url else "?") + "token=" + urllib.parse.quote(token)  # a header gets lost on redirect
    headers = {"User-Agent": "SinForge"}
    if start:
        headers["Range"] = f"bytes={start}-"
    problem = None
    for context in _contexts():
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60, context=context)
        except urllib.error.HTTPError as error:
            if error.code in (401, 403):
                raise LoginNeeded("CivitAI wants you logged in for this model. Paste your CivitAI API key in "
                                  "Get more models (civitai.com → your picture → Settings → API Keys), then try again.")
            raise
        except urllib.error.URLError as error:
            if not isinstance(error.reason, ssl.SSLError):
                raise
            problem = error
    raise OSError(f"The connection's security certificate wasn't accepted ({problem.reason}).")


def _newest_version(url: str) -> str:
    with _open(url) as page:
        data = json.load(page)
    base = data["modelVersions"][0].get("baseModel", "")
    if not any(word in base for word in ("SDXL", "Illustrious", "Pony", "NoobAI", "SD 1.5")):
        raise ValueError(f"That's a {base or 'different kind of'} model. SinForge can only use SDXL, Illustrious, "
                         "Pony, NoobAI and SD 1.5 checkpoints.")
    if data.get("type") not in (None, "Checkpoint"):
        raise ValueError(f"That's a {data['type']}, not a checkpoint. SinForge only takes checkpoints.")
    return f"https://civitai.com/api/download/models/{data['modelVersions'][0]['id']}"


def download(url: str, name: str = "", on_progress=None, stop=None) -> Path:
    """Fetch a checkpoint into the models folder. Picks up where it left off if it was interrupted."""
    if "/api/v1/models/" in url:
        url = _newest_version(url)
    FOLDER.mkdir(parents=True, exist_ok=True)
    if name and (FOLDER / name).is_file():
        return FOLDER / name
    draft = FOLDER / ((name or re.sub(r"\W+", "_", url)[-60:]) + ".part")
    start = draft.stat().st_size if draft.exists() else 0
    page = _open(url, start)
    with page:
        if not name:  # the server says what the file is called
            match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)', page.headers.get("Content-Disposition", ""))
            name = Path(urllib.parse.unquote(match.group(1)) if match else "model.safetensors").name
            if (FOLDER / name).is_file():
                return FOLDER / name
        if not name.lower().endswith(".safetensors"):
            raise ValueError(f"{name} isn't a .safetensors checkpoint, so SinForge won't use it.")
        if page.status != 206:
            start = 0  # the server started again from the beginning
        total = start + int(page.headers.get("Content-Length") or 0)
        done, last = start, 0.0
        with draft.open("ab" if start else "wb") as file:
            while chunk := page.read(4 << 20):
                if stop and stop():
                    raise InterruptedError("Stopped. Click the button again to carry on from where it stopped.")
                file.write(chunk)
                done += len(chunk)
                if on_progress and time.monotonic() - last > 0.5:
                    last = time.monotonic()
                    on_progress(done, total)
    if done < 100_000_000:
        draft.unlink(missing_ok=True)
        raise ValueError("That isn't a full model file. Check the link.")
    final = FOLDER / name
    draft.replace(final)
    return final


@contextmanager
def _online():
    """The app keeps Hugging Face offline, so nothing is looked up while making images. Downloads need it on."""
    from huggingface_hub import constants

    before, setting = constants.HF_HUB_OFFLINE, os.environ.get("HF_HUB_OFFLINE")
    constants.HF_HUB_OFFLINE = False
    os.environ["HF_HUB_OFFLINE"] = "0"
    try:
        yield
    finally:
        constants.HF_HUB_OFFLINE = before
        if setting is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = setting


def get_helpers(on_note=None, kind: str = "sdxl", speed_up: bool = True):
    with _online():
        _get_helpers(on_note, kind, speed_up)


def _get_helpers(on_note, kind, speed_up):
    """SDXL's settings files (a few MB) and the DMD2 speed-up (394 MB), from Hugging Face. For SD 1.5
    (`kind` "sd15"), its settings files and image decoder (335 MB)."""
    from huggingface_hub import hf_hub_download, snapshot_download

    if kind == "sd15":
        if not (BASE15 / "vae" / "diffusion_pytorch_model.safetensors").is_file():
            if on_note:
                on_note("Getting SD 1.5's settings files and image decoder (335 MB)...")
            snapshot_download(BASE15_SOURCE, local_dir=BASE15, allow_patterns=BASE15_FILES)
        return
    if not (BASE / "unet" / "config.json").is_file():
        if on_note:
            on_note("Getting SDXL's settings files...")
        snapshot_download(BASE_SOURCE, local_dir=BASE, allow_patterns=BASE_FILES)
    if speed_up and not SPEED.is_file():
        if on_note:
            on_note("Getting the DMD2 speed-up (394 MB)...")
        hf_hub_download(*SPEED_SOURCE, local_dir=SPEED.parent)


def free_space_gb() -> float:
    FOLDER.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(FOLDER).free / 1e9
