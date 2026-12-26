"""Downloads the models that suit this graphics card (40 to 55 GB). Safe to run again: it resumes and skips
finished files. After moving to a bigger card, it gets the better versions and removes the ones they replace."""
import hashlib
import shutil
import ssl
import sys
import urllib.error
import urllib.request

from huggingface_hub import hf_hub_download, snapshot_download

import card
from engine import CUTOUT, LEVEL, MODELS, MODES, POSE, SHARED, UPSCALER, VIDEO

# See card.py: Q5_K_M leaves working room on an 8 GB card, Q8_0 is close to full quality, and cards with
# 20 GB or more get the models as they were released.
QUALITY = LEVEL.images

TURBO = "Tongyi-MAI/Z-Image-Turbo"
SOURCES = {
    "Accurate": ("Tongyi-MAI/Z-Image", "jayn7/Z-Image-GGUF", f"z_image-{QUALITY}.gguf"),
    "Fast": (TURBO, "jayn7/Z-Image-Turbo-GGUF", f"z_image_turbo-{QUALITY}.gguf"),
}
if QUALITY == card.FULL:
    SOURCES["Accurate"] = ("Tongyi-MAI/Z-Image", None, None)  # already the right size as released
    # The same model as the original, saved at the precision the card works in, for half the download.
    SOURCES["Fast"] = (TURBO, "Comfy-Org/z_image_turbo", "split_files/diffusion_models/z_image_turbo_bf16.safetensors")


POSE_SOURCE = "alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1"
VIDEO_SOURCE = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
VIDEO_TURBO = ("hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF", f"Wan2_2-TI2V-5B-Turbo-{LEVEL.video}.gguf")

SMALL_FILES = [  # what it is, where it goes, where it comes from, its fingerprint
    ("Enlarging model (64 MB)", UPSCALER,
     "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
     "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"),
    ("Cut-out model (179 MB)", CUTOUT,
     "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
     "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a"),
]


from download_contexts import _ways as _contexts  # noqa: E402


def get_file(what, target, url, fingerprint):
    if target.is_file():
        return
    print(what, flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    draft = target.with_suffix(".part")
    problem = None
    for context in _contexts():
        try:
            with urllib.request.urlopen(url, timeout=60, context=context) as page, draft.open("wb") as file:
                shutil.copyfileobj(page, file)
            break
        except urllib.error.URLError as error:
            if not isinstance(error.reason, ssl.SSLError):
                raise
            problem = error
    else:
        sys.exit(f"{what} couldn't be downloaded: the connection's security certificate wasn't accepted "
                 f"({problem.reason}). Antivirus web scanning can cause this. Run setup again, and if it "
                 "happens again, pause the antivirus web protection for a few minutes while it runs.")
    if hashlib.sha256(draft.read_bytes()).hexdigest() != fingerprint:
        draft.unlink()
        sys.exit(f"{what} didn't download correctly. Run setup again.")
    draft.replace(target)


def remove_replaced(folder, keep):
    """Delete the versions that the new one replaces."""
    for old in folder.glob("*.gguf"):
        if old.name != keep:
            try:
                old.unlink()
            except OSError:  # SinForge is using it right now; it goes the next time this runs
                print(f"  {old.name} is in use. It will be removed the next time.")


def get_video():
    """About 18 GB to download. The text reader is then packed down, which leaves about 10 GB."""
    small = VIDEO / "text_encoder_4bit"
    hf_hub_download(*VIDEO_TURBO, local_dir=VIDEO)
    remove_replaced(VIDEO, VIDEO_TURBO[1])
    wanted = ["tokenizer/*", "vae/*", "scheduler/*", "transformer/config.json"]
    if not (small / "ready.txt").is_file():
        wanted.append("text_encoder/*")
    snapshot_download(VIDEO_SOURCE, local_dir=VIDEO, allow_patterns=wanted)
    if (small / "ready.txt").is_file() or LEVEL.full_reader:  # a big card runs it unpacked
        return
    print("Packing the video text reader...", flush=True)
    import torch
    from transformers import BitsAndBytesConfig, UMT5EncoderModel

    if not torch.cuda.is_available():
        return
    try:
        encoder = UMT5EncoderModel.from_pretrained(
            VIDEO / "text_encoder", dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16),
        )
        encoder.save_pretrained(small)
        del encoder
        torch.cuda.empty_cache()
        UMT5EncoderModel.from_pretrained(small, device_map={"": 0}, local_files_only=True)  # make sure it opens
    except Exception as problem:  # the full version still works, it only takes more space
        print(f"Kept the full-size text reader ({problem})")
        shutil.rmtree(small, ignore_errors=True)
        return
    (small / "ready.txt").write_text("ok")
    shutil.rmtree(VIDEO / "text_encoder")


def main():
    MODELS.mkdir(exist_ok=True)
    free = shutil.disk_usage(MODELS).free / 1e9
    images = {card.FULL: 25, "Q8_0": 15}.get(QUALITY, 11)
    needed = 5 + (0 if (SHARED / "vae").is_dir() else 9)
    needed += 0 if card.has_best(MODELS, LEVEL) else images
    needed += 0 if any(VIDEO.glob("*.gguf")) else 21
    print(f"Graphics card: {card.name()}, {card.memory_gb():.0f} GB. Getting the {LEVEL.name}.", flush=True)
    if free < needed:
        sys.exit(f"Only {free:.0f} GB free on this drive. The models need about {needed} GB.")

    print("1 of 5: text encoder and image decoder (8.2 GB)", flush=True)
    snapshot_download(
        TURBO,
        local_dir=SHARED,
        allow_patterns=["text_encoder/*", "tokenizer/*", "vae/*", "transformer/config.json"],
    )
    for number, (mode, (original, compressed, filename)) in enumerate(SOURCES.items(), 2):
        size = {card.FULL: 12.3, "Q8_0": 7.2}.get(QUALITY, 5.5)
        print(f"{number} of 5: {mode} model ({size} GB)", flush=True)
        folder = MODELS / MODES[mode].folder
        snapshot_download(original, local_dir=folder,
                          allow_patterns=["scheduler/*"] if compressed else ["scheduler/*", "transformer/*"])
        if compressed:
            hf_hub_download(compressed, filename, local_dir=folder)
        remove_replaced(folder, filename)
    print("4 of 5: pose, cut-out and enlarging models (2.3 GB)", flush=True)
    hf_hub_download(POSE_SOURCE, POSE.name, local_dir=POSE.parent)
    for details in SMALL_FILES:
        get_file(*details)
    print("5 of 5: video model (18 GB)", flush=True)
    get_video()
    print("All models are ready.")


if __name__ == "__main__":
    main()
