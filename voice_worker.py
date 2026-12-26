"""SinForge's voice maker. It runs in its own Python (.venv-voice) because the voice library needs an older
version of transformers than the image models do. SinForge starts it, sends one job per line as JSON, and reads
JSON lines back: {"note": ...}, {"progress": [done, total]}, then {"done": ...} or {"error": ...}.

Voices: Qwen3-TTS (Apache 2.0). Ready-made voices, a voice described in words, or a voice copied from a clip.
"""
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models" / "voice"
REPOS = {
    "preset": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "design": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    "clone": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
}
SIZES_GB = {"preset": 4.5, "design": 4.5, "clone": 4.5}
FAKE = os.environ.get("SINFORGE_FAKE_VOICE") == "1"  # for testing without the real models
GAP, PARAGRAPH_GAP = 0.3, 0.7  # seconds of quiet between parts


def say(message: dict):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def parts(script: str, size: int = 280) -> list[tuple[str, float]]:
    """Split a script into pieces the model reads well, at sentence ends. Each comes with the pause after it."""
    pieces = []
    for paragraph in [p.strip() for p in re.split(r"\n\s*\n", script.strip()) if p.strip()]:
        sentences = re.split(r"(?<=[.!?。！？])\s+", " ".join(paragraph.split()))
        current = ""
        for sentence in sentences:
            while len(sentence) > size:  # a very long sentence: break at a comma or a space
                cut = max(sentence.rfind(", ", 0, size), sentence.rfind(" ", 0, size))
                cut = cut if cut > size // 3 else size
                head, sentence = sentence[:cut].strip(" ,"), sentence[cut:].strip(" ,")
                if current:
                    pieces.append((current, GAP))
                    current = ""
                pieces.append((head, GAP))
            if current and len(current) + 1 + len(sentence) > size:
                pieces.append((current, GAP))
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            pieces.append((current, GAP))
        if pieces:
            pieces[-1] = (pieces[-1][0], PARAGRAPH_GAP)
    return pieces


class Voices:
    def __init__(self):
        self.kind = None
        self.model = None

    def folder(self, kind: str) -> Path:
        return MODELS / REPOS[kind].split("/")[-1]

    @staticmethod
    def borrow(folder: Path):
        """All the voice models use the same 0.7 GB sound decoder. Copy it from one that is already here. The
        download still checks its fingerprint, and fetches it if this model turns out to need another one."""
        import shutil

        for other in MODELS.glob("*/download-complete.txt"):
            for part in (Path("speech_tokenizer"), Path(".cache/huggingface/download/speech_tokenizer")):
                source, target = other.parent / part, folder / part
                if source.is_dir() and not target.exists():
                    shutil.copytree(source, target)
            return

    def load(self, kind: str):
        if self.kind == kind:
            return self.model
        self.model = None
        self.kind = None
        if FAKE:
            self.kind, self.model = kind, "fake"
            return self.model
        import torch

        torch.cuda.empty_cache()
        folder = self.folder(kind)
        complete = folder / "download-complete.txt"  # written last, so an interrupted download carries on
        if not complete.is_file():
            from fetching import fetch

            what = {"preset": "the ready-made voices", "design": "the voice designer", "clone": "the voice copier"}[kind]
            self.borrow(folder)
            fetch(REPOS[kind], folder, lambda text: say({"note": text}), what, SIZES_GB[kind])
        say({"note": "Loading the voice model..."})
        from qwen_tts import Qwen3TTSModel

        self.model = Qwen3TTSModel.from_pretrained(
            str(folder), device_map="cuda:0" if torch.cuda.is_available() else "cpu",
            dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32, attn_implementation="sdpa")
        self.kind = kind
        return self.model

    def speak(self, job: dict, text: str, reference=None):
        """One piece of speech: (samples, sample rate)."""
        import numpy as np

        language = job.get("language") or "Auto"
        if FAKE:
            rate = 24000
            seconds = max(0.5, len(text) / 15)
            t = np.linspace(0, seconds, int(rate * seconds), endpoint=False)
            return (0.1 * np.sin(2 * np.pi * 220 * t)).astype("float32"), rate
        if job["mode"] == "preset":
            model = self.load("preset")
            wavs, rate = model.generate_custom_voice(text=text, language=language, speaker=job["speaker"],
                                                     instruct=job.get("instruct") or None)
        elif job["mode"] == "design" and reference is None:
            model = self.load("design")
            wavs, rate = model.generate_voice_design(text=text, language=language, instruct=job["describe"])
        else:
            model = self.load("clone")
            wavs, rate = model.generate_voice_clone(text=text, language=language, voice_clone_prompt=reference)
        return np.asarray(wavs[0], dtype="float32"), rate

    def reference(self, audio, words: str):
        """A reusable copy of a voice, from a clip (a path, or samples and a rate)."""
        if FAKE:
            return "fake-reference"
        model = self.load("clone")
        return model.create_voice_clone_prompt(ref_audio=audio, ref_text=words or None,
                                               x_vector_only_mode=not words)


def run(job: dict, voices: Voices):
    import numpy as np
    import soundfile

    pieces = parts(job["text"])
    if not pieces:
        raise ValueError("Type or paste a script first.")
    voices.load({"preset": "preset", "design": "design"}.get(job["mode"], "clone"))  # may download it first
    started = time.monotonic()
    reference = None
    if job["mode"] in ("clone", "saved"):
        reference = voices.reference(job["clip"], job.get("clip_words", ""))
    audio, rate = [], 24000
    first = None
    for index, (text, pause) in enumerate(pieces):
        say({"progress": [index, len(pieces)]})
        samples, rate = voices.speak(job if job["mode"] != "saved" else {**job, "mode": "clone"}, text, reference)
        if job["mode"] == "design" and reference is None:
            # A described voice comes out a little different every time, so the rest of a long script copies
            # the voice from the first part. That keeps one voice from start to finish.
            first = (samples, rate)
            if len(pieces) > 1:
                reference = voices.reference(first, text)
        audio += [samples, np.zeros(int(rate * pause), dtype="float32")]
    say({"progress": [len(pieces), len(pieces)]})
    whole = np.concatenate(audio[:-1]) if len(audio) > 1 else audio[0]
    out = Path(job["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(out, whole, rate)
    result = {"done": str(out), "seconds": round(len(whole) / rate, 1), "took": round(time.monotonic() - started, 1)}
    if job["mode"] == "design" and first is not None and job.get("sample_out"):
        soundfile.write(job["sample_out"], first[0], first[1])  # kept so this voice can be saved and reused
        result["sample"] = job["sample_out"]
        result["sample_words"] = pieces[0][0]
    return result


def main():
    voices = Voices()
    say({"ready": True})
    for line in sys.stdin:
        if not line.strip():
            continue
        job = json.loads(line)
        if job.get("cmd") == "quit":
            break
        try:
            say(run(job, voices))
        except Exception as error:  # reported to SinForge, which shows it
            traceback.print_exc(file=sys.stderr)
            say({"error": f"{type(error).__name__}: {error}"})


if __name__ == "__main__":
    main()
