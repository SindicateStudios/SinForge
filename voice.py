"""The Voice tab's side of things: setting up the voice maker's own Python, running it, saving the results."""
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import store

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv-voice"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
MARK = VENV / "sinforge-ready.txt"
UV = ROOT / "tools" / ("uv.exe" if os.name == "nt" else "uv")
SAVED = ROOT / "voices"
PACKAGES = ["torch", "torchaudio", "qwen-tts==0.1.1", "soundfile", "hf_xet"]  # hf_xet: much faster downloads

SPEAKERS = {  # name shown -> Qwen3-TTS speaker
    "Ryan: dynamic male, English": "Ryan",
    "Aiden: sunny American male, English": "Aiden",
    "Ono Anna: playful female, Japanese": "Ono_Anna",
    "Sohee: warm female, Korean": "Sohee",
    "Serena: warm, gentle female, Chinese": "Serena",
    "Vivian: bright, slightly edgy female, Chinese": "Vivian",
    "Uncle Fu: low, mellow male, Chinese": "Uncle_Fu",
    "Dylan: clear young male, Beijing Chinese": "Dylan",
    "Eric: lively, husky male, Sichuan Chinese": "Eric",
}
LANGUAGES = ["Auto", "English", "Japanese", "Chinese", "Korean", "German", "French", "Russian", "Portuguese",
             "Spanish", "Italian"]
KINDS = ["Ready-made voice", "Describe a voice", "Copy a voice from a clip", "My saved voices"]


def ready() -> bool:
    """Set up, and with the libraries this version wants. If the list has grown, setup runs again, quickly."""
    return PYTHON.is_file() and MARK.is_file() and MARK.read_text(encoding="utf-8") == " ".join(PACKAGES)


def folder() -> Path:
    """Next to General and Videos: ...\\SinForge\\Voice."""
    base = Path(store.settings().get("images") or (Path.home() / "Pictures" / "SinForge"))
    return base / "Voice"


# ---------- one-time setup ----------
def set_up():
    """Make the voice maker's own Python and install its libraries. Yields lines to show."""
    if not UV.is_file():
        raise FileNotFoundError("The installer tool (tools\\uv.exe) is missing. Run setup.bat once, then try again.")
    steps = [
        ([str(UV), "venv", "--python", "3.12", str(VENV)], "Setting up a separate Python for voices..."),
        ([str(UV), "pip", "install", "--python", str(PYTHON), "--torch-backend=auto", *PACKAGES],
         "Installing the voice libraries (about 3 GB)..."),
    ]
    if PYTHON.is_file():
        steps = steps[1:]
    for command, label in steps:
        yield label
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace",
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        tail = []
        for line in process.stdout:
            line = line.strip()
            if line:
                tail = (tail + [line])[-6:]
                if re.search(r"(Downloading|Prepared|Installed|Resolved)", line):
                    yield f"{label}\n\n`{line[:120]}`"
        if process.wait():
            raise RuntimeError("Setup stopped:\n\n" + "\n".join(tail[-4:]))
    yield "Checking the graphics card..."
    check = subprocess.run([str(PYTHON), "-c", "import torch, qwen_tts; print(torch.cuda.is_available())"],
                           capture_output=True, text=True, cwd=ROOT,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if check.returncode or "True" not in check.stdout:
        problem = (check.stderr or check.stdout).strip().splitlines()[-1:] or ["unknown problem"]
        raise RuntimeError(f"The voice libraries installed but can't run: {problem[0]}")
    MARK.write_text(" ".join(PACKAGES), encoding="utf-8")
    yield "Voice is set up. Each kind of voice downloads its model (about 4.5 GB) the first time you use it."


# ---------- the worker ----------
class Worker:
    def __init__(self):
        self.process = None
        self.lines = None
        self.lock = threading.Lock()
        self.halted = False  # Stop was pressed, or an image job needed the graphics card

    def _start(self):
        if self.process and self.process.poll() is None:
            return
        python = str(PYTHON) if ready() else sys.executable  # tests run it in SinForge's own Python
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        env.pop("HF_HUB_OFFLINE", None)  # it downloads its models the first time
        self.process = subprocess.Popen([python, str(ROOT / "voice_worker.py")], cwd=ROOT, env=env, text=True,
                                        encoding="utf-8", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=open(ROOT / "voice.log", "a", encoding="utf-8"),
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.lines = queue.Queue()
        threading.Thread(target=self._read, args=(self.process, self.lines), daemon=True).start()
        first = self.lines.get(timeout=300)
        if not first or "ready" not in first:
            raise RuntimeError("The voice maker didn't start. See voice.log in the SinForge folder.")

    @staticmethod
    def _read(process, lines):
        for line in process.stdout:
            try:
                lines.put(json.loads(line))
            except json.JSONDecodeError:
                pass
        lines.put(None)

    def run(self, job: dict):
        """Send a job; yields its messages until it is done."""
        with self.lock:
            self.halted = False
            self._start()
            self.process.stdin.write(json.dumps(job) + "\n")
            self.process.stdin.flush()
            while True:
                message = self.lines.get()
                if message is None:
                    self.process = None
                    if self.halted:
                        raise RuntimeError("Stopped.")
                    raise RuntimeError("The voice maker stopped. If it ran out of graphics memory, close other "
                                       "apps and try again. Details are in voice.log.")
                yield message
                if "done" in message or "error" in message:
                    return

    def stop(self):
        """End it, which also frees all the graphics memory it used."""
        self.halted = True
        process, self.process = self.process, None
        if process and process.poll() is None:
            process.kill()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass

    @property
    def running(self) -> bool:
        return bool(self.process and self.process.poll() is None)


worker = Worker()


# ---------- finishing and saving ----------
def name_for(script: str) -> str:
    words = re.sub(r"[^\w\s-]", "", " ".join(script.split()[:6])).strip().lower().replace(" ", "-")[:40] or "voice"
    return f"{datetime.now():%Y-%m-%d %H%M%S}_{words}"


def finish(wav: Path, speed: float) -> tuple[Path, Path]:
    """Apply the speed and add an MP3 next to the WAV."""
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if abs(speed - 1.0) > 0.01:
        faster = wav.with_name(wav.stem + "_speed.wav")
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(wav), "-filter:a", f"atempo={speed:.2f}",
                        str(faster)], check=True, creationflags=flags)
        faster.replace(wav)
    mp3 = wav.with_suffix(".mp3")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(wav), "-codec:a", "libmp3lame", "-b:a", "192k",
                    str(mp3)], check=True, creationflags=flags)
    return wav, mp3


def saved_names() -> list[str]:
    return sorted(path.stem for path in SAVED.glob("*.json")) if SAVED.is_dir() else []


def save_voice(name: str, clip: str, words: str) -> str:
    name = re.sub(r'[<>:"/\\|?*]+', "", (name or "").strip())[:40]
    if not name:
        raise ValueError("Give the voice a name first.")
    SAVED.mkdir(exist_ok=True)
    shutil.copyfile(clip, SAVED / f"{name}.wav")
    (SAVED / f"{name}.json").write_text(json.dumps({"words": words or "", "saved": time.time()}), encoding="utf-8")
    return name


def saved_voice(name: str) -> tuple[str, str]:
    data = json.loads((SAVED / f"{name}.json").read_text(encoding="utf-8"))
    return str(SAVED / f"{name}.wav"), data.get("words", "")


def delete_voice(name: str):
    for suffix in (".wav", ".json"):
        path = SAVED / f"{name}{suffix}"
        if path.exists():
            store.recycle([path])  # to the Recycle Bin, so a mistake can be undone
