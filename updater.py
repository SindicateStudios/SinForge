"""Updates SinForge itself: only its own program files. Models, images, characters and settings are never touched.

An update is a small zip with the program files and a version.json: {"version", "notes", "files": {name: sha256}}.
The old files are kept in the "previous version" folder. New library versions are installed at the next start.
Uses only Python's standard library, because it also runs before anything else is loaded.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KEPT = ROOT / "previous version"
PENDING = ROOT / "update-libraries.txt"
ALLOWED = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_ -]*\.(py|txt|ico|onnx|bat)$")
WHILE_RUNNING = "start.bat"  # Windows reads it line by line as it runs, so it can't be swapped from here
LIMIT = 100_000_000


class BadUpdate(ValueError):
    pass


def number(version: str) -> tuple:
    return tuple(int(part) for part in re.findall(r"\d+", str(version))) or (0,)


def read(file) -> tuple[dict, dict]:
    """Check an update file completely before anything is changed. Returns (about, contents by name)."""
    try:
        with zipfile.ZipFile(file) as packed:
            if sum(item.file_size for item in packed.infolist()) > LIMIT:
                raise BadUpdate("That file is too big to be a SinForge update.")
            names = set(packed.namelist())
            if "version.json" not in names:
                raise BadUpdate("That isn't a SinForge update file.")
            about = json.loads(packed.read("version.json"))
            contents = {}
            for name, fingerprint in about["files"].items():
                if not ALLOWED.match(name) or name not in names:
                    raise BadUpdate(f"The update file isn't right ({name}). Nothing was changed.")
                data = packed.read(name)
                if hashlib.sha256(data).hexdigest() != fingerprint:
                    raise BadUpdate("The update file is damaged. Get it again. Nothing was changed.")
                if name.endswith(".py"):
                    compile(data, name, "exec")
                contents[name] = data
    except (zipfile.BadZipFile, KeyError, TypeError, AttributeError, SyntaxError, json.JSONDecodeError) as error:
        raise BadUpdate("That file isn't a working SinForge update. Nothing was changed.") from error
    if "app.py" not in contents or "engine.py" not in contents:
        raise BadUpdate("That isn't a SinForge update file.")
    return about, contents


def install(file, current: str, root: Path = ROOT) -> str:
    """Put an update in place. Returns its version. If anything fails partway, the old files go back."""
    about, contents = read(file)
    if number(about["version"]) <= number(current):
        raise BadUpdate(f"You already have SinForge {current}. That file is version {about['version']}.")
    kept = root / KEPT.name
    shutil.rmtree(kept, ignore_errors=True)
    kept.mkdir(exist_ok=True)
    old_libraries = _text(root / "requirements.txt")
    changed = []
    try:
        for name, data in contents.items():
            target = root / name
            if name == WHILE_RUNNING or (target.is_file() and target.read_bytes() == data):
                continue
            if target.is_file():
                shutil.copy2(target, kept / name)
            draft = root / f"{name}.new"
            draft.write_bytes(data)
            changed.append(name)
            os.replace(draft, target)
    except OSError as error:
        for name in changed:
            if (kept / name).is_file():
                shutil.copy2(kept / name, root / name)
            else:
                (root / name).unlink(missing_ok=True)
        raise BadUpdate(f"The update couldn't be put in place ({error}). The old version is still there.") from error
    if _text(root / "requirements.txt") != old_libraries:
        (root / PENDING.name).write_text("yes", encoding="utf-8")
    return str(about["version"])


def _text(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").split() if path.is_file() else []


def refresh_libraries():
    """At startup: if an update changed what SinForge needs, install that before anything is loaded."""
    if not PENDING.is_file():
        return
    uv = ROOT / "tools" / ("uv.exe" if os.name == "nt" else "uv")
    if not uv.is_file():
        raise SystemExit("The update needs new libraries. Run setup.bat once, then start SinForge again.")
    print("Finishing the update: getting the new libraries...", flush=True)
    done = subprocess.run([str(uv), "pip", "install", "--python", sys.executable, "--torch-backend=auto", "torch",
                           "-r", str(ROOT / "requirements.txt")], cwd=ROOT)
    if done.returncode:
        raise SystemExit("The update's libraries didn't install. Check the internet connection, then run setup.bat.")
    PENDING.unlink()
