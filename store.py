"""What SinForge remembers (characters, stars, settings) and how it works with Windows."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHARACTERS = ROOT / "characters.json"
SETTINGS = ROOT / "settings.json"
VIDEO_LOG = ROOT / "videos.json"
VERSION = "1.3"
# The newest version's details: version, what's new, and the update file with its fingerprint.
UPDATES = "https://github.com/SindicateStudios/SinForge/releases/latest/download/update.json"
STARS = ROOT / "stars.json"
DEFAULT_BROWSER = "Windows default"


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(path: Path, data: dict):
    # Write a copy first, so a crash can't leave a half-written file.
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    draft.replace(path)


# ---------- settings ----------
def settings() -> dict:
    return _read(SETTINGS)


def remember(**changes):
    _write(SETTINGS, {**_read(SETTINGS), **changes})


# ---------- characters ----------
def characters() -> dict[str, str]:
    return _read(CHARACTERS)


def save_character(name: str, look: str):
    data = characters()
    data[name] = look
    _write(CHARACTERS, dict(sorted(data.items(), key=lambda item: item[0].lower())))


def delete_character(name: str):
    data = characters()
    if data.pop(name, None) is not None:
        _write(CHARACTERS, data)


# ---------- browser ----------
def installed_browsers() -> dict[str, str]:
    """Browser name -> program file, as registered with Windows."""
    if os.name != "nt":
        return {}
    import winreg

    found = {}
    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            clients = winreg.OpenKey(root, r"SOFTWARE\Clients\StartMenuInternet")
        except OSError:
            continue
        with clients:
            for index in range(winreg.QueryInfoKey(clients)[0]):
                key = winreg.EnumKey(clients, index)
                try:
                    name = winreg.QueryValue(clients, key) or key
                    program = program_path(winreg.QueryValue(clients, key + r"\shell\open\command"))
                except OSError:
                    continue
                if "iexplore" not in program.lower() and Path(program).is_file():
                    found[name] = program
    return dict(sorted(found.items()))


def program_path(command: str) -> str:
    command = command.strip()
    if command.startswith('"'):
        return command[1:].split('"', 1)[0]
    end = command.lower().find(".exe")
    return command[: end + 4] if end >= 0 else command


def chosen_browser() -> str:
    return _read(SETTINGS).get("browser", DEFAULT_BROWSER)


def choose_browser(name: str):
    _write(SETTINGS, {**_read(SETTINGS), "browser": name})


def open_page(url: str):
    program = installed_browsers().get(chosen_browser())
    if program:
        try:
            subprocess.Popen([program, url])
            return
        except OSError:
            pass
    webbrowser.open(url)


# ---------- where images are saved ----------
def windows_pictures() -> Path:
    """The Pictures folder shown in File Explorer, which may be inside OneDrive."""
    return _shell_folder("My Pictures", "Pictures")


def _shell_folder(name: str, plain: str = "") -> Path:
    if os.name == "nt":
        import winreg

        place = r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders"
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, place) as key:
                return Path(os.path.expandvars(winreg.QueryValueEx(key, name)[0]))
        except OSError:
            pass
    return Path.home() / (plain or name)


def in_onedrive(folder: Path) -> bool:
    return any(part.lower().startswith("onedrive") for part in folder.parts)


def default_folder() -> Path:
    """Pictures/SinForge, but never inside OneDrive, so images aren't uploaded."""
    pictures = windows_pictures()
    return (Path.home() / "Pictures" if in_onedrive(pictures) else pictures) / "SinForge"


OLD_NAME = "Image Studio"  # what it was called before it became SinForge


def _move_dir(old: Path, new: Path):
    if not old.is_dir() or old == new:
        return
    new.mkdir(parents=True, exist_ok=True)
    for path in sorted(old.iterdir()):
        try:
            shutil.move(str(path), unused(new / path.name))
        except OSError:
            print(f"Could not move {path.name}; it stays in {old}")
    _remove_if_empty(old)


def _remove_if_empty(folder: Path):
    try:
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
    except OSError:
        pass


def rename_from_image_studio():
    """Once, after the rename: move images out of the old Image Studio folders and swap the shortcuts."""
    settings = _read(SETTINGS)
    saved = Path(settings["images"]) if settings.get("images") else None
    old_default = default_folder().with_name(OLD_NAME)
    moves = []
    if saved and saved.name == OLD_NAME:
        new = saved.with_name("SinForge")
        moves += [(saved / name, new / name) for name in ("General", "Videos", "18+")]
        _write(SETTINGS, {**settings, "images": str(new)})
    elif not saved:
        moves += [(old_default / name, default_folder() / name) for name in ("General", "Videos")]
    moves.append((old_default / "18+", adult_folder()))
    for old, new in moves:
        _move_dir(old, new)
    for folder in {old_default, saved} - {None}:
        if folder.name == OLD_NAME:
            _remove_if_empty(folder)
    if os.name == "nt":
        (windows_pictures() / f"{OLD_NAME}.lnk").unlink(missing_ok=True)
        old_icon = _shell_folder("Desktop") / f"{OLD_NAME}.lnk"
        if old_icon.exists():
            try:
                add_desktop_icon()
                old_icon.unlink(missing_ok=True)
            except ValueError:
                pass  # keep the old icon rather than leave none


def images_folder() -> Path:
    """Where General images and videos go."""
    saved = _read(SETTINGS).get("images")
    return Path(saved) if saved else default_folder()


def adult_folder(root: Path | None = None) -> Path:
    """Where 18+ images go: next to the others, but never inside OneDrive, so they're never uploaded."""
    root = root or images_folder()
    return (default_folder() if in_onedrive(root) else root) / "18+"


def move_images(old_root: Path, new_root: Path) -> int:
    """Bring the images over after the folder is changed. Returns how many files moved."""
    moved = 0
    for old, new in ((old_root / "General", new_root / "General"), (old_root / "Videos", new_root / "Videos"),
                     (adult_folder(old_root), adult_folder(new_root))):
        if old == new or not old.is_dir():
            continue
        new.mkdir(parents=True, exist_ok=True)
        for path in sorted(old.iterdir()):
            try:
                shutil.move(str(path), unused(new / path.name))
                moved += 1
            except OSError:
                print(f"Could not move {path.name}; it stays in {old}")
        try:
            old.rmdir()
        except OSError:
            pass
    if old_root != new_root and old_root.is_dir() and not any(old_root.iterdir()):
        old_root.rmdir()
    return moved


def choose_folder(text: str) -> Path:
    """Remember a new folder. Raises ValueError with a message for the user if it can't be used."""
    text = (text or "").strip().strip('"')
    folder = Path(text) if text else default_folder()
    if not folder.is_absolute():
        raise ValueError("Type the full folder path, such as C:\\Users\\you\\Pictures\\SinForge.")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".image-studio-test"
        probe.write_text("")
        probe.unlink()
    except OSError:
        raise ValueError("That folder can't be used. Check the path and try again.") from None
    _write(SETTINGS, {**_read(SETTINGS), "images": str(folder)})
    return folder


def ask_for_folder() -> str:
    """Show the normal folder window and return the choice, or "" if it was cancelled."""
    # A separate program, because the folder window must run on its own main thread.
    script = ("import sys, tkinter; from tkinter import filedialog; root = tkinter.Tk(); root.withdraw(); "
              "root.attributes('-topmost', True); sys.stdout.reconfigure(encoding='utf-8'); "
              "print(filedialog.askdirectory(parent=root, initialdir=sys.argv[1], "
              "title='Where should SinForge save images?'), end='')")
    folder = images_folder()
    while not folder.is_dir() and folder != folder.parent:
        folder = folder.parent
    done = subprocess.run([sys.executable, "-c", script, str(folder)], capture_output=True, encoding="utf-8")
    if done.returncode:
        raise ValueError("The folder window couldn't open. Type the folder path instead and press Enter.")
    return str(Path(done.stdout)) if done.stdout else ""


def prepare_images_folder(folder: Path):
    """Create the folder, bring over images from older versions, and add the Pictures shortcut."""
    adult = adult_folder(folder)
    for place in (folder / "General", adult):
        place.mkdir(parents=True, exist_ok=True)
    old = ROOT / "outputs"
    for before, after in (("general", folder / "General"), ("adult", adult)):
        for path in sorted((old / before).rglob("*.png")):
            target = unused(after / f"{path.parent.name} {path.name}")
            try:
                shutil.move(str(path), target)
            except OSError:
                print(f"Could not move {path.name}; it stays in {path.parent}")
    for path in sorted(old.rglob("*"), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    _add_shortcut(folder)


def file_words(text: str) -> str:
    """A few words from a description, safe in a file name."""
    return "-".join(re.findall(r"[a-z0-9]+", text.lower())[:6])[:50]


def unused(path: Path) -> Path:
    candidate, copy = path, 2
    while candidate.exists():
        candidate, copy = path.with_stem(f"{path.stem}_{copy}"), copy + 1
    return candidate


def _add_shortcut(folder: Path):
    pictures = windows_pictures()
    if os.name != "nt" or not pictures.is_dir():
        return
    link = pictures / "SinForge.lnk"
    if folder.is_relative_to(pictures):  # the folder itself shows in Pictures, so the old shortcut would be a twin
        link.unlink(missing_ok=True)
        return
    if not link.exists():
        _make_link(link, folder)


def _make_link(link: Path, target: Path, icon: Path | None = None, minimised=False) -> bool:
    script = ("$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:IS_LINK);"
              "$s.TargetPath=$env:IS_TARGET;$s.WorkingDirectory=$env:IS_HOME;"
              "if($env:IS_ICON){$s.IconLocation=$env:IS_ICON};"
              "if($env:IS_MIN){$s.WindowStyle=7};$s.Save()")
    details = {"IS_LINK": str(link), "IS_TARGET": str(target), "IS_HOME": str(target.parent),
               "IS_ICON": str(icon or ""), "IS_MIN": "1" if minimised else ""}
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", script], timeout=30, capture_output=True,
                       env={**os.environ, **details})
    except (OSError, subprocess.TimeoutExpired):
        pass
    return link.exists()


def add_desktop_icon() -> str:
    if os.name != "nt":
        raise ValueError("The desktop icon only works on Windows.")
    if not _make_link(_shell_folder("Desktop") / "SinForge.lnk", ROOT / "start.bat", ROOT / "icon.ico", True):
        raise ValueError("Windows didn't let me add the icon. You can right-click start.bat and choose Send to, Desktop.")
    return "SinForge is on your desktop."


# ---------- files that are still arriving ----------
def patiently(work, seconds=4.0):
    """Run `work`, trying again for a moment if the file it reads isn't complete yet.

    On Windows, Gradio copies a file sent by the page after it has already told the page it is done.
    """
    end = time.monotonic() + seconds
    while True:
        try:
            return work()
        except (OSError, SyntaxError, ValueError):  # Pillow raises SyntaxError for a half-written PNG
            if time.monotonic() > end:
                raise
            time.sleep(0.2)


# ---------- stars and the Recycle Bin ----------
def stars() -> set[str]:
    return set(_read(STARS).get("files", []))


def toggle_star(name: str) -> bool:
    """Returns whether it is starred now."""
    starred = stars() ^ {name}
    _write(STARS, {"files": sorted(starred)})
    return name in starred


def recycle(paths: list[Path]) -> list[Path]:
    """Move files to the Recycle Bin. Returns the ones that are gone from their folder."""
    paths = [path for path in paths if path.is_file()]
    if not paths:
        return []
    if os.name == "nt":
        _windows_recycle(paths)
    else:
        bin_folder = ROOT / "recycled"
        bin_folder.mkdir(exist_ok=True)
        for path in paths:
            shutil.move(str(path), unused(bin_folder / path.name))
    return [path for path in paths if not path.exists()]


def _windows_recycle(paths: list[Path]):
    import ctypes
    from ctypes import wintypes

    class Operation(ctypes.Structure):
        _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", ctypes.c_void_p),
                    ("pTo", ctypes.c_void_p), ("fFlags", wintypes.WORD), ("aborted", wintypes.BOOL),
                    ("mappings", ctypes.c_void_p), ("title", ctypes.c_void_p)]

    files = ctypes.create_unicode_buffer("\0".join(str(path.resolve()) for path in paths) + "\0")
    delete, undoable, silent, no_confirm, no_errors, warn_if_permanent = 3, 0x40, 0x4, 0x10, 0x400, 0x4000
    operation = Operation(wFunc=delete, pFrom=ctypes.addressof(files),
                          fFlags=undoable | silent | no_confirm | no_errors | warn_if_permanent)
    ctypes.windll.shell32.SHFileOperationW(ctypes.byref(operation))


# ---------- details of videos ----------
def log_video(path: Path, details: dict):
    log = _read(VIDEO_LOG)
    log[path.name] = details
    _write(VIDEO_LOG, log)


def video_details(path: Path) -> dict:
    return _read(VIDEO_LOG).get(path.name, {})


# ---------- updates ----------
def _version(text: str) -> tuple:
    return tuple(int(part) for part in re.findall(r"\d+", text or "0"))


def newest() -> dict | None:
    """The newest version's details from the update page, or None if update checks aren't set up in this copy.
    Sends nothing about this computer or its images."""
    where = _read(SETTINGS).get("updates") or UPDATES
    if not where:
        return None
    found = json.loads(_fetch(where, 100_000).decode("utf-8"))
    if not isinstance(found, dict) or "version" not in found:
        raise ValueError("The update page isn't right.")
    return found


def _fetch(where: str, limit: int) -> bytes:
    import urllib.request

    import download_contexts

    if not where.startswith("https://"):
        raise ValueError("Updates only come over a secure address.")
    request = urllib.request.Request(where, headers={"User-Agent": f"SinForge/{VERSION}"})
    return download_contexts.read(request, limit)


def fetch_update(details: dict) -> bytes:
    """The update file, checked against the fingerprint on the update page."""
    import hashlib

    data = _fetch(details["download"], 100_000_000)
    if hashlib.sha256(data).hexdigest() != str(details.get("sha256", "")).lower():
        raise ValueError("The update didn't download correctly, so it wasn't installed. Try again.")
    return data
