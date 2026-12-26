"""Download a Hugging Face model with a running total, for the voice and picture-reading models."""
import threading
from pathlib import Path


def fetch(repo: str, folder: Path, say, what: str, size_gb: float, download=None):
    """Download into `folder`, calling say("...1.2 of 4.5 GB") every couple of seconds. Resumes if interrupted."""
    if download is None:
        from huggingface_hub import snapshot_download as download
    problem = []

    def work():
        try:
            download(repo, local_dir=folder)
        except Exception as error:  # raised again below, in the caller's thread
            problem.append(error)

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    while worker.is_alive():
        done = 0
        for path in Path(folder).rglob("*"):
            try:
                done += path.stat().st_size if path.is_file() else 0
            except OSError:  # it was just renamed
                pass
        say(f"Downloading {what}: {done / 1e9:.1f} of about {size_gb:g} GB. Only the first time.")
        worker.join(2)
    if problem:
        raise problem[0]
    (Path(folder) / "download-complete.txt").write_text("ok", encoding="utf-8")
