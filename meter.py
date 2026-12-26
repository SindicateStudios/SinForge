"""How far along the work is. The page asks for this a few times a second and draws the bar from it."""
import threading
import time

STEPS_SHARE = 0.93  # an image isn't finished after its last step: it still has to be decoded and saved


def _cost(job, steps=None) -> float:
    """Roughly how much work an image is, so a queue of different sizes and modes fills the bar evenly."""
    sdxl = job.mode not in ("Accurate", "Fast")  # SDXL and SD 1.5 models: much quicker a step
    both = job.guidance > (1 if sdxl else 0)  # drawn twice a step: with the description and the Keep out list
    return (steps or job.steps) * (2 if both else 1) * (0.4 if sdxl else 1) * (job.width * job.height) ** 1.3


def _words(seconds: float) -> str:
    if seconds < 8:
        return "a few seconds left"
    if seconds < 55:
        return f"about {round(seconds / 5) * 5} seconds left"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"about {minutes} minute{'s' if minutes > 1 else ''} left"
    return f"about {minutes // 60} h {minutes % 60} min left"


class Meter:
    def __init__(self):
        self._lock = threading.Lock()
        self._ahead = lambda: []  # jobs in the queue after the current batch
        self.stop()

    def start(self, label: str, jobs: list, ahead=None, show_steps=True):
        """Begin a batch. `label` names one piece of work, such as "Image"."""
        with self._lock:
            if not self._running:
                self._done_cost, self._made, self._spent = 0.0, 0, 0.0
            self._running, self._label, self._jobs = True, label, list(jobs)
            self._ahead = ahead or (lambda: [])
            self._show_steps = show_steps
            self._index, self._steps, self._total = 0, 0, 0
            self._phase, self._began = "Getting ready", None

    def phase(self, text: str):
        with self._lock:
            self._phase = text

    def next(self, index: int):
        """Image number `index` (from 0) of the batch is starting."""
        with self._lock:
            self._index, self._steps, self._total, self._began = index, 0, 0, None

    def step(self, done: int, total: int, phase: str = ""):
        with self._lock:
            now = time.monotonic()
            if self._began is None:
                # The first step also includes reading the description, so time it from here.
                self._began, self._first = now, done
            self._steps, self._total, self._latest = done, total, now
            self._phase = "Finishing" if done >= total else phase

    def finished(self):
        """The current image is saved."""
        with self._lock:
            self._done_cost += _cost(self._jobs[self._index], None if not self._show_steps else self._total or None)
            self._made += 1
            self._steps, self._total, self._phase = 0, 0, "Getting ready"

    def stop(self):
        with self._lock:
            self._running = False
            self._done_cost, self._made, self._spent = 0.0, 0, 0.0
            self._rate = None  # seconds per unit of work

    def view(self) -> dict:
        with self._lock:
            if not self._running:
                return {"running": False}
            job = self._jobs[self._index]
            here = _cost(job, None if not self._show_steps else self._total or None)  # videos count parts, not steps
            part = self._steps / self._total * STEPS_SHARE if self._total else 0.0
            rest = sum(map(_cost, self._jobs[self._index + 1:])) + sum(map(_cost, self._ahead()))
            everything = self._done_cost + here + rest
            count = self._made + len(self._jobs) - self._index + len(self._ahead())
            if self._total and self._steps > self._first:
                self._rate = (self._latest - self._began) / (here * (self._steps - self._first) / self._total)
            left = ""
            if self._rate is not None:
                since = time.monotonic() - self._latest if self._total else 0.0
                left = _words(max(0.0, self._rate * (here * (1 - part) + rest) - since))
            name = self._label if count == 1 else f"{self._label} {self._made + 1} of {count}"
            if self._phase:
                name += f" · {self._phase}"
            elif self._total and self._show_steps:
                name += f" · step {min(self._steps + 1, self._total)} of {self._total}"
            return {
                "running": True, "name": name, "left": left,
                "percent": round(100 * (self._done_cost + here * part) / everything, 1),
                # Nothing to measure while a model loads, so the bar shows movement instead.
                "waiting": not self._total and self._made == 0,
            }
