"""What the buttons do. app.py lays out the window and connects these to it."""
import gc
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

import covered
import dice
import lettering
import people
import poses
import store
import updater
import video
import views
import checkpoints
from engine import (DEFAULT_NEGATIVE, LARGEST, MODES, mode_of, refresh_models, uses_negative, SIZES, STYLES, Cancelled, Engine, Job, add_photo, new_seed,
                    recent, save)
from ideas import variations
from meter import Meter
from safety import PromptRefused, check_motion, check_prompt, check_source, plain

engine = Engine()
meter = Meter()
filmer = video.Filmer(engine)
MOST = 48  # images from one click

NOBODY = "None"
ANYONE = "Anyone"
PICK_FIRST = "Click an image on the right first."
OUT_OF_MEMORY = (
    "Ran out of graphics memory. Close games, Unreal or other heavy apps and try again, "
    "or pick a smaller size."
)


@dataclass
class Batch:
    """Images asked for by one click, checked and ready to make."""
    jobs: list[Job]
    source: str | None = None  # an image to start from
    change: float = 1.0


waiting: list[Batch] = []  # the queue; shared, so you can add to it while it runs
waiting_lock = threading.Lock()


class Curtain:
    """Counts presses of Hide 18+, so work that was already running knows to keep its result off the screen."""

    def __init__(self):
        self.drops = 0

    def mark(self):
        return self.drops

    def dropped_since(self, mark) -> bool:
        return self.drops != mark


curtain = Curtain()


# ---------- helpers ----------
def explain(error: Exception) -> str:
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return OUT_OF_MEMORY
    if isinstance(error, (PromptRefused, FileNotFoundError, ValueError)):
        return str(error)
    print(f"Error: {error!r}", file=sys.stderr)
    return f"Something went wrong: {error}"


def as_gallery(history, show=None):
    """The gallery, with image number `show` opened large, or all of them side by side.

    Always set it: the gallery remembers a position, not an image, so after new images arrive the one on
    screen would otherwise not be the one the buttons work on.
    """
    starred = store.stars()
    return gr.update(selected_index=show, value=[
        (path, ("★ " if Path(path).name in starred else "") + (
            "Uploaded photo" if job.prompt == "Uploaded photo"
            else f"Seed {job.seed} · {job.mode} · {job.width} × {job.height}"))
        for path, job in history
    ])


def selected(history, chosen):
    """The clicked image as (path, job), or None."""
    return history[chosen] if history and chosen is not None and 0 <= chosen < len(history) else None


def with_character(prompt: str, who: str) -> str:
    look = store.characters().get(who, "")
    if not look or not (prompt or "").strip():
        return prompt
    return f"Main character: {look.rstrip('. ')}. Scene: {prompt.strip()}"


def new_batch_id() -> str:
    return str(time.time_ns())


# ---------- making images ----------
def progress() -> dict:
    """What the page asks for while work is running."""
    now = meter.view()
    if now["running"] and engine.preview:
        now["preview"] = engine.preview
    return now


def whole_prompt(prompt, who, style, view=()) -> str:
    full = with_character(prompt, who)
    if any(view) and (full or "").strip():
        full = views.add(full, view)
    if STYLES[style] and (full or "").strip():
        full = f"{full.strip().rstrip('.')}. {STYLES[style]}"
    return full


def plan(prompt, who, style, size, mode, count, adult, keep, change, negative, steps, guidance, seed, lock,
         pose, flip, strict, bare, angle, facing, body, framing, lens, history, chosen) -> Batch:
    """Turn the form into jobs. Raises PromptRefused with a message for the person."""
    if adult and not mode_of(mode).adult_ok:
        raise PromptRefused(f"{mode} is only for images with 18+ mode off. Pick another model for 18+ images.")
    seen_from = views.combinations(angle, facing, body, framing, lens)
    versions = [version for version in variations(prompt) for _ in seen_from]
    if len(versions) * int(count) > MOST:
        raise PromptRefused(f"That would make {len(versions) * int(count)} images. The most at once is {MOST}. "
                            "Use fewer choices in the { } brackets or under View, or lower How many.")
    if any(map(dice.has_tokens, versions)):  # [place] and friends: a fresh pick for every image
        bag = dice.Bag(adult, bare)
        typed = [dice.fill(version, bag) for _ in range(int(count)) for version in versions]
    else:
        typed = versions * int(count)
    seen_from = seen_from * (len(typed) // len(seen_from))
    full = [whole_prompt(version, who, style, view) for version, view in zip(typed, seen_from)]
    checked = [check_prompt(text, adult) for text in full]
    if pose != poses.NONE:
        if keep:
            raise PromptRefused("Pick one: a pose, or Start from the selected image. They don't work together.")
        if angle or facing or body or framing:
            raise PromptRefused("A ready-made pose already sets the view. Set Pose to None, or clear the choices under View.")
        mode, guidance, steps = "Fast", 0, min(int(steps), 12) if mode == "Fast" else MODES["Fast"].steps
    source = selected(history, chosen) if keep else None
    if keep:
        if not source:
            raise PromptRefused("Click an image on the right to start from, or untick that option.")
        for text in full:
            check_source(source[1], adult, text)
    width, height = SIZES[size]
    first = int(seed) if lock and seed is not None else new_seed()
    job = Job(
        prompt="", mode=mode, negative=negative if uses_negative(mode, guidance) else "", width=width, height=height,
        steps=int(steps), guidance=float(guidance), seed=first, adult=adult,
        lineage=f"{source[1].lineage} {source[1].prompt}".strip() if source else "",
        uploaded=bool(source and source[1].uploaded), who=who, style=style, batch=new_batch_id(),
        pose="" if pose == poses.NONE else pose, pose_flip=bool(flip), pose_strength=float(strict),
    )
    # Every version gets the same seeds, so only the words you changed make a difference.
    jobs = [replace(job, prompt=text, typed=words, view="|".join(view) if any(view) else "",
                    seed=first + number // len(versions))
            for number, (text, words, view) in enumerate(zip(checked, typed, seen_from))]
    return Batch(jobs, source[0] if source else None, change / 100)


def getting_ready(mode: str):
    meter.phase("Getting ready" if engine.mode == mode else f"Loading the {mode} model")


def make(batch: Batch, ahead=None):
    """Yield (path, job, how many are done) for each image in the batch."""
    meter.start("Image", batch.jobs, ahead)
    getting_ready(batch.jobs[0].mode)
    for number, job in enumerate(batch.jobs, 1):
        meter.next(number - 1)
        try:
            if batch.source:
                path, job = engine.vary(batch.source, job, batch.change, meter.step)
            else:
                path, job = engine.generate(job, meter.step)
        except covered.Uncovered:
            if number == len(batch.jobs):
                raise  # the others are already on screen
            continue
        finally:
            meter.finished()
        yield str(path), job, number


def generate(*form):
    history = list(form[-2] or [])
    try:
        batch = plan(*form)
    except PromptRefused as error:
        yield gr.skip(), history, gr.skip(), gr.skip(), str(error)
        return
    yield from _generate(batch, history)


# ---------- randomizer ----------
def _roll(bag, subject, parts, kept, who, style, pose, angle, facing, body, framing):
    if who != NOBODY and subject not in (dice.TWO, dice.SCENE):  # go by who the character is
        subject = dice.SUBJECT[people.gender_of(store.characters().get(who, ""))]
    return dice.roll(subject, parts or [], kept, bag, who != NOBODY, bool(STYLES[style]),
                     "" if pose == poses.NONE else pose, framed=bool(angle or framing), facing=facing, placed=bool(body))


def random_prompt(subject, parts, kept, adult, bare, who, style, pose, *view):
    """One random prompt, written out so it can be edited before it is used."""
    return _roll(dice.Bag(adult, bare), subject, parts, kept, who, style, pose, *view)


def deal(subject, parts, kept, adult, bare, who, style, pose, angle, facing, body, framing, count):
    """A different random prompt for each image."""
    bag, prompts = dice.Bag(adult, bare), []
    for _ in range(int(count)):
        prompt, kept = _roll(bag, subject, parts, kept, who, style, pose, angle, facing, body, framing)
        prompts.append(prompt)
    return prompts, kept


def generate_dealt(prompts, *form):
    history, form = list(form[-2] or []), list(form)
    try:
        jobs, source, change = [], None, 0
        for prompt in prompts:
            form[0], form[5] = prompt, 1  # the prompt, and one image of it
            batch = plan(*form)
            jobs += batch.jobs
            source, change = batch.source, batch.change
    except PromptRefused as error:
        yield gr.skip(), history, gr.skip(), gr.skip(), str(error)
        return
    group = new_batch_id()
    yield from _generate(Batch([replace(job, batch=group) for job in jobs], source, change), history)


def my_words_shown(name):
    saved = dice.mine().get(name, {})
    return "\n".join(saved.get("words", [])), saved.get("only", False)


def my_words_saved(name, text, only):
    try:
        count = dice.save_mine(name, text, only)
    except PromptRefused as error:
        return str(error)
    return f"Saved {count} of your own for [{name}]." if count else f"Your own words for [{name}] are cleared."


def _generate(batch, history):
    mark, first = curtain.mark(), batch.jobs[0].seed
    engine.begin()
    message, made = "", 0
    try:
        for path, job, number in make(batch):
            if curtain.dropped_since(mark):
                return
            made += 1
            history.insert(0, (path, job))
            done = number == len(batch.jobs)
            message = f"Done. Saved in {Path(path).parent}" if done else gr.skip()
            if done and made < number:
                message += f". {number - made} came out with nudity while 18+ mode is off, so not kept."
            show = 0 if len(batch.jobs) == 1 else None
            yield as_gallery(history, show), history, show, first, message
    except Exception as error:
        if not curtain.dropped_since(mark):
            message = "Stopped." if isinstance(error, Cancelled) else explain(error)
            yield gr.skip(), history, gr.skip(), first, message
    finally:
        meter.stop()


def pose_shown(pose, flip, size):
    if pose == poses.NONE:
        return gr.update(visible=False), None
    width, height = SIZES[size]
    return gr.update(visible=True), poses.draw(pose, width, height, flip)


# ---------- queue ----------
def queue_view():
    with waiting_lock:
        rows = [
            f"{number}. {len(batch.jobs)} × {batch.jobs[0].mode}, {batch.jobs[0].width} × {batch.jobs[0].height}: "
            f"{batch.jobs[0].typed.strip()[:70]}"
            for number, batch in enumerate(waiting, 1)
        ]
    return gr.update(label=f"Queue ({len(rows)})" if rows else "Queue"), "\n".join(rows) or "Nothing waiting."


def queue_add(*form):
    try:
        batch = plan(*form)
    except PromptRefused as error:
        return *queue_view(), str(error)
    with waiting_lock:
        waiting.append(batch)
    return *queue_view(), "Added to the queue. Change the form and add more, then open Queue and press Run."


def queue_drop(everything: bool):
    with waiting_lock:
        del waiting[0 if everything else -1:]
    return queue_view()


def queued_jobs():
    with waiting_lock:
        return [job for batch in waiting for job in batch.jobs]


def queue_run(history):
    try:
        yield from _queue_run(history)
    finally:
        meter.stop()


def _queue_run(history):
    history = list(history or [])
    mark = curtain.mark()
    engine.begin()
    made, problems = 0, []
    if not waiting:
        yield gr.skip(), history, gr.skip(), "The queue is empty. Fill in the form and press Queue it.", *queue_view()
        return
    while not curtain.dropped_since(mark):
        with waiting_lock:
            if not waiting:
                break
            batch = waiting.pop(0)
            left = len(waiting)
        finished = 0
        try:
            for path, job, finished in make(batch, queued_jobs):
                if curtain.dropped_since(mark):
                    return
                made += 1
                history.insert(0, (path, job))
                yield as_gallery(history), history, None, f"{made} made, {left} more in the queue.", *queue_view()
        except Cancelled:
            if curtain.dropped_since(mark):
                return
            batch.jobs = batch.jobs[finished:]
            with waiting_lock:
                waiting.insert(0, batch)
            yield gr.skip(), history, gr.skip(), "Stopped. Press Run to carry on from here.", *queue_view()
            return
        except Exception as error:  # one bad item shouldn't waste the rest of the night
            problems.append(explain(error))
    if curtain.dropped_since(mark):
        return
    message = f"Queue finished. {made} images made."
    if problems:
        message += f" {len(problems)} could not be made: {problems[0]}"
    yield gr.skip(), history, gr.skip(), message, *queue_view()


# ---------- refine, enlarge ----------
def _single(history, chosen, work, describe, label, loads_model=True):
    """Run one job on the clicked image and add the result."""
    history = list(history or [])
    picked = selected(history, chosen)
    if not picked:
        yield gr.skip(), history, gr.skip(), PICK_FIRST
        return
    mark = curtain.mark()
    engine.begin()
    meter.start(label, [picked[1]])
    try:
        if loads_model:
            getting_ready(picked[1].mode)
        path, job = work(*picked, meter.step)
    except Exception as error:
        if not curtain.dropped_since(mark):
            yield gr.skip(), history, gr.skip(), "Stopped." if isinstance(error, Cancelled) else explain(error)
        return
    finally:
        meter.stop()
    if curtain.dropped_since(mark):
        return
    history.insert(0, (str(path), replace(job, batch="")))
    yield as_gallery(history, 0), history, 0, describe(job)


def refine(history, chosen):
    yield from _single(history, chosen, lambda path, job, step: engine.refine(path, job, step),
                       lambda job: f"Refined to {job.width} × {job.height}.", "Refining")


def enlarge(history, chosen, scale):
    yield from _single(history, chosen, lambda path, job, step: engine.enlarge(path, job, int(scale[0]), step),
                       lambda job: f"Enlarged to {job.width} × {job.height}.", "Enlarging", loads_model=False)


def cut_out(history, chosen):
    yield from _single(history, chosen, lambda path, job, step: engine.cut_out(path, job),
                       lambda job: "Cut out and saved as a transparent PNG.", "Cutting out", loads_model=False)


SHAPES = {"Wide 16:9 (YouTube)": (1536, 864), "Tall 9:16 (Shorts, Reels)": (864, 1536), "Square": (1152, 1152)}
PLACES = {"Left or top": "Start", "Middle": "Middle", "Right or bottom": "End"}


def extend(history, chosen, shape, place, words):
    picked = selected(history, chosen)
    if picked:
        _, job = picked
        base = "" if job.prompt == "Uploaded photo" else plain(job.prompt)
        text = f"{base} {(words or '').strip()}".strip() or "The same scene carries on naturally to every side."
        try:
            checked = check_prompt(text, job.adult)
            check_source(job, job.adult, text)
        except PromptRefused as error:
            yield gr.skip(), list(history), gr.skip(), str(error)
            return
    yield from _single(
        history, chosen,
        lambda path, job, step: engine.extend(path, replace(job, prompt=checked, seed=new_seed(), pose=""),
                                              SHAPES[shape], PLACES[place], step),
        lambda job: f"Extended to {job.width} × {job.height}. Not right? Try again for a different version.",
        "Extending")


# ---------- video ----------
def _moves(words, job) -> list[str]:
    """One move per line. Long videos use the next line for each 5-second part."""
    lines = [line.strip() for line in (words or "").splitlines() if line.strip()] or [""]
    return [check_motion(line, job) for line in lines]


def _shot(source, job, words, length, quality, after=None):
    try:
        moves = _moves(words, job)
    except PromptRefused as error:
        yield gr.skip(), str(error), gr.skip(), gr.skip()
        return
    scene = "" if job.prompt == "Uploaded photo" else job.prompt  # keeps the note that clothes stay on
    parts, name = video.CHAINED.get(length, 1), moves[0]
    if parts > 1 or after:  # every part only sees the last frame, so remind each one who this is
        keep = "The same person throughout, with exactly the same face, body shape and outfit as at the start"
        if re.search(r"\b(?:slim|slender|petite|tiny waist|narrow waist)\b", scene, re.IGNORECASE):
            keep += ", slim body, tiny waist"
        moves = [f"{move.rstrip('. ')}. {keep}" for move in moves]
    mark = curtain.mark()
    engine.begin()
    meter.start("Video part" if parts > 1 else "Video", [replace(job, steps=video.STEPS, guidance=0)] * parts,
                show_steps=False)
    started, seed, about = time.perf_counter(), new_seed(), gr.skip()
    try:
        made = filmer.make(source, job, scene, moves, length, quality, seed, meter.phase, meter.step,
                           on_part=meter.next, on_part_done=meter.finished, after=after,
                           name=name)
        message, last = f"Done. Saved in {made.parent}", (str(made), job)
        store.log_video(made, {
            "made": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.perf_counter() - started, 1),
            "length": f"5 seconds added to {Path(after).name}" if after else length, "quality": quality,
            "moves": [line.strip() for line in (words or "").splitlines() if line.strip()],
            "from": Path(source).name if source else Path(after).name, "seed": seed})
        about = video_details(str(made))
    except Exception as error:
        made, message, last = gr.skip(), "Stopped." if isinstance(error, Cancelled) else explain(error), gr.skip()
    finally:
        meter.stop()
    if not curtain.dropped_since(mark):
        yield made if isinstance(made, dict) else str(made), message, last, about


def film(history, chosen, words, length, quality):
    picked = selected(history, chosen)
    if not picked:
        yield gr.skip(), PICK_FIRST, gr.skip(), gr.skip()
        return
    path, job = picked
    try:
        check_motion("moving", job)  # 18+ images are turned away before anything loads
    except PromptRefused as error:
        yield gr.skip(), str(error), gr.skip(), gr.skip()
        return
    yield from _shot(path, job, words, length, quality)


def film_more(last, words, quality):
    """Five more seconds on the end of the last video, carrying on from its final frame."""
    if not last or not Path(last[0]).exists():
        yield gr.skip(), "Make a video first, then this adds 5 seconds to it.", gr.skip(), gr.skip()
        return
    path, job = last
    yield from _shot(None, job, words, "5 seconds", quality, after=Path(path))


# ---------- changing part of an image ----------
SHARPEN = "Sharpen its detail"
REPLACE = "Change it"


def edit_opened(history, chosen):
    """Put the selected image in the brush editor, with its own description ready to change."""
    picked = selected(history, chosen)
    if not picked:
        return *[gr.skip()] * 5, PICK_FIRST
    path, job = picked
    if job.width * job.height > LARGEST * 1.1:
        return *[gr.skip()] * 5, "This one has been enlarged. Change the original first, then enlarge the result."
    words = "" if job.prompt == "Uploaded photo" else plain(job.prompt)
    return (gr.update(open=True), {"background": path, "layers": [], "composite": None}, REPLACE, words, picked,
            "Scroll down: paint over the part to change, edit the words, then press Apply change.")


def task_chosen(task):
    if task == SHARPEN:
        return gr.update(value=40, info="30 stays close to the original, 50 redraws more."), \
            gr.update(label="Describe only the painted part", value="",
                      info="For example: a relaxed hand with five slender fingers, or her face, brown eyes, soft smile.")
    return gr.update(value=90, info="80 keeps the shape, 100 starts that part fresh."), \
        gr.update(label="Describe the finished image",
                  info="Press Change part of it again to bring back the original description.")


def edit_applied(task, editor, words, amount, versions, mode, adult, source, history):
    history = list(history or [])

    def stay(message):
        return gr.skip(), history, gr.skip(), message

    if not source:
        yield stay("Click an image first, then press Change part of it.")
        return
    path, original = source
    layers = (editor or {}).get("layers") or []
    mask = layers[0].getchannel("A") if layers else None
    if mask is None or not mask.getbbox():
        yield stay("Paint over the part you want to change first.")
        return
    if not (words or "").strip():
        yield stay("Describe the painted part first, such as: a relaxed hand with five slender fingers."
                   if task == SHARPEN else "Describe the finished image first.")
        return
    try:
        if adult and not mode_of(mode).adult_ok:
            raise PromptRefused(f"{mode} is only for images with 18+ mode off. Pick another model for 18+ images.")
        checked = check_prompt(words, adult)
        check_source(original, adult, words)
    except PromptRefused as error:
        yield stay(str(error))
        return
    preset, total, mark = mode_of(mode), int(versions), curtain.mark()
    mode = mode if mode in MODES else "Fast"
    base = replace(
        original, prompt=checked, mode=mode, negative=DEFAULT_NEGATIVE if uses_negative(mode) else "",
        steps=preset.steps, guidance=preset.guidance, seed=new_seed(), adult=adult,
        lineage=f"{original.lineage} {original.prompt}".strip(), typed=words, who=NOBODY, style="None",
        batch=new_batch_id(),
    )
    if task == SHARPEN:  # the image keeps its own description; the words are only for the close-up
        base = replace(base, prompt=original.prompt, typed=original.typed, who=original.who, style=original.style)
    engine.begin()
    jobs = [replace(base, seed=base.seed + number) for number in range(total)]
    meter.start("Change", jobs)
    getting_ready(mode)
    for number, job in enumerate(jobs):
        meter.next(number)
        try:
            if task == SHARPEN:
                new_path, job = engine.sharpen(path, job, mask, amount / 100, meter.step, checked)
            else:
                new_path, job = engine.edit(path, job, mask, amount / 100, meter.step)
        except Exception as error:
            if not curtain.dropped_since(mark):
                yield stay("Stopped." if isinstance(error, Cancelled) else explain(error))
            meter.stop()
            return
        meter.finished()
        if number + 1 == total:
            meter.stop()
        if curtain.dropped_since(mark):
            return
        history.insert(0, (str(new_path), job))
        yield as_gallery(history, 0), history, 0, "Done. Everything you didn't paint is identical. Not right? Press Undo."


# ---------- text on images ----------
def _lettered(history, chosen, text, capitals, font, *look):
    picked = selected(history, chosen)
    if not picked:
        raise ValueError(PICK_FIRST)
    if not (text or "").strip():
        raise ValueError("Type the text first.")
    file = lettering.fonts().get(font)
    if not file:
        raise ValueError("Pick a font first.")
    path, job = picked
    with Image.open(path) as opened:
        return lettering.draw(opened, text.upper() if capitals else text, file, *look), job


def text_preview(history, chosen, text, *rest):
    if not selected(history, chosen) or not (text or "").strip():
        return None
    try:
        image, _ = _lettered(history, chosen, text, *rest)
    except (ValueError, OSError):
        return None
    image.thumbnail((1280, 1280))
    return image


def text_saved(history, chosen, *rest):
    history = list(history or [])
    try:
        image, job = _lettered(history, chosen, *rest)
        job = replace(job, batch="")
        path = save(image, job, tag="text")
    except (ValueError, OSError) as error:
        return gr.skip(), history, gr.skip(), str(error)
    history.insert(0, (str(path), job))
    # Stay on the clean original, so the next try doesn't write over this text.
    return (as_gallery(history, chosen + 1), history, chosen + 1,
            "Saved a copy with the text. The original is unchanged and still selected.")


def font_added(file):
    try:
        name = store.patiently(lambda: lettering.add_font(file))
    except ValueError as error:
        return gr.skip(), str(error)
    return gr.update(choices=list(lettering.fonts()), value=name), f"Added {name}."


# ---------- stars ----------
def star(history, chosen):
    picked = selected(history, chosen)
    if not picked:
        return gr.skip(), PICK_FIRST
    now = store.toggle_star(Path(picked[0]).name)
    return as_gallery(history, chosen), "Starred." if now else "Star removed."


def delete(history, chosen):
    """Send the clicked image to the Recycle Bin and show the next one."""
    picked = selected(history, chosen)
    if not picked:
        return gr.skip(), history, gr.skip(), PICK_FIRST
    if not store.recycle([Path(picked[0])]):
        return gr.skip(), history, gr.skip(), "Windows didn't let me delete that one. It may be open in another program."
    history = [item for item in history if item[0] != picked[0]]
    chosen = min(chosen, len(history) - 1) if history else None
    return as_gallery(history, chosen), history, chosen, "Moved to the Recycle Bin. You can restore it from there."


def sweep_ask(history):
    """Offer to recycle the unstarred images from the same clicks as the starred ones, and nothing else."""
    starred = store.stars()
    kept = [job.batch for path, job in history or [] if Path(path).name in starred]
    rest = [path for path, job in history or [] if job.batch and job.batch in kept and Path(path).name not in starred]
    if not kept:
        return gr.update(visible=False), gr.skip(), [], "Star the ones you want to keep first."
    if not rest:
        return gr.update(visible=False), gr.skip(), [], "Nothing to clear. Only images made together with a starred one count."
    images = "1 image" if len(rest) == 1 else f"{len(rest)} images"
    question = f"Move the {images} you didn't star to the Recycle Bin? Only images made together with your starred ones count."
    return gr.update(visible=True), question, rest, gr.skip()


def sweep_do(history, rest):
    gone = {str(path) for path in store.recycle([Path(path) for path in rest or []])}
    history = [item for item in history or [] if item[0] not in gone]
    message = f"Moved {len(gone)} to the Recycle Bin."
    if len(gone) < len(rest or []):
        message += f" {len(rest) - len(gone)} couldn't be moved."
    return as_gallery(history), history, None, gr.update(visible=False), [], message


# ---------- settings from an old image ----------
def reuse(history, chosen):
    """Fill the form with the settings that made the clicked image."""
    picked = selected(history, chosen)
    if not picked:
        return *[gr.skip()] * 21, PICK_FIRST
    _, job = picked
    if job.prompt == "Uploaded photo":
        return *[gr.skip()] * 21, "That's an uploaded photo, so it has no settings to bring back."
    whole = plain(job.prompt)
    exact = bool(job.style and job.typed) and (job.who in ("", NOBODY) or job.who in store.characters())
    words, who, style = (job.typed, job.who or NOBODY, job.style) if exact else (whole, NOBODY, "None")
    if style not in STYLES:
        words, who, style = whole, NOBODY, "None"
    view = job.view.split("|") if exact and job.view.count("|") == len(views.GROUPS) - 1 else [""] * len(views.GROUPS)
    if not any(view) and job.view:
        words, who, style = whole, NOBODY, "None"
    shape = job.width / job.height
    size = next((name for name, (w, h) in SIZES.items() if (w, h) == (job.width, job.height)), None) \
        or min(SIZES, key=lambda name: abs(SIZES[name][0] / SIZES[name][1] - shape))
    model = job.mode if job.mode in MODES else "Accurate"  # its model may have been deleted since
    return (
        words, who, style, size, model, job.adult, False,
        gr.update(value=job.negative or DEFAULT_NEGATIVE, interactive=uses_negative(model, job.guidance)), job.steps,
        gr.update(value=job.guidance, interactive=strength_settable(model)), job.seed, True, 1,
        job.pose if job.pose in poses.POSES else poses.NONE, job.pose_flip, job.pose_strength,
        *[[name] if name else [] for name in view],
        "Settings brought back, with the same seed. Untick Keep this seed under Advanced for new versions.",
    )


# ---------- undo ----------
def remember(history, chosen, past):
    """Called before anything that changes the images on the right."""
    return [*(past or []), (list(history or []), chosen)][-50:], []


def _show(history, chosen, message):
    history = [item for item in history if Path(item[0]).exists()]  # some may be in the Recycle Bin now
    chosen = chosen if selected(history, chosen) else None
    picked = selected(history, chosen)
    return as_gallery(history, chosen), history, chosen, (picked[1].typed if picked else "") or gr.skip(), message


def undo(history, chosen, past, future):
    past, future = list(past or []), list(future or [])
    while past:
        before, pick = past.pop()
        shown = _show(before, pick, "Undone. The image file is still in the folder.")
        if shown[1] != history:  # skip attempts that didn't make anything
            future.append((list(history or []), chosen))
            return *shown, past, future
    return gr.skip(), history, chosen, gr.skip(), "Nothing to undo.", past, future


def redo(history, chosen, past, future):
    past, future = list(past or []), list(future or [])
    if not future:
        return gr.skip(), history, chosen, gr.skip(), "Nothing to redo.", past, future
    after, pick = future.pop()
    past.append((list(history or []), chosen))
    return *_show(after, pick, "Redone."), past, future


# ---------- photos and recent images ----------
def photo_added(file, history):
    history = list(history or [])
    try:
        path, job = store.patiently(lambda: add_photo(file))
    except Exception:
        return gr.skip(), history, gr.skip(), gr.skip(), "That file couldn't be opened as a photo."
    history.insert(0, (str(path), job))
    return (as_gallery(history, 0), history, 0, True,
            "Photo added and selected. Describe what you want and press Generate. "
            "Uploaded photos can't be used in 18+ mode.")


def load_recent(adult):
    history = recent(adult)
    kind = "18+ images" if adult else "images"
    if not history:
        return as_gallery([]), [], None, f"No {kind} yet."
    return as_gallery(history), history, None, f"Showing your {len(history)} newest {kind}."


WHEN = {"Any time": 0, "Today": 1, "Last 7 days": 7, "Last 30 days": 30}
MOST_FOUND = 60


def find(adult, words, who, when, starred_only):
    found = recent(adult, MOST_FOUND + 1, store.stars() if starred_only else None, words or "",
                   "" if who == ANYONE else who, WHEN[when])
    if not found:
        where = "" if adult else " 18+ images are only searched while 18+ mode is on."
        return gr.skip(), gr.skip(), gr.skip(), f"Nothing found.{where}"
    more = len(found) > MOST_FOUND
    found = found[:MOST_FOUND]
    message = f"Found {len(found)} image{'s' if len(found) > 1 else ''}."
    if more:
        message = f"Showing the {MOST_FOUND} newest matches. Add a word to narrow it down."
    return as_gallery(found), found, None, message


# ---------- before going live ----------
def hide_adult():
    """Clear everything that could show 18+ content, including work that is still running."""
    curtain.drops += 1
    engine.stop()
    engine.preview = None
    with waiting_lock:
        waiting[:] = [batch for batch in waiting if not batch.jobs[0].adult]
    # The order matches the outputs of the Hide button in app.py.
    return (as_gallery([]), [], None, [], [], "", False, None, "", None, "", None, gr.update(visible=False), [],
            "None", False, {}, [], dice.OWN[0], my_words_shown(dice.OWN[0])[0], *queue_view(), "Hidden. 18+ mode is off and nothing from before is on screen.")


# ---------- characters ----------
def names():
    return [NOBODY, *store.characters()]


def character_chosen(who):
    return ("" if who == NOBODY else who), store.characters().get(who, "")


def character_saved(name, look):
    name, look = (name or "").strip(), (look or "").strip()
    if not name or name == NOBODY or not look:
        return gr.skip(), "Give the character a name and describe how they look."
    store.save_character(name, look)
    return gr.update(choices=names(), value=name), f"Saved {name}."


def character_deleted(name):
    name = (name or "").strip()
    if name not in store.characters():
        return gr.skip(), "Pick a saved character first."
    store.delete_character(name)
    return gr.update(choices=names(), value=NOBODY), f"Deleted {name}."


# ---------- this computer ----------
def browser_changed(name):
    store.choose_browser(name)
    return f"SinForge will open in {name} next time."


def folder_changed(text, allow):
    """`allow` lets the page show images from the new folder."""
    before = store.images_folder()
    try:
        folder = store.choose_folder(text)
    except ValueError as error:
        return str(before), str(error)
    allow(folder)
    allow(store.adult_folder())
    moved = store.move_images(before, folder) if folder != before else 0
    note = f" Moved {moved} files from the old folder." if moved else ""
    if store.in_onedrive(folder):
        note += f" It's inside OneDrive, so these are uploaded. 18+ images stay in {store.adult_folder()}, off OneDrive."
    return str(folder), f"Images now save in {folder}.{note}"


def folder_picked(allow):
    try:
        picked = store.ask_for_folder()
    except ValueError as error:
        return gr.skip(), str(error)
    return folder_changed(picked, allow) if picked else (gr.skip(), "Nothing changed.")


def open_folder(adult=False):
    folder = store.adult_folder() if adult else store.images_folder()
    folder.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        os.startfile(folder)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(folder)])


RESTART = 75  # start.bat runs the app again when it sees this number


def restart():
    engine.stop()
    threading.Timer(0.7, os._exit, [RESTART]).start()
    return "Restarting. This page reloads by itself in about 20 seconds."


def desktop_icon():
    try:
        return store.add_desktop_icon()
    except ValueError as error:
        return str(error)


# ---------- details ----------
def _took(seconds) -> str:
    if seconds is None:
        return "Not recorded (made before this was added)"
    seconds = float(seconds)
    return f"{seconds:.0f} seconds" if seconds < 90 else f"{seconds // 60:.0f} min {seconds % 60:.0f} s"


def _size(path: Path) -> str:
    size = path.stat().st_size
    return f"{size / 2**20:.1f} MB" if size >= 2**20 else f"{size / 2**10:.0f} KB"


def _block(text: str) -> str:
    fence = "`" * 3
    return f"{fence}text\n" + (text or "").replace(fence, "'''") + f"\n{fence}"


def _table(rows) -> str:
    return "| | |\n|---|---|\n" + "\n".join(f"| **{label}** | {str(value).replace('|', '/')} |"
                                            for label, value in rows if value)


TAGS = {"pose": "Made with a pose", "refined": "Refined", "2x": "Enlarged 2×", "4x": "Enlarged 4×",
        "edited": "Part of it changed", "sharpened": "Part of it sharpened", "extended": "Extended",
        "cutout": "Background cut out", "text": "Text added", "from-image": "Made from another image"}


def details(history, chosen) -> str:
    """Everything known about the clicked image."""
    picked = selected(history, chosen)
    if not picked:
        return "Click an image to see its details."
    path = Path(picked[0])
    try:
        with Image.open(path) as opened:
            width, height = opened.size
            data = json.loads(opened.info.get("Parameters", "{}"))
        size = _size(path)
        made = data.get("made") or time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(path.stat().st_mtime))
    except (OSError, ValueError):
        return "That file can't be read any more. It may have been moved or deleted."
    done = next((label for tag, label in TAGS.items() if path.stem.endswith(f"_{tag}")), "Made from a description")
    if data.get("prompt") == "Uploaded photo":
        done = "Uploaded photo"
    rows = [("Made", made), ("Time taken", _took(data.get("seconds"))), ("How", done),
            ("Size", f"{width} × {height} pixels"), ("File size", size)]
    if data.get("mode"):
        settings = f"{data['mode']}, {data.get('steps')} steps"
        if data.get("guidance"):
            settings += f", prompt strength {data['guidance']:g}"
        if data.get("sampler"):
            settings += f", {data['sampler']} sampler"
        rows += [("Model", settings), ("Seed", data.get("seed", ""))]
    for label, key in (("Style", "style"), ("Character", "who"), ("Pose", "pose")):
        if data.get(key) and data[key] not in ("None", NOBODY, poses.NONE):
            rows.append((label, data[key]))
    if data.get("view"):
        rows.append(("View", ", ".join(part for part in data["view"].split("|") if part)))
    rows += [("18+", "Yes" if data.get("adult") else "No"),
             ("Starred", "Yes" if path.name in store.stars() else "No"), ("File", path)]
    parts = [_table(rows)]
    if data.get("typed") and data["typed"] != data.get("prompt"):
        parts += ["**What you typed**", _block(data["typed"])]
    if data.get("prompt") and data["prompt"] != "Uploaded photo":
        parts += ["**Full description used**", _block(plain(data["prompt"]))]
    if data.get("negative") and data.get("guidance"):
        parts += ["**Kept out of the image**", _block(data["negative"])]
    return "\n\n".join(parts)


def video_details(path) -> str:
    if not path:
        return ""
    path = Path(path)
    data = store.video_details(path)
    try:
        import imageio.v2 as imageio

        with imageio.get_reader(str(path)) as reader:
            meta = reader.get_meta_data()
        width, height = meta.get("size", (0, 0))
        length = f"{meta.get('duration', 0):.1f} seconds at {meta.get('fps', 0):g} frames a second"
        size = _size(path)
    except (OSError, ValueError, RuntimeError):
        return "That video can't be read any more."
    rows = [("Made", data.get("made", "")), ("Time taken", _took(data.get("seconds"))),
            ("Length", length), ("Size", f"{width} × {height} pixels"), ("File size", size),
            ("Quality", data.get("quality", "")), ("Made from", data.get("from", "")),
            ("Seed", data.get("seed", "")), ("File", path)]
    moves = data.get("moves") or []
    return _table(rows) + (("\n\n**Moves**\n\n" + _block("\n".join(moves))) if moves else "")


_offered: dict = {}


def check_updates():
    """Look for a newer version. If there is one, the Install button appears."""
    try:
        found = store.newest()
    except (OSError, ValueError):
        return "Couldn't reach the update page. Check the internet connection and try again.", gr.update(visible=False)
    if found is None:
        return (f"You have SinForge {store.VERSION}. This copy has no update page yet. If you were sent an update "
                "file, use Update from a file."), gr.update(visible=False)
    if updater.number(found["version"]) <= updater.number(store.VERSION):
        return f"You have the newest version, SinForge {store.VERSION}.", gr.update(visible=False)
    _offered.clear()
    _offered.update(found)
    notes = f" What's new: {found['notes']}" if found.get("notes") else ""
    return (f"SinForge {found['version']} is out (you have {store.VERSION}).{notes} Your models, images and settings "
            "stay as they are."), gr.update(visible=True, value=f"Install {found['version']}")


def _updated(version: str) -> str:
    return (f"SinForge {version} is installed. Press Restart SinForge to start using it. The old files are in the "
            "\"previous version\" folder.")


def update_online():
    import io

    try:
        version = updater.install(io.BytesIO(store.fetch_update(_offered)), store.VERSION)
    except (OSError, ValueError, KeyError) as error:
        return f"The update wasn't installed: {error}", gr.skip()
    return _updated(version), gr.update(visible=False)


def update_from_file(file):
    try:
        return _updated(updater.install(file, store.VERSION))
    except (OSError, ValueError) as error:
        return str(error)


def get_better_models():
    """Runs the same downloader as setup.bat, for the versions that suit this card."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    env.pop("HF_HUB_OFFLINE", None)
    root = Path(__file__).resolve().parent
    process = subprocess.Popen([sys.executable, str(root / "download_models.py")], cwd=root, env=env, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    last = ""
    for line in process.stdout:
        if line.strip() and "%|" not in line:
            last = line.strip()
            if re.match(r"(\d of 5|Graphics card|Only|All models)", last):
                yield f"Getting better models. {last} You can keep using SinForge.", gr.skip()
    if process.wait():
        yield f"That stopped: {last} Press the button again to carry on from there.", gr.skip()
    else:
        yield "The better models are here. Press Restart SinForge to use them.", gr.update(visible=False)


# ---------- models ----------
download_halt = threading.Event()

def strength_settable(mode: str) -> bool:
    """Fast ignores prompt strength. Accurate and the SDXL models use it."""
    return mode_of(mode).checkpoint or mode_of(mode).guidance > 0


def model_chosen(mode: str):
    """Put a model's own steps, prompt strength and sampler in the form."""
    preset = mode_of(mode)
    sdxl = preset.checkpoint
    return (preset.steps, gr.update(value=preset.guidance, interactive=strength_settable(mode)),
            gr.update(interactive=uses_negative(mode)),
            gr.update(value=preset.sampler or "LCM", visible=sdxl))


def strength_changed(mode: str, guidance: float):
    return gr.update(interactive=uses_negative(mode, guidance))


def sampler_chosen(mode: str, name: str) -> str:
    preset = mode_of(mode)
    if not preset.checkpoint or name == preset.sampler:
        return gr.skip()
    model = next((model for model in checkpoints.found() if str(model.file) == preset.file), None)
    if model is None:
        return gr.skip()
    checkpoints.save_sampler(model, name)
    refresh_models()
    return f"{mode} will use the {name} sampler from now on."


def model_list(keep: str = "Accurate"):
    names = refresh_models()
    if keep in names:
        return gr.update(choices=names)  # whatever is picked on the page right now stays picked
    return gr.update(choices=names, value="Accurate")


def offers_text() -> str:
    lines = []
    have = {model.file.name.lower() for model in checkpoints.found()}
    waiting = {path.name.lower() for path in checkpoints.FOLDER.glob("*.safetensors")} if checkpoints.FOLDER.is_dir() else set()
    for offer in checkpoints.OFFERS:
        state = ("ready" if offer.file.lower() in have else
                 "downloaded, finishing setup" if offer.file.lower() in waiting else f"{offer.size_gb:g} GB download")
        lines.append(f"- **{offer.name}**: {state}")
    return "\n".join(lines)


def _fetch(url: str, name: str, offer=None):
    """Download with a running total. Yields messages, ending with the finished one."""
    seen = {"text": ""}

    def progress(done, total):
        seen["text"] = (f"Downloading: {done / 1e9:.2f} of {total / 1e9:.2f} GB ({100 * done / total:.0f}%)"
                        if total else f"Downloading: {done / 1e9:.2f} GB")

    result, problem = {}, {}

    def work():
        try:
            note = lambda text: seen.update(text=text)
            if offer:  # its helper files first, so a model on disk is always usable
                checkpoints.get_helpers(note, offer.kind, offer.speed_up)
            path = checkpoints.download(url, name, progress, stop=download_halt.is_set)
            kind = offer.kind if offer else checkpoints.kind_of(path)
            if not kind:
                raise ValueError(f"{path.name} downloaded, but it isn't an SDXL or SD 1.5 checkpoint, so SinForge "
                                 "can't use it. Delete it from the models folder.")
            checkpoints.get_helpers(note, kind, bool(offer and offer.speed_up))
            result["path"] = path
        except Exception as error:  # shown to the person; the download can be resumed
            problem["error"] = error

    download_halt.clear()
    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    while worker.is_alive():
        worker.join(1)
        yield seen["text"] or "Starting the download..."
    if problem:
        error = problem["error"]
        yield (str(error) if isinstance(error, (checkpoints.LoginNeeded, ValueError, InterruptedError))
               else f"The download stopped: {error}. Click the button again to carry on from where it stopped.")
        return
    yield f"Done: {result['path'].name}. Pick it under Model."


def get_offer(index: int, mode: str):
    offer = checkpoints.OFFERS[index]
    if checkpoints.free_space_gb() < offer.size_gb + 1:
        yield gr.skip(), f"Not enough free space: {offer.name} needs about {offer.size_gb + 1:g} GB.", offers_text()
        return
    for message in _fetch(offer.url, offer.file, offer):
        yield gr.skip(), message, gr.skip()
    yield model_list(mode), message, offers_text()


def get_link(link: str, mode: str):
    try:
        url = checkpoints.civitai_link(link)
    except ValueError as error:
        yield gr.skip(), str(error), gr.skip()
        return
    if checkpoints.free_space_gb() < 8:
        yield gr.skip(), "Not enough free space. An SDXL model needs about 7 GB.", gr.skip()
        return
    for message in _fetch(url, ""):
        yield gr.skip(), message, gr.skip()
    yield model_list(mode), message, offers_text()


def civitai_key_saved(key: str) -> str:
    store.remember(civitai_key=(key or "").strip())
    return "CivitAI key saved." if (key or "").strip() else "CivitAI key removed."


def open_models_folder():
    checkpoints.FOLDER.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        os.startfile(checkpoints.FOLDER)
    else:
        subprocess.Popen(["xdg-open", str(checkpoints.FOLDER)])


def models_looked_up(mode: str):
    update = model_list(mode)
    extra = len(MODES) - 2
    return update, (f"Found {extra} SDXL model{'s' if extra != 1 else ''}." if extra else
                    "No SDXL models yet. Download one above, or put a .safetensors checkpoint in the models folder."), \
        offers_text()


# ---------- prompt maker ----------
from writer import LENGTHS, MinorSeen, Writer  # noqa: E402

writer = Writer(engine)
PICTURES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
VIDEOS = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".gif", ".m4v")


def _in_background(work):
    """Run work(note) in a thread; yields its notes, then ("result", value) or ("error", exception)."""
    seen, result = {"text": "", "shown": ""}, {}

    def run():
        try:
            result["value"] = work(lambda text: seen.update(text=text))
        except Exception as error:  # shown to the person
            result["error"] = error

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    while thread.is_alive():
        thread.join(0.7)
        if seen["text"] != seen["shown"]:
            seen["shown"] = seen["text"]
            yield "note", seen["text"]
    yield ("error", result["error"]) if "error" in result else ("result", result.get("value"))


def prompt_made(idea, upload, mode, adult, length, who):
    """Rough idea and/or an uploaded picture or video -> description, Keep out list and (for videos) movement."""
    preset = mode_of(mode)
    path = upload if isinstance(upload, str) else getattr(upload, "name", None)
    kind = Path(path).suffix.lower() if path else ""
    if path and kind not in PICTURES + VIDEOS:
        yield gr.skip(), gr.skip(), gr.skip(), "Upload a picture (PNG, JPG, WEBP) or a video (MP4, MOV, WEBM)."
        return
    voice.worker.stop()  # its graphics memory
    seed = random.randint(0, 2**31 - 1)

    def work(note):
        text, movement = (idea or "").strip(), ""
        if path:
            seen, movement = writer.describe_picture(path, note, video=kind in VIDEOS, adult=bool(adult),
                                                     cast=who == NOBODY)
            check_prompt(seen, True)  # refuses a description that mentions anyone under 18
            text = f"{seen}\n\nExtra wishes: {text}" if text else seen
        if text:
            check_prompt(text, True)
        note("Writing the prompt...")
        made, avoid = writer.write(text, mode, preset.kind, adult, length, scene_only=who != NOBODY, seed=seed,
                                   from_picture=bool(path))
        check_prompt(made, adult)  # the same rules as pressing Generate
        if movement:
            check_prompt(movement, False)  # Make a video re-checks it against the picked image too
        return made, avoid, movement

    try:
        for kind_of, value in _in_background(work):
            if kind_of == "note":
                yield gr.skip(), gr.skip(), gr.skip(), value
            elif kind_of == "error":
                message = str(value) if isinstance(value, (PromptRefused, MinorSeen, ValueError, OSError)) \
                    else f"The prompt maker hit a problem: {value}"
                yield gr.skip(), gr.skip(), gr.skip(), message
            else:
                made, avoid, movement = value
                note = "Written. Edit it if you like, then press Generate."
                if movement and adult:
                    movement = ""
                    note += " The movement for Make a video is left out, because videos are made with 18+ mode off."
                elif movement:
                    note += " The movement went into Make a video."
                yield (made, gr.update(value=avoid) if uses_negative(mode) else gr.skip(),
                       movement or gr.skip(), note)
    finally:
        if preset.checkpoint:  # an SDXL model is loaded: give back the word reader's memory
            writer.let_go()
            engine._shared = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ---------- voice ----------
import voice  # noqa: E402

import engine as _engine_module  # noqa: E402

_engine_module.BEFORE_WORK.append(voice.worker.stop)  # an image or video job frees the voice maker's memory


def voice_panels():
    ready = voice.ready()
    return gr.update(visible=not ready), gr.update(visible=ready)


def voice_set_up():
    try:
        for line in voice.set_up():
            yield line, gr.skip(), gr.skip()
    except Exception as error:  # shown; setup can be run again
        yield str(error), gr.skip(), gr.skip()
        return
    yield line, gr.update(visible=False), gr.update(visible=True)


def voice_kind_chosen(kind):
    return [gr.update(visible=kind == choice) for choice in voice.KINDS]


def _voice_job(script, kind, speaker, style, describe, clip, clip_words, consent, saved, language, adult):
    script = (script or "").strip()
    if not script:
        raise ValueError("Type or paste a script first.")
    check_prompt(script, True)  # nothing about anyone under 18, in any mode
    job = {"text": script, "language": language}
    if kind == voice.KINDS[0]:
        job.update(mode="preset", speaker=voice.SPEAKERS[speaker], instruct=(style or "").strip())
        if job["instruct"]:
            check_prompt(job["instruct"], True)
    elif kind == voice.KINDS[1]:
        describe = (describe or "").strip()
        if not describe:
            raise ValueError("Describe the voice first, for example: calm female narrator, slight Japanese accent.")
        check_prompt(describe, True)
        job.update(mode="design", describe=describe)
    elif kind == voice.KINDS[2]:
        if not clip:
            raise ValueError("Upload or record a clip of the voice first (5 to 20 seconds of clear talking).")
        if not consent:
            raise ValueError("Tick the box to confirm it's your voice, or that the person agreed to it being copied.")
        job.update(mode="clone", clip=clip, clip_words=(clip_words or "").strip())
    else:
        if not saved:
            raise ValueError("Pick a saved voice first, or save one from Describe a voice or Copy a voice.")
        path, words = voice.saved_voice(saved)
        job.update(mode="saved", clip=path, clip_words=words)
    return job


def voice_make(script, kind, speaker, style, describe, clip, clip_words, consent, saved, language, speed, adult):
    try:
        job = _voice_job(script, kind, speaker, style, describe, clip, clip_words, consent, saved, language, adult)
    except (PromptRefused, ValueError, OSError) as error:
        yield gr.skip(), str(error), gr.skip()
        return
    engine.unload()  # the image models step aside; they come back by themselves for the next image
    out = voice.folder() / f"{voice.name_for(script)}.wav"
    job.update(out=str(out), sample_out=str(voice.SAVED / "_last_designed.wav"))
    voice.SAVED.mkdir(exist_ok=True)
    try:
        for message in voice.worker.run(job):
            if "note" in message:
                yield gr.skip(), message["note"], gr.skip()
            elif "progress" in message:
                done, total = message["progress"]
                yield gr.skip(), f"Speaking part {min(done + 1, total)} of {total}..." if done < total \
                    else "Finishing...", gr.skip()
            elif "error" in message:
                yield gr.skip(), f"The voice maker hit a problem: {message['error']}", gr.skip()
                return
            else:
                wav, mp3 = voice.finish(Path(message["done"]), float(speed))
                sample = {"clip": message["sample"], "words": message.get("sample_words", "")} \
                    if message.get("sample") else None
                yield (str(mp3), f"Done: {message['seconds']:g} seconds of speech in "
                       f"{message['took']:.0f} seconds. Saved in {wav.parent} as MP3 and WAV.", sample)
    except RuntimeError as error:
        yield gr.skip(), str(error), gr.skip()


def voice_stop():
    voice.worker.stop()
    return "Stopped."


def voice_saved(name, kind, clip, clip_words, consent, designed):
    try:
        if kind == voice.KINDS[1]:
            if not designed:
                raise ValueError("Make something with the described voice first, then save it.")
            saved = voice.save_voice(name, designed["clip"], designed["words"])
        elif kind == voice.KINDS[2]:
            if not clip or not consent:
                raise ValueError("Upload a clip and tick the permission box first.")
            saved = voice.save_voice(name, clip, clip_words)
        else:
            raise ValueError("Save works for a described voice or a copied voice.")
    except (ValueError, OSError) as error:
        return gr.skip(), str(error)
    return gr.update(choices=voice.saved_names(), value=saved), f"Saved \"{saved}\". Find it under My saved voices."


def voice_deleted(name):
    if not name:
        return gr.skip(), "Pick a saved voice first."
    voice.delete_voice(name)
    return gr.update(choices=voice.saved_names(), value=None), f"Deleted \"{name}\"."
