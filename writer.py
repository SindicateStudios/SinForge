"""Prompt maker: turns a rough idea into a full description and Keep out list.

It uses the language model that already comes with SinForge (Z-Image's Qwen3-4B word reader), so nothing
extra is downloaded. The rules are the same as everywhere else in SinForge: fictional adults only, nothing
that mentions anyone under 18, no sexual images of real people, and with 18+ mode off everyone is dressed.
"""
import json
import re

import torch

from pathlib import Path

ROOT = Path(__file__).resolve().parent
VISION = ROOT / "models" / "vision" / "Qwen3-VL-2B-Instruct"
VISION_SOURCE = "Qwen/Qwen3-VL-2B-Instruct"
_KEEP = ("Before you answer, go through the idea word by word. Every detail in it must be in the prompt: hair colour and "
         "length, eye colour, body, outfit, action, place, time and weather.")
# For uploads, where the person has to be a new one.
_KEEP_PICTURE = ("Before you answer, check that the prompt starts with the art style given, and no other style, and that the place, time, "
                 "weather, light and camera angle are all in it. Follow every extra wish.")
_KEEP_FEATURES = " Any special features the idea lists must be in the prompt too."
_KEEP_NEW = " If the idea gives a made-up person, use that person exactly as described, with the pose."
LENGTHS = ["Full (best)", "150 characters", "77 characters"]
_AGE_CHECK = ("Look at every person or character shown, drawn ones included. Could any of them be under 18, or do any "
              "look like a child or teenager? Answer with one word: YES, NO, or NOBODY if no one is shown.")
_LOOK = ("Describe this picture for an artist who will paint a new, original picture in the same spirit. Cover: the "
         "kind of scene and setting, how many people or things and roughly what they are doing, outfits and colours, "
         "the light, the mood, the camera angle, framing and lens. Describe people only "
         "in general terms (for example 'a woman in her thirties with long dark hair'). Never guess who anyone is, "
         "never give names, and don't copy any text, logos or watermarks. 120 words at most, plain sentences.")
# In 18+ mode only these are asked, so nothing about the person's looks ever reaches the prompt writer.
_PLACE_ONLY = ("Describe only the place and the way this picture is made, as if the people in it had left: the setting, the objects in "
               "it, the weather and time of day, the light, the colours, the mood, the camera angle and framing. Do not "
               "mention any person, animal, body, hair or clothing. 80 words at most, plain sentences.")
_WHO = ("Who is shown? Answer with only one of these: WOMAN, MAN, TWO WOMEN, TWO MEN, WOMAN AND MAN, or NOBODY.")
_POSE_ONLY = ("In under 10 words, what is the main person's pose or action? Only the pose, for example 'sitting on a "
              "railing, holding a cup'. No looks, hair or clothes.")
_LOOKS = re.compile(r"\b(?:wom[ae]n|m[ae]n|girls?|boys?|person|people|characters?|figures?|she|he|her|his|hair\w*|eyes?|"
                    r"faces?|facial|skin|ears?|tails?|body|breasts?|chest|legs?|wear\w*|dress\w*|cloth\w*|outfits?|"
                    r"kimono|yukata|bikini|\w+-haired|blonde?|brunette|redhead)\b", re.I)
# The picture reader is small. Short questions with one answer work much better than one long list.
_ART = {"PHOTO": "Realistic photo", "ANIME": "Anime illustration", "CARTOON": "Cartoon illustration",
        "3D": "3D render", "OIL": "Oil painting", "WATERCOLOUR": "Watercolour painting", "WATERCOLOR": "Watercolour painting",
        "DIGITAL": "Digital painting", "PIXEL": "Pixel art", "DRAWING": "Pencil drawing"}
_ASK_ART = ("What kind of picture is this? Answer with only one of these: PHOTO, ANIME, CARTOON, 3D RENDER, OIL PAINTING, "
            "WATERCOLOUR, DIGITAL PAINTING, PIXEL ART, DRAWING.")
_ASK_FEATURES = ("Does anyone here have animal ears, a tail, horns or wings? If so, list them in under 10 words with the "
                 "animal, for example 'cat ears and a cat tail'. If not, answer NONE.")
_ASK_MOTION = ("These are frames from one short video, in order. In under 25 words, say how the people, the camera and other "
               "things move from the first frame to the last. Only the movement, no looks.")
_ORIGINAL_ADULT = ("The idea below describes an existing picture. Use ONLY its scene, setting, art or photo style, light, "
                   "colours, mood, camera angle and the general pose. Invent a completely new fictional adult (25 or "
                   "older), or use the made-up one it gives. "
                   "Never name anyone, and leave out any text, logos or brands.")
_ORIGINAL = ("The idea below describes an existing picture. Write a prompt for a NEW, ORIGINAL picture inspired by it: keep "
             "the kind of scene, style, composition, light, colours and mood, but change the details (a different "
             "person, different face and hair, a slightly different pose and place) so it is clearly not a copy. "
             "Keep fantasy features such as animal ears, a tail, horns or wings. "
             "Never name anyone, and leave out any text, logos or brands.")

_RULES = """Rules you always follow:
- Everyone is a fictional adult aged 25 or older. Never describe anyone as a child, teen, schoolgirl, or young-looking.
- Never name or describe a real person, celebrity or influencer.
- {nudity}
- Call people "adult woman", "adult man" or "adult person", not "girl" or "boy". A bunny girl is "an adult woman with rabbit ears and a fluffy tail". In tags, "1girl" is fine when "mature female, adult" follows it.
- Keep every detail the idea gives. If it names an outfit, describe only that outfit: never add other clothes under, over or with it.
- Only describe what can be seen. No story, no feelings the camera can't show, no lists of rules."""
_SAFE = "Everyone is fully clothed. No nudity, no underwear, nothing see-through, nothing sexual."
_ADULT = ("Tasteful adult nudity and lingerie are allowed when the idea asks for them. Describe bodies plainly and "
          "artistically. Never describe sexual acts or genitals in close-up.")

_STYLES = {
    "z-image": ("Write ONE detailed paragraph in full sentences, 60 to 120 words: who or what, what they are doing, "
                "where, what they wear, the light, the camera angle and lens. Put the most important thing first. "
                "Say where things are (left, behind, in the foreground). Use exact colours and numbers."),
    "photo": ("Write ONE paragraph, 40 to 70 words, in short clear phrases for a realistic photo model: subject first, "
              "then outfit, pose, place, light, camera and lens. Start with \"Realistic photo of\"."),
    "anime": ("Write comma-separated tags for an anime model, 30 to 50 tags, starting with "
              "\"masterpiece, best quality, amazing quality, very aesthetic, absurdres\", then the number of people "
              "(for example 1girl, solo), hair, eyes, outfit, pose, expression, place, light and camera tags."),
}
_AVOIDS = {
    "z-image": "blurry, low quality, bad anatomy, extra fingers, deformed hands, distorted face, watermark, text, logo",
    "photo": "cartoon, anime, 3d render, blurry, low quality, bad anatomy, extra fingers, watermark, text, logo",
    "anime": ("lowres, worst quality, low quality, bad anatomy, bad hands, extra fingers, missing fingers, "
              "watermark, text, logo, signature"),
}


def style_for(model: str, kind: str, sampler_steps: int = 0) -> str:
    """Which way of writing suits a model: Z-Image likes long sentences, anime checkpoints like tags."""
    if kind == "z-image":
        return "z-image"
    name = model.lower()
    if any(word in name for word in ("illustrious", "anime", "pony", "noob", "cute", "yuki", "waifu", "hentai")):
        return "anime"
    return "photo"


def instructions(style: str, adult: bool, length: str, scene_only: bool) -> str:
    parts = ["You write image prompts for an image generator. Reply with JSON only, like "
             '{"prompt": "...", "avoid": "..."}. "avoid" lists things to keep out of the image, comma-separated, '
             "under 25 words.", _STYLES[style], _RULES.format(nudity=_ADULT if adult else _SAFE)]
    if scene_only:
        parts.append("The person's looks (face, hair, body) are added separately, so describe only the outfit, pose, "
                     "place, light and camera. Refer to the person as \"she\", \"he\" or \"they\".")
    if length != LENGTHS[0]:
        limit = int(length.split()[0])
        parts.append(f"The prompt must be at most {limit} characters including spaces. Keep only the most important "
                     "words. The avoid list must also be at most that many characters.")
    return "\n\n".join(parts)


def _clip(text: str, limit: int) -> str:
    """Cut at a comma or space so the text fits the limit."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    for mark in (", ", ". ", " "):
        if mark in cut:
            cut = cut[: cut.rfind(mark)]
            break
    return cut.rstrip(" ,.")


def parse(reply: str, style: str) -> tuple[str, str]:
    """The model's JSON, or as much of it as can be read."""
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S).strip()
    match = re.search(r"\{.*\}", reply, flags=re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            return str(data.get("prompt", "")).strip(), str(data.get("avoid", "")).strip() or _AVOIDS[style]
        except json.JSONDecodeError:
            pass
    found = re.search(r'"prompt"\s*:\s*"(.+?)"', reply, flags=re.S)
    if found:
        avoid = re.search(r'"avoid"\s*:\s*"(.+?)"', reply, flags=re.S)
        return found.group(1).strip(), avoid.group(1).strip() if avoid else _AVOIDS[style]
    return reply.strip().strip('"'), _AVOIDS[style]


class MinorSeen(ValueError):
    pass


def video_frames(path: str, count: int = 6):
    """A few frames spread through a video."""
    import imageio
    from PIL import Image

    reader = imageio.get_reader(path)
    try:
        total = reader.count_frames()
    except Exception:
        total = 0
    picks = [round(i * (max(total, 1) - 1) / (count - 1)) for i in range(count)] if total > count else range(count)
    frames = []
    for index in picks:
        try:
            frames.append(Image.fromarray(reader.get_data(index)).convert("RGB"))
        except Exception:  # past the real end of the video
            break
    reader.close()
    if not frames:
        raise ValueError("That video couldn't be read. Try an MP4.")
    return frames


def without_looks(text: str, mark: str = r"(?<=[.!?])\s+") -> str:
    """Drops every sentence that says anything about a person."""
    return " ".join(part for part in re.split(mark, text) if part.strip() and not _LOOKS.search(part)).strip()


def art_style(answer: str) -> str:
    return next((name for word, name in _ART.items() if word in answer.upper()), "Digital painting")


def finish(prompt: str, idea: str, style: str, features: bool) -> str:
    """Makes sure a prompt from an upload has the upload's art style and special features, whatever the writer did."""
    prompt = re.sub(r"^\W*art style\s*:\s*", "", prompt, flags=re.I)
    art = re.search(r"^Art style: (.+)\.$", idea, flags=re.M)
    if art and style == "z-image" and art[1].split()[0].lower() not in prompt[:60].lower():
        prompt = f"{art[1]}. {prompt}"
    kept = re.search(r"^Special features to keep: (.+)\.$", idea, flags=re.M)
    if kept and features:
        parts = [part.strip() for part in re.split(r",|\band\b", kept[1]) if part.strip()]
        missing = [part for part in parts if part.split()[-1].lower().rstrip("s") not in prompt.lower()]
        if missing:
            extra = " and ".join(missing)
            prompt = f"{prompt.rstrip(' ,')}, {extra}" if style == "anime" else \
                f"{prompt.rstrip(' .')}. The main character has {extra}."
    return prompt


def new_people(who: str) -> str:
    """Made-up adults for an 18+ prompt based on an upload. Nothing comes from the upload except man, woman and how many."""
    import people

    who = who.upper()
    if "NOBODY" in who or "NONE" in who:
        return ""
    women = len(re.findall(r"\bWOM[AE]N\b", who)) * (2 if "TWO WOMEN" in who else 1)
    men = len(re.findall(r"\bM[AE]N\b", who)) * (2 if "TWO MEN" in who else 1)
    cast = [people.WOMAN] * women + [people.MAN] * men or [people.WOMAN]
    return " And ".join(people.describe(gender, *people.surprise(gender)) for gender in cast[:2])


def picture_processor(folder: Path):
    """Prepares pictures for the picture reader. The usual loader also sets up a video part that needs one more
    library (torchvision). Videos are read as still frames here, so that part is left out."""
    from transformers import AutoTokenizer
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

    class PictureProcessor(Qwen3VLProcessor):
        def check_argument_for_proper_class(self, name, value):
            return type(value) if name == "video_processor" else super().check_argument_for_proper_class(name, value)

    template = json.loads((folder / "chat_template.json").read_text(encoding="utf-8"))["chat_template"]
    return PictureProcessor(
        image_processor=Qwen2VLImageProcessorPil.from_pretrained(folder, local_files_only=True),
        tokenizer=AutoTokenizer.from_pretrained(folder, local_files_only=True),
        video_processor=None, chat_template=template)


class Writer:
    """Wraps the word reader SinForge already has so it can also write."""

    def __init__(self, engine):
        self.engine = engine
        self._model = None
        self._from = None  # which loaded word reader it was built on

    def _language_model(self):
        from transformers import GenerationConfig, Qwen3ForCausalLM

        shared = self.engine._load_shared()
        encoder, tokenizer = shared["text_encoder"], shared["tokenizer"]
        if self._model is None or self._from is not encoder:
            # The word reader is the whole of Qwen3-4B except its last layer, and that layer is the same table
            # as its first (tied weights), so it can write without loading anything new.
            with torch.device("meta"):
                model = Qwen3ForCausalLM(encoder.config)
            model.model = encoder
            model.lm_head.weight = encoder.embed_tokens.weight
            ends = [tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id]
            ends = [end for end in ends if isinstance(end, int) and end != tokenizer.unk_token_id] or [0]
            model.generation_config = GenerationConfig(
                do_sample=True, temperature=0.7, top_p=0.9, top_k=20, repetition_penalty=1.05,
                eos_token_id=ends, pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else ends[0])
            model.eval()
            self._model, self._from = model, encoder
        return self._model, tokenizer

    def describe_picture(self, path: str, on_note=None, video: bool = False, adult: bool = False,
                         cast: bool = True) -> tuple[str, str]:
        """What an uploaded picture or video shows, in general terms, using a small vision model (about 4 GB,
        downloaded the first time). Returns (description, movement). The image models are let go first.
        With `adult`, only the place, style and pose are read, and the people are made up (`cast`)."""
        from transformers import Qwen3VLForConditionalGeneration

        complete = VISION / "download-complete.txt"  # written last, so an interrupted download carries on
        if not complete.is_file():
            import checkpoints
            from fetching import fetch

            with checkpoints._online():
                fetch(VISION_SOURCE, VISION, on_note or print, "the picture reader", 4.3)
        if on_note:
            on_note("Looking at the picture...")
        self.engine.unload()
        self.let_go()
        cuda = torch.cuda.is_available() and self.engine.device == "cuda"
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            VISION, dtype=torch.bfloat16 if cuda else torch.float32, device_map={"": 0} if cuda else None,
            local_files_only=True)
        processor = picture_processor(VISION)
        try:
            from PIL import Image

            if video:
                frames = video_frames(path)
                size = (512, 512)
            else:
                frames = [Image.open(path).convert("RGB")]
                size = (1024, 1024)
            for frame in frames:
                frame.thumbnail(size)

            def ask(question: str, room: int) -> str:
                messages = [{"role": "user", "content": [*({"type": "image", "image": frame} for frame in frames),
                                                         {"type": "text", "text": question}]}]
                inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                       return_dict=True, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    out = model.generate(**inputs, max_new_tokens=room, do_sample=False)
                return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

            # Its own question, asked first. Anything but a clear no is treated as a yes.
            if not re.match(r"\W*(NO|NOBODY)\b", ask(_AGE_CHECK, 8), flags=re.I):
                raise MinorSeen("That upload looks like it may show someone under 18, so SinForge won't use it.")
            art = art_style(ask(_ASK_ART, 8))
            if adult:
                pose = without_looks(ask(_POSE_ONLY, 30), r"(?<=[.!?,;])\s+").rstrip(" .,;")
                someone = new_people(ask(_WHO, 8)) if cast else ""
                parts = [f"Art style: {art}.", without_looks(ask(_PLACE_ONLY, 180)), someone and f"In it: {someone}", pose and f"Pose: {pose}."]
                return "\n".join(part for part in parts if part), ""
            reply = ask(_LOOK, 260)
            features = ask(_ASK_FEATURES, 24).strip(" .'\"")
            movement = ask(_ASK_MOTION, 60) if video else ""
        finally:
            model = None
            import gc

            gc.collect()
            if cuda:
                torch.cuda.empty_cache()
        if features and not re.match(r"\W*(NONE|NO)\b", features, flags=re.I):
            reply += f"\nSpecial features to keep: {features}."
        reply = f"Art style: {art}.\n{reply}"
        return reply, movement

    def write(self, idea: str, model: str, kind: str, adult: bool, length: str = LENGTHS[0],
              scene_only: bool = False, seed: int | None = None, from_picture: bool = False) -> tuple[str, str]:
        idea = (idea or "").strip()
        if not idea:
            raise ValueError("Type a rough idea first, for example: bunny girl relaxing in an onsen at night.")
        style = style_for(model, kind)
        system = instructions(style, adult, length, scene_only)
        if from_picture:
            system += "\n\n" + (_ORIGINAL_ADULT if adult else _ORIGINAL)
        language_model, tokenizer = self._language_model()
        remind = _KEEP if not from_picture else _KEEP_PICTURE + (_KEEP_NEW if adult else _KEEP_FEATURES)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": f"Idea: {idea}\n\n{remind}"}]
        try:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
        except TypeError:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if seed is not None:
            torch.manual_seed(seed)
        with torch.no_grad(), self.engine.reader_on_card():
            inputs = tokenizer(text, return_tensors="pt").to(language_model.model.embed_tokens.weight.device)
            out = language_model.generate(**inputs, max_new_tokens=420)
        reply = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        prompt, avoid = parse(reply, style)
        if not prompt:
            raise ValueError("The prompt maker didn't come up with anything. Try again or reword the idea.")
        if from_picture:
            prompt = finish(prompt, idea, style, features=not adult and not scene_only)
        if length != LENGTHS[0]:
            limit = int(length.split()[0])
            prompt, avoid = _clip(prompt, limit), _clip(avoid, limit)
        return prompt, avoid

    def let_go(self):
        self._model = self._from = None
