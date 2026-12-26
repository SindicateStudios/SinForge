"""The randomizer. Word lists, and [words in brackets] that turn into a random pick for each image."""
import random
import re

import people
import store
from safety import PromptRefused, check_prompt

FILE = store.ROOT / "my_words.json"
WOMAN, MAN, TWO, SCENE = "A woman", "A man", "Two women", "A place, no people"
TRANS_WOMAN, TRANS_MAN, NON_BINARY = "A trans woman", "A trans man", "A non-binary person"
SUBJECTS = [WOMAN, MAN, TRANS_WOMAN, TRANS_MAN, NON_BINARY, TWO, SCENE]
GENDER = {WOMAN: people.WOMAN, MAN: people.MAN, TRANS_WOMAN: people.TRANS_WOMAN, TRANS_MAN: people.TRANS_MAN,
          NON_BINARY: people.NON_BINARY, TWO: people.WOMAN}
SUBJECT = {gender: subject for subject, gender in GENDER.items() if subject != TWO}
_MEN = (MAN, TRANS_MAN)
_TURNED = ("behind", "profile", "side-on", "looking back", "toward the camera", "at the camera", "back to back",
           "face to face")
BARE = ["Mix of all", "Lingerie", "Topless", "Nude"]

_AGES = [25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 38, 42]

# {their}, {them} and {they} follow whoever the prompt is about.
LISTS = {
    "woman": ["slim", "athletic", "curvy, busty", "petite", "tall, long-legged", "full-figured", "toned",
              "hourglass-figured", "soft-figured", "slim, very busty"],
    "man": ["lean", "athletic", "muscular", "broad-shouldered", "slim", "stocky", "tall", "tattooed"],
    "hair": ["long straight black hair", "wavy chestnut-brown hair", "a short black bob", "long platinum blonde hair",
             "shoulder-length auburn hair", "a messy bun with loose strands", "a high ponytail", "tight natural curls",
             "long braids", "a pastel pink bob", "short silver hair", "honey-blonde beach waves",
             "a dark pixie cut", "half-up dark hair with a red ribbon", "deep red wavy hair", "wet, slicked-back hair"],
    "hair (man)": ["short black hair", "messy brown hair", "a shaved head and short beard", "long hair tied back",
                   "a neat fade", "curly dark hair", "grey-streaked hair and stubble", "bleached blond hair"],
    "outfit": ["an oversized knitted sweater and shorts", "a silk slip dress", "a white shirt and jeans",
               "a light summer dress", "a gaming hoodie and thigh-high socks", "a patterned summer yukata",
               "a black leather jacket and ripped jeans", "a red evening gown with a high slit", "a red bikini",
               "a white one-piece swimsuit", "a crop top and denim shorts", "fitted yoga leggings and a sports top",
               "a tailored black suit", "a cyberpunk jacket with glowing trim", "a traditional Thai silk dress",
               "a trench coat and boots", "a sequined party dress", "a football shirt and shorts"],
    "outfit (man)": ["a white shirt with rolled sleeves", "a black leather jacket and jeans", "a tailored navy suit",
                     "a hoodie and cargo trousers", "a linen shirt and shorts", "a plain white t-shirt and jeans",
                     "a long dark coat", "gym clothes", "a floral holiday shirt", "a cyberpunk jacket with glowing trim"],
    "lingerie": ["black lace lingerie", "red satin lingerie", "sheer white lingerie", "a black lace bodysuit",
                 "a satin corset and stockings", "a loosely tied silk robe, slipping off one shoulder",
                 "an open white shirt over lace lingerie", "deep green velvet lingerie", "a sheer black negligee"],
    "topless": ["topless, in lace panties", "topless, in unbuttoned jeans", "topless, with a silk robe around {their} waist",
                "topless, one arm across {their} chest", "topless, in black stockings", "topless, in a towel at {their} hips"],
    "nude": ["completely nude, relaxed and natural", "nude, a white sheet draped loosely across {their} hips",
             "nude, with shadows tracing {their} body", "nude, wearing only a thin gold necklace",
             "nude, water droplets on {their} skin", "nude, skin glowing with light oil",
             "nude, wrapped in sheer fabric", "nude, in only high heels"],
    "bare (man)": ["shirtless, in jeans", "shirtless, in black boxer briefs", "in an open white shirt",
                   "nude, a towel held at {their} hips", "nude, seen from behind", "nude, with shadows covering {them}"],
    "pose": ["standing side-on, looking back over {their} shoulder", "sitting and leaning back on both hands, legs crossed",
             "lying on {their} stomach, propped on {their} elbows, ankles crossed behind {them}",
             "kneeling upright, both hands in {their} hair", "reclining on {their} side, head resting on one hand",
             "sitting on the floor, leaning against the wall, one knee drawn up", "walking toward the camera",
             "standing with one arm raised against the wall", "sitting curled up, arms around {their} legs",
             "seen from behind, face turned in profile", "stretching with both arms overhead",
             "leaning forward on a railing", "sitting sideways in an armchair", "lying on {their} back, one arm above {their} head",
             "standing with hands on hips", "laughing, mid-step, hair moving"],
    "pose (two)": ["sitting side by side, one resting her head on the other's shoulder", "standing back to back",
                   "lying side by side, looking up at the camera", "sitting face to face, laughing",
                   "one standing behind the other, arms around her waist", "leaning on a railing next to each other",
                   "reclining at opposite ends, legs stretched out between them", "walking arm in arm toward the camera"],
    "place": ["a quiet hotel room high above a city at night", "a sunlit bedroom with white linen sheets",
              "a Japanese ryokan room with tatami and paper screens", "a marble bathroom with a steaming freestanding tub",
              "a small apartment with a glowing gaming setup", "a wooden beach villa with the doors open to the sea",
              "a plain photo studio with a dark painted backdrop", "a traditional wooden sauna with light steam",
              "a private outdoor hot spring at dusk, mist over the water", "a dim, old-fashioned lounge with a velvet sofa",
              "a rooftop pool above a neon city", "a tropical waterfall and green pool", "an old library with tall shelves",
              "a loft with brick walls and huge windows", "a private balcony over a tropical bay", "a penthouse at sunset",
              "a desert camp with rugs and lanterns", "a snowy cabin with a fireplace", "a hidden beach between cliffs",
              "a greenhouse full of tropical plants"],
    "public place": ["a rainy neon street in Tokyo", "a night market in Bangkok", "a beach road at sunset",
                     "a ramen bar with red lanterns", "an empty subway platform", "a busy arcade full of glowing machines",
                     "a floating market at dawn", "a mountain temple in autumn", "a jazz bar with blue smoke-like haze",
                     "a 1970s diner at midnight", "a flower field under big clouds", "a train window seat in the rain"],
    "scene": ["a flooded city with ships moored to skyscrapers", "a dragon's treasure vault lit by torches",
              "an abandoned shopping mall overgrown with plants", "a neon alley with noodle stalls in the rain",
              "an endless empty hallway with humming yellow lights", "a floating island with waterfalls",
              "a lighthouse in a violent storm", "a quiet Thai temple at dawn, mist over the river",
              "a cyberpunk harbour full of cargo drones", "a drive-in cinema showing a monster movie",
              "a ruined cathedral with trees growing inside", "a mountain village under the northern lights",
              "a beach bar at sunset with string lights", "an underwater city behind glass domes",
              "a desert highway with a glowing motel sign", "a snow-covered shrine with red gates"],
    "light": ["soft window light from the left, gentle shadows", "warm lamplight with deep shadows behind",
              "pink and blue neon light", "low golden sunset light with a bright rim", "cool early-morning light",
              "a single soft studio light from above, dark background", "flickering candlelight", "moonlight and deep blue shadows",
              "hard midday sun with crisp shadows", "light through blinds, thin stripes of shadow",
              "hazy backlight with glowing dust", "red light from a neon sign"],
    "mood": ["a calm, confident gaze at the viewer", "a soft, teasing smile", "a dreamy look off to one side",
             "eyes closed, peaceful", "a playful grin", "a serious, intense stare", "a surprised laugh", "a shy half-smile"],
    "camera": ["Full body in frame, eye-level view", "Framed from the thighs up, 85mm lens, shallow depth of field",
               "Framed from the waist up, soft blurred background", "Wide shot with plenty of the setting visible",
               "Low angle looking up, 35mm lens", "High angle looking down", "Close portrait, 100mm lens, sharp eyes",
               "Seen through a doorway, like a film still"],
    "wide camera": ["Wide establishing shot, 24mm lens", "Aerial view", "Low angle, dramatic sky", "Long lens, layered distance",
                    "Centred, symmetrical view", "Seen from inside a dark doorway"],
    "look": ["Photo", "35mm film photo with light grain", "Cinematic film still", "Glossy magazine photo",
             "Black and white photo", "Semi-realistic digital painting", "Anime-style illustration", "Oil painting",
             "Retro 1970s film poster art", "Detailed 3D render", "Watercolour painting", "Comic book art"],
    "colour": ["red", "black", "white", "navy blue", "emerald green", "gold", "silver", "pink", "purple", "orange", "teal"],
}

# What the panel offers, and the lists that belong to each choice.
PARTS = ["Person", "Hair", "Outfit", "Pose", "Place", "Light", "Expression", "Camera", "Art style"]
USUAL = [part for part in PARTS if part != "Art style"]

# What can be written in a prompt, and what people can add to: name, what it means.
TOKENS = {"person": "person", "body": "body", "hair": "hair", "outfit": "outfit", "pose": "pose", "place": "place", "light": "light",
          "mood": "mood", "camera": "camera", "look": "look", "colour": "colour", "color": "colour", "scene": "scene",
          "lingerie": "lingerie", "topless": "topless", "nude": "nude"}
OWN = ["place", "scene", "outfit", "pose", "body", "hair", "light", "mood", "camera", "look", "colour", "lingerie", "topless", "nude"]
_TOKEN = re.compile(r"\[\s*(" + "|".join(TOKENS) + r")\s*\]", re.IGNORECASE)
_HE = re.compile(r"\b(?:man|men|guy|male|he|his|him|boyfriend|husband)\b", re.IGNORECASE)
_TWO = re.compile(r"\b(?:two|both|three) (?:\w+ ){0,3}(?:women|girlfriends|friends|models|men)\b", re.IGNORECASE)
_WORDS = {"her": ("her", "her", "she"), "his": ("his", "him", "he"), "their": ("their", "them", "they")}


# ---------- your own words ----------
def mine() -> dict:
    """{"place": {"words": [...], "only": False}}"""
    return store._read(FILE)


def save_mine(name: str, text: str, only: bool) -> int:
    words = list(dict.fromkeys(" ".join(line.split()) for line in (text or "").splitlines() if line.strip()))
    for word in words:
        check_prompt(word, True)  # the rules hold for these too
    everything = mine()
    if words:
        everything[name] = {"words": words, "only": bool(only)}
    else:
        everything.pop(name, None)
    store._write(FILE, everything)
    return len(words)


def _allowed(word: str, adult: bool) -> bool:
    try:
        check_prompt(word, adult)
        return True
    except PromptRefused:
        return False


class Bag:
    """Draws from a list like a shuffled deck, so nothing comes back until everything has had a turn."""

    def __init__(self, adult: bool, bare: str = BARE[0]):
        self._adult, self._bare, self._left, self._mine = adult, bare, {}, mine()

    def options(self, name: str, base: str | None = None) -> list[str]:
        """`name` is the list, `base` the one its extra words are saved under."""
        own = self._mine.get(base or name, {})
        words = [word for word in own.get("words", []) if _allowed(word, self._adult)]
        return words if words and own.get("only") else [*LISTS.get(name, []), *words]

    def draw(self, name: str, base: str | None = None) -> str:
        if not self._left.get(name):
            self._left[name] = random.sample(deck := self.options(name, base), len(deck))
        return self._left[name].pop()

    # ---------- one part at a time ----------
    def body(self, man: bool) -> str:
        return self.draw("man") if man else self.draw("woman", "body")

    def person(self, gender: str) -> str:
        build = self.body(gender in (people.MAN, people.TRANS_MAN, people.NON_BINARY))
        return (f"{build} {random.choice(_AGES)}-year-old {random.choice(people.HERITAGE)} {people.NOUNS[gender]}")

    def outfit(self, man: bool) -> str:
        """Always starts with a word that follows a person: wearing, topless, nude."""
        if not self._adult:
            return "wearing " + self.draw("outfit (man)" if man else "outfit", "outfit")
        if man:
            return self.draw("bare (man)")
        kind = random.choice(["lingerie", "topless", "nude"]) if self._bare == BARE[0] else self._bare.lower()
        picked = self.draw(kind)
        return f"wearing {picked}" if kind == "lingerie" else picked

    def part(self, part: str, subject: str) -> str:
        man, scene, two = subject in _MEN, subject == SCENE, subject == TWO
        if subject == NON_BINARY and part in ("Hair", "Outfit"):
            man = random.random() < 0.5
        if part == "Person":
            someone = self.person(GENDER.get(subject, people.WOMAN))
            return f"{someone} and a {self.person(people.WOMAN)}" if two else someone
        if part == "Hair":
            if two:
                return f"{self.draw('hair')} and {self.draw('hair')}"
            return self.draw("hair (man)" if man else "hair", "hair")
        if part == "Outfit":
            return self.outfit(man)
        if part == "Pose":
            return self.draw("pose (two)") if two else self.draw("pose")
        if part == "Place":
            if scene:
                return self.draw("scene")
            # Nobody is undressed in the street.
            return self.draw("place") if self._adult or random.random() < 0.6 else self.draw("public place", "place")
        if part == "Camera" and scene:
            return self.draw("wide camera", "camera")
        return self.draw({"Light": "light", "Expression": "mood", "Camera": "camera", "Art style": "look"}[part])


def _speak(text: str, whose: str) -> str:
    their, them, they = _WORDS[whose]
    return text.replace("{their}", their).replace("{them}", them).replace("{they}", they)


def _article(text: str) -> str:
    return re.sub(r"\b([Aa]) (?=[aeiouAEIOU8]|11|18|hour)", lambda m: ("An " if m[1] == "A" else "an "), text)


# ---------- [words] in a prompt ----------
def has_tokens(text: str) -> bool:
    return bool(_TOKEN.search(text or ""))


def fill(text: str, bag: Bag) -> str:
    """Swap every [word] for a random pick."""
    man = bool(_HE.search(text)) and not re.search(r"\bwom[ae]n\b", text, re.IGNORECASE)
    two = bool(_TWO.search(text))
    whose = "their" if two or re.search(r"\bnon-?binary\b", text, re.IGNORECASE) else "his" if man else "her"

    def swap(match):
        name = TOKENS[match[1].lower()]
        if name == "person":
            return bag.person(people.gender_of(_TOKEN.sub("", text)) if man or "trans" in text.lower() or whose == "their"
                              else people.WOMAN)
        if name == "body":
            return bag.body(man)
        if name == "outfit":
            return bag.outfit(man)
        if name == "pose" and two:
            return bag.draw("pose (two)")
        if name in ("lingerie", "topless", "nude") and not bag._adult:
            raise PromptRefused(f"[{name}] needs 18+ mode. Turn it on, or use [outfit].")
        return bag.draw({"hair": "hair (man)"}.get(name, name) if man else name, name)

    return _article(_speak(_TOKEN.sub(swap, text), whose))


# ---------- whole prompts ----------
def roll(subject: str, shuffled: list[str], kept: dict, bag: Bag, has_character: bool = False,
         has_style: bool = False, preset: str = "", framed: bool = False,
         facing: list | None = None, placed: bool = False) -> tuple[str, dict]:
    """A complete random prompt. Parts that aren't in `shuffled` stay as they were in `kept`."""
    picks = {}
    for part in PARTS:
        before = (kept or {}).get(f"{subject}|{part}")
        still_fine = before and _allowed(_speak(before, "her"), bag._adult)
        picks[part] = before if part not in shuffled and still_fine else bag.part(part, subject)
    if facing:  # the person chose a side, so the pose mustn't ask for another one
        for _ in range(40):
            if not any(word in picks["Pose"] for word in _TURNED):
                break
            picks["Pose"] = bag.part("Pose", subject)
    if preset and subject not in (TWO, SCENE):  # match the words to the stick figure
        picks["Pose"] = preset[0].lower() + preset[1:]
    start = "Photo"
    if "Art style" in shuffled and not has_style:
        start = picks["Art style"]
    if subject == SCENE:
        text = f"{start} of {picks['Place']}. {picks['Light'].capitalize()}. {picks['Camera']}."
        text = text.replace(f" {picks['Camera']}.", "") if framed else text
    else:
        whose, they = {MAN: ("his", "He has"), TRANS_MAN: ("his", "He has"), TWO: ("their", "Both have"),
                       NON_BINARY: ("their", "They have")}.get(subject, ("her", "She has"))
        if has_character and subject != TWO:
            who = _WORDS[whose][1]
        elif subject == TWO:
            first, second = picks["Hair"].rsplit(" and ", 1) if picks["Hair"].count(" and ") == 1 else (picks["Hair"], "")
            who = f"two women together, a {picks['Person']}, one with {first}" + (f", the other with {second}" if second else "")
        else:
            who = f"a {picks['Person']} with {picks['Hair']}"
        wearing = picks["Outfit"] if subject != TWO else f"both {picks['Outfit']}"
        turned = any(word in picks["Pose"] for word in ("from behind", "in profile")) or \
            any(name in ("Facing away", "Three-quarter back") for name in facing or [])
        camera = "" if framed else f" {picks['Camera']}."
        pose = "" if placed else f" {picks['Pose']},"
        mood = "" if turned else f"{they} {picks['Expression']}. ".replace(" eyes closed", f" {whose} eyes closed")
        text = (f"{start} of {who},{pose} {wearing}. The setting is {picks['Place']}. {mood}"
                f"{picks['Light'].capitalize()}.{camera}")
        text = _speak(text, whose)
    return _article(text), {**(kept or {}), **{f"{subject}|{part}": pick for part, pick in picks.items()}}
