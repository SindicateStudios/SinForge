"""The character maker: choices that are turned into a description of one adult."""
import random

ANY = "Any"
WOMAN, MAN, TRANS_WOMAN, TRANS_MAN, NON_BINARY = "Woman", "Man", "Trans woman", "Trans man", "Non-binary"
GENDERS = [WOMAN, MAN, TRANS_WOMAN, TRANS_MAN, NON_BINARY]
NOUNS = {WOMAN: "woman", MAN: "man", TRANS_WOMAN: "trans woman", TRANS_MAN: "trans man",
         NON_BINARY: "androgynous non-binary person"}
YOUNGEST = 25

HERITAGE = ["Thai", "Japanese", "Korean", "Vietnamese", "Filipino", "Chinese", "Indian", "Brazilian", "Mexican",
            "Colombian", "Italian", "Spanish", "French", "Greek", "Swedish", "Ukrainian", "Irish", "Black American",
            "Nigerian", "Ethiopian", "Moroccan", "Lebanese", "Hawaiian", "Australian"]

# The waist, arms and face are spelled out, or the model makes the whole body heavier along with the bust.
BODIES = {
    "Slim": "a slim, slender body, slim face, slender arms, flat stomach and narrow waist",
    "Petite": "a short, petite adult body with slender arms and a narrow waist",
    "Athletic": "a lean, athletic body with toned arms and a firm, flat stomach",
    "Hourglass": "an hourglass figure with a slim face, slender arms, flat stomach, very narrow waist and wide hips",
    "Curvy": "a curvy body with soft hips and thighs and a defined waist",
    "Average": "an average, natural body",
    "Muscular": "a strongly muscular body with defined shoulders, arms and stomach",
    "Broad": "a broad-shouldered, solid body with a thick chest",
    "Plus-size": "a plus-size body with a full stomach, arms and thighs",
    "Tall and long-legged": "a tall, long-legged, slender body",
}
BUSTS = {"Flat": "a flat chest", "Small": "a small bust", "Medium": "a medium bust", "Large": "a large, full bust",
         "Very large": "a very large, heavy, round bust",
         "Enormous": "a huge, heavy, round bust",
         "Gigantic": "a gigantic, massive, heavy bust in exaggerated proportions",
         "Comically huge": "an absurdly gigantic, colossal, massive, heavy bust in wildly exaggerated proportions"}
# Comparisons ("bigger than her head", "like beach balls") make it draw a second person, or actual beach balls.
# Tested wording: "slender body" and "flat stomach" shrink a big bust again, and "voluptuous" adds weight everywhere.
BIG = ("Very large", "Enormous", "Gigantic", "Comically huge")
WITH_BIG_BUST = {  # what goes before the age, and after the bust
    ANY: ("slim", "a tiny waist, slender arms and a slim face"),
    "Slim": ("slim", "a tiny waist, slender arms and a slim face"),
    "Petite": ("slim, petite", "a tiny waist, slender arms and a slim face"),
    "Athletic": ("slim, athletic", "a tiny waist, toned arms and a slim face"),
    "Hourglass": ("slim", "a tiny waist, wide hips, slender arms and a slim face"),
    "Tall and long-legged": ("slim, tall, long-legged", "a tiny waist, slender arms and a slim face"),
}
HIPS = {"Narrow": "narrow hips", "Average": "", "Wide": "wide hips and a round bottom",
        "Very wide": "very wide hips, thick thighs and a big, round bottom"}
SKIN = ["fair", "light", "golden", "olive", "tan", "brown", "deep brown", "dark"]
EYES = ["dark brown", "light brown", "hazel", "green", "blue", "grey", "amber"]
HAIR_COLOURS = ["black", "dark brown", "chestnut-brown", "honey-blonde", "platinum blonde", "auburn", "deep red",
                "silver", "pastel pink", "blue"]
HAIR = ["long straight", "long wavy", "shoulder-length", "short bob", "pixie cut", "curly", "tight natural curls",
        "braids", "high ponytail", "messy bun", "short and messy", "neat fade", "shaved head"]
EXTRAS = ["freckles", "glasses", "tattoos on both arms", "a small nose ring", "a mole under the left eye", "dimples",
          "high cheekbones", "full lips", "a strong jaw", "a short beard", "light stubble", "a scar on one eyebrow"]
_BEARD = {"a short beard", "light stubble"}


def has_bust(gender: str) -> bool:
    return gender not in (MAN, TRANS_MAN)


def describe(gender, age, heritage, body, bust, hips, skin, eyes, hair, hair_colour, extras) -> str:
    """Anything left on Any is left out. Dropdowns also take typed words, which are used as they are."""
    def said(value):
        return "" if not value or value == ANY else str(value).strip()

    who = f"{max(YOUNGEST, int(age or YOUNGEST))}-year-old {said(heritage)} {NOUNS[gender]}".replace("  ", " ")
    big = has_bust(gender) and bust in BIG
    if big:  # this order keeps the rest of the body slim
        before, after = WITH_BIG_BUST.get(said(body) or ANY, ("", BODIES.get(body, said(body))))
        parts = [f"{before} {who} with {BUSTS[bust]}".strip(), after]
    else:
        parts = [who]
    # Body first: what comes early counts for more.
    if not big:
        if has_bust(gender) and said(bust):
            parts.append(BUSTS.get(bust, said(bust)))
        if said(body):
            parts.append(BODIES.get(body, said(body)))
    if said(hips) and HIPS.get(hips, said(hips)):
        parts.append(HIPS.get(hips, said(hips)))
    if said(skin):
        parts.append(f"{said(skin)} skin")
    if said(eyes):
        parts.append(f"{said(eyes)} eyes")
    colour, cut = said(hair_colour), said(hair)
    if cut in ("shaved head", "pixie cut", "short bob", "high ponytail", "messy bun", "neat fade"):
        parts.append(f"a {cut}" if cut == "shaved head" or not colour else f"a {colour} {cut}")
    elif cut == "short and messy":
        parts.append(f"short, messy {colour} hair".replace("  ", " "))
    elif cut in ("tight natural curls", "braids"):
        parts.append(f"{colour} {cut}".strip())
    elif cut or colour:
        parts.append(f"{cut} {colour} hair".strip().replace("  ", " "))
    parts += list(extras or [])
    return ", ".join(parts)


def surprise(gender) -> tuple:
    """Random choices in the order the form has them, after the gender."""
    masculine = gender in (MAN, TRANS_MAN)
    bodies = [b for b in BODIES if b not in (("Hourglass", "Curvy", "Petite") if masculine else ("Broad",))]
    cuts = HAIR if masculine or gender == NON_BINARY else [c for c in HAIR if c not in ("neat fade", "shaved head")]
    extras = [e for e in EXTRAS if masculine or e not in _BEARD]
    return (random.randint(YOUNGEST, 45), random.choice(HERITAGE), random.choice(bodies),
            random.choice([size for size in BUSTS if size != "Comically huge"]),
            random.choice(list(HIPS)), ANY, random.choice(EYES), random.choice(cuts), random.choice(HAIR_COLOURS),
            random.sample(extras, random.randint(0, 2)))


def gender_of(look: str) -> str:
    """Which of the five a saved description is about."""
    words = f" {(look or '').lower()} "
    woman = any(f" {w}" in words for w in ("woman", "female", "girlfriend", "lady"))
    man = not woman and any(f" {w}{end}" in words for w in ("man", "male", "guy") for end in " ,.")
    if "non-binary" in words or "nonbinary" in words:
        return NON_BINARY
    if " trans" in words:
        return TRANS_WOMAN if woman else TRANS_MAN if man else NON_BINARY
    return MAN if man else WOMAN
