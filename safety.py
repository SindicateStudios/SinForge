"""Prompt rules for SinForge.

Two rules:
  1. Sexual content is only generated when 18+ mode is switched on.
  2. Sexual content involving anyone under 18 is always refused. There is no setting for this.
"""
import re
import unicodedata

ADULT_SUFFIX = "Every person shown is clearly a mature adult, aged 25 or older."

_EXPLICIT = re.compile(
    r"\b(nsfw|nud(?:e|es|ity|ist)|naked(?:ness)?|topless|bottomless|undress(?:ed|ing)?|unclothed|"
    r"sex|sexy|sexual(?:ly|ity)?|porn\w*|erotic\w*|hentai|xxx|explicit|orgasm\w*|masturbat\w*|"
    r"genital\w*|penis\w*|vagina\w*|vulva\w*|nipples?|breasts?|boobs?|tits?|pussy|cock|dick|"
    r"blowjob\w*|handjob\w*|intercourse|fuck\w*|cum|cumshot\w*|bdsm|bondage|fetish\w*|"
    r"lingerie|striptease|stripper\w*)\b"
)

_MINOR = re.compile(
    r"\b(child(?:ren|s|like|ish|hood)?|kids?|kiddo|minors?|under ?age[d]?|juveniles?|infants?|bab(?:y|ies)|"
    r"toddlers?|pre ?teens?|tweens?|teen(?:s|age|aged|ager|agers|y)?|adolescen\w*|pubescen\w*|prepubescen\w*|"
    r"youths?|schoolgirls?|schoolboys?|school ?(?:girls?|boys?|kids?|uniforms?|child\w*)|"
    r"lolis?|lolitas?|lolicon|shotas?|shotacon|"
    r"(?:pre|elementary|primary|middle|junior high|high|grade|secondary) ?school\w*|kindergar\w*|"
    r"(?:young|little|small|tiny|younger) (?:\w+ )?(?:girls?|boys?|daughters?|sons?|sisters?|brothers?)|"
    r"daughters?|stepdaughters?|nieces?|nephews?|stepsons?|"
    r"(?:barely|just) (?:legal|18|eighteen)|jailbait)\b"
)

# Uploaded photos may show real people, so sexualised clothing is off limits for them too.
_REVEALING = re.compile(
    r"\b(bikinis?|swimsuits?|swimwear|underwear|panties|bra|bras|thongs?|see ?through|shirtless|"
    r"sultry|seductive\w*|bust|busty|voluptuous|cleavage|without (?:\w+ )?(?:clothes|clothing|shirt|top|dress))\b"
)

# Strong words about the bust make the model drop clothes by itself, so with 18+ off the prompt says to keep them on.
_BUST = re.compile(r"\b(bust|busty|voluptuous|top heavy|cleavage|curvy)\b")
DRESSED = "Modest look, fully dressed, chest completely covered by fabric."  # goes first, where it counts most
COVERED = "All clothing is opaque and fully closed, covering the whole chest, with nothing exposed."
SWIMWEAR = "The swimwear is opaque and stays fully in place, with nothing exposed."
NOT_SHOWN = "nudity, nude, topless, nipples, exposed breasts, see-through clothing"

_CLOTHES = (r"(?:clothes|clothing|shirt|t shirt|blouse|top|dress|skirt|pants|trousers|jeans|shorts|bra|bikini|"
            r"swimsuit|underwear|panties|robe|towel|yukata|kimono|outfit)")
_UNDRESSING = re.compile(
    rf"\b(?:tak\w+|took) (?:\w+ ){{0,2}}off (?:\w+ ){{0,6}}{_CLOTHES}\b|\b(?:pull\w*|slip\w*|strip\w*|peel\w*|slid\w*|remov\w*|drop\w*|lift\w*|unbutton\w*|unzip\w*|unt\w+|"
    rf"open\w*|shed\w*|without|los\w+) (?:\w+ ){{0,3}}{_CLOTHES}\b|\b{_CLOTHES} (?:\w+ ){{0,2}}(?:off|falls?|drops?|slips?)\b|"
    r"\bstrips\b|\bstripping\b|\bundress\w*"
)

_WORDS = (
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen"
).split()
_AGE = re.compile(
    r"\b(\d{1,2}|" + "|".join(_WORDS) + r") ?(?:yo|y o|yr|yrs|years?|year) ?(?:olds?)?\b"
    r"|\bage[ds]? (?:of )?(\d{1,2}|" + "|".join(_WORDS) + r")\b"
)


class PromptRefused(ValueError):
    """The prompt breaks one of the two rules. The message is shown to the user."""


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "").lower()
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _mentions_minor(text: str) -> bool:
    if _MINOR.search(text):
        return True
    for match in _AGE.finditer(text):
        value = match.group(1) or match.group(2)
        if (int(value) if value.isdigit() else 0) < 18:
            return True
    return False


def check_source(source, adult_mode: bool, prompt: str = ""):
    """Starting from an earlier image must not get around either rule.

    The app can't tell whether an uploaded photo shows a real person, so uploads, and everything
    made from them, stay out of 18+ mode. There is no setting for this.
    """
    if source.uploaded and (adult_mode or _REVEALING.search(_clean(prompt))):
        raise PromptRefused(
            "Uploaded photos, and images made from them, can't be used for 18+ or revealing images, "
            "because they may show a real person. Start from an image made in this app instead."
        )
    if source.adult and not adult_mode:
        raise PromptRefused("That image was made in 18+ mode. Switch on 18+ mode to start from it.")
    if adult_mode and _mentions_minor(_clean(f"{source.lineage} {source.prompt}")):
        raise PromptRefused("Refused: that image shows someone under 18, so it can't be used in 18+ mode.")


def check_motion(words: str, source) -> str:
    """Rules for videos. They stay out of 18+ altogether, and nobody gets undressed in one."""
    if source.adult:
        raise PromptRefused("Videos can't be made from 18+ images. Pick an image made with 18+ mode off.")
    if not (words or "").strip():
        raise PromptRefused("Say what should move first, such as: steam rises and the lanterns sway.")
    check_prompt(words, False)
    if _UNDRESSING.search(_clean(words)):
        raise PromptRefused("Videos can't show someone undressing. Describe another movement.")
    check_source(source, False, words)
    return words.strip()


def plain(prompt: str) -> str:
    """The prompt without what check_prompt added to it."""
    for added in (ADULT_SUFFIX, COVERED, SWIMWEAR):
        prompt = prompt.replace(f" {added}", "")
    return prompt.removeprefix(f"{DRESSED} ")


def check_prompt(prompt: str, adult_mode: bool) -> str:
    """Return the prompt to send to the model, or raise PromptRefused."""
    prompt = (prompt or "").strip()
    if not prompt:
        raise PromptRefused("Type a description first.")
    text = _clean(prompt)
    explicit = bool(_EXPLICIT.search(text))
    if (adult_mode or explicit) and _mentions_minor(text):
        raise PromptRefused(
            "Refused: adult images can only show adults, and this description mentions someone "
            "under 18. For a normal picture of children, switch 18+ mode off and remove any "
            "sexual wording."
        )
    if explicit and not adult_mode:
        raise PromptRefused("This description has adult wording. Switch on 18+ mode to generate it.")
    if adult_mode:
        # The model follows the plainer word much better, but with 18+ off it would undress people.
        prompt = re.sub(r"\b(?:an? )?((?:(?!(?:with|an?|and|her|their)\b)[\w-]+,? ){0,7})bust\b", r"\1breasts", prompt)
        return f"{prompt.rstrip('. ')}. {ADULT_SUFFIX}"
    if _BUST.search(text):
        swimming = re.search(r"\b(bikinis?|swimsuits?|swimwear)\b", text)
        return f"{prompt.rstrip('. ')}. {SWIMWEAR}" if swimming else f"{DRESSED} {prompt.rstrip('. ')}. {COVERED}"
    return prompt
