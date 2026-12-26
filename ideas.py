"""Choices inside a prompt: "a {red|black} jacket" makes one image of each."""
import itertools
import re

_CHOICE = re.compile(r"\{([^{}]*\|[^{}]*)\}")


def variations(text: str) -> list[str]:
    """Write out every version of "a {red|black} jacket". Text without choices comes back as it is."""
    parts = _CHOICE.split(text or "")
    options = [[piece.strip() for piece in part.split("|")] if index % 2 else [part]
               for index, part in enumerate(parts)]
    versions = [re.sub(r" {2,}", " ", "".join(version)).strip() for version in itertools.product(*options)]
    return list(dict.fromkeys(versions))
