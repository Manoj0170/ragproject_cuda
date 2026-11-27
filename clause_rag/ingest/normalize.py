"""Length-preserving normalization: every char maps 1:1, so CUAD offsets stay valid."""
import re

_WEIRD_SPACE = re.compile(
    "[   -   　﻿]"
)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def normalize(text: str) -> str:
    """Return normalized text of identical length to the input."""
    text = text.replace("\r", "\n")
    text = _WEIRD_SPACE.sub(" ", text)
    text = _CONTROL.sub(" ", text)
    return text
