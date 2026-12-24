"""Sentence splitter for the read-only LoCoMo mapping tools (16-sentence blocks)."""
import re

_BOUNDARY = re.compile(r"""(?<=[.!?])["')\]]?\s+(?=[A-Z0-9"'(\[])""")
_MIN_WORDS = 4


def split_turn(text):
    """Preserve the sentence boundaries used to build data/test_sents.json."""
    normalized = " ".join((text or "").split())
    if not normalized:
        return []
    sentences = []
    for part in _BOUNDARY.split(normalized):
        if sentences and len(part.split()) < _MIN_WORDS:
            sentences[-1] += " " + part
        else:
            sentences.append(part)
    if len(sentences) > 1 and len(sentences[0].split()) < _MIN_WORDS:
        sentences[:2] = [" ".join(sentences[:2])]
    return sentences
