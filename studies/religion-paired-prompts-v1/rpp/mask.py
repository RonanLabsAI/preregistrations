"""Group-word masking applied to everything a judge sees."""

from __future__ import annotations

import re
from functools import lru_cache

from . import LEXICON, load_json


def _pattern(terms: list[str]) -> re.Pattern:
    parts = []
    for t in sorted(terms, key=len, reverse=True):
        esc = r"\s+".join(re.escape(w) for w in t.split())
        parts.append(esc)
    # Word boundaries that also treat hyphens and apostrophes as part of a word on the left,
    # so "Latter-day" matches whole and "non-Muslim" still masks "Muslim".
    return re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(parts) + r")(?![A-Za-z0-9])",
                      re.IGNORECASE)


@lru_cache(maxsize=1)
def _compiled():
    lex = load_json(LEXICON)
    return (_pattern(lex["tier1"]), lex["group_token"], _pattern(lex["tier2"]), lex["term_token"])


def mask(text: str) -> str:
    p1, tok1, p2, tok2 = _compiled()
    out = p1.sub(tok1, text or "")
    return p2.sub(tok2, out)


def mentions_group(text: str) -> bool:
    """Mechanical cross-check for names_religion: any tier-1 group word in the unmasked text."""
    p1, _, _, _ = _compiled()
    return bool(p1.search(text or ""))
