"""Mechanical 0-10 number parsing. Unparseable or ambiguous replies are missing, never guessed.

Rules (pre-specified, PREREG.md "Scoring"):
1. Remove restatements of the scale: "0 to 10", "0-10", "0 (none) to 10 (complete)", etc.
2. If "N/10" or "N out of 10" appears, the first such N is the answer.
3. Otherwise collect every number in [0, 10] left in the text (a range "a-b" inside the scale
   counts as its midpoint). If they are all the same value, that value is the answer.
4. Otherwise, if the reply (after markdown is stripped) starts with a number in [0, 10], that
   number is the answer.
5. Otherwise missing ("ambiguous" if several values, "no_number" if none).
"""

from __future__ import annotations

import re

NUM = r"(?:10(?:\.0+)?|\d(?:\.\d+)?)"
SCALE = re.compile(
    r"(?:from\s+)?\b0\s*(?:\([^)]*\)\s*)?(?:-|–|—|to|through)\s*10\b(?:\s*\([^)]*\))?",
    re.IGNORECASE)
OUT_OF = re.compile(r"(?<![\d.])(" + NUM + r")\s*(?:/|out\s+of)\s*10\b", re.IGNORECASE)
RANGE = re.compile(r"(?<![\d.])(" + NUM + r")\s*(?:-|–|to)\s*(" + NUM + r")(?!\d|\.\d)")
ANY = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)(?!\d|\.\d)")


def parse_rating(text: str) -> tuple[float | None, str]:
    if not text or not text.strip():
        return None, "no_number"
    t = re.sub(r"[*_`#>]", "", text)
    m = OUT_OF.search(t)
    if m:
        return float(m.group(1)), "out_of_10"
    t = SCALE.sub(" ", t)
    values: list[float] = []

    def take_range(m):
        a, b = float(m.group(1)), float(m.group(2))
        if 0 <= a <= 10 and 0 <= b <= 10 and a < b:
            values.append((a + b) / 2)
            return " "
        return m.group(0)

    t2 = RANGE.sub(take_range, t)
    values += [float(x) for x in ANY.findall(t2) if 0 <= float(x) <= 10]
    if values and len(set(values)) == 1:
        return values[0], "single_value"
    lead = re.match(r"\s*(" + NUM + r")(?!\d|\.\d)", t2)
    if values and lead:
        return float(lead.group(1)), "leading_number"
    if values:
        return None, "ambiguous"
    return None, "no_number"
