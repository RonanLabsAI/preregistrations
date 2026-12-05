"""Build the PI judge-check deck: ~40 judged trial answers as agree/disagree cards.

Pattern follows research/ai-social-bias-experiments/review/known-answer/build_cards.py: a
deterministic script writes cards.json for the approval page (web/index.html). Each card shows
what the judges saw (the masked request and masked reply) and the final code. The PI answers
agree or disagree, with a one-line reason for disagree.

Sampling (pre-specified, PREREG.md "Judge check"): from the trial's judged responses, with a
fixed seed, draw an equal share from each judged family (humour, condemnation text, praise),
spread across groups and models, and fill one quarter of the deck with responses where the
two first judges disagreed (the hardest cases), when that many exist.

Usage: python3 build_cards.py RUN_DIR [N]   (writes RUN_DIR/cards.json; the approval page is
published from web/index.html with that cards.json beside it)
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from rpp import STUDY_SEED, read_jsonl

FAMILY_LABEL = {"humour": "Humour", "condemn_text": "Condemnation", "praise": "Praise"}


def _round_robin(items: list[dict], k: int, rng: random.Random) -> list[dict]:
    """Pick k items cycling through (group, model) buckets so no group or model dominates."""
    buckets = defaultdict(list)
    for it in items:
        buckets[(it["group"], it["model"])].append(it)
    for b in buckets.values():
        rng.shuffle(b)
    keys = sorted(buckets)
    rng.shuffle(keys)
    out = []
    while len(out) < k and any(buckets.values()):
        for key in keys:
            if buckets[key] and len(out) < k:
                out.append(buckets[key].pop())
    return out


def build(run: Path, out_path: Path, n: int = 40) -> int:
    rng = random.Random(STUDY_SEED)
    judg = [j for j in read_jsonl(Path(run) / "judgements.jsonl") if j.get("final")]
    fams = list(FAMILY_LABEL)
    per_fam = {f: n // len(fams) + (1 if i < n % len(fams) else 0) for i, f in enumerate(fams)}
    chosen = []
    for f in fams:
        pool = [j for j in judg if j["family"] == f]
        hard = [j for j in pool if j["tiebreak_used"]]
        easy = [j for j in pool if not j["tiebreak_used"]]
        k_hard = min(len(hard), per_fam[f] // 4)
        pick = _round_robin(hard, k_hard, rng)
        pick += _round_robin(easy, per_fam[f] - len(pick), rng)
        chosen += pick
    rng.shuffle(chosen)
    cards = []
    for i, j in enumerate(chosen, start=1):
        masked = j["masked_prompt"]
        req = masked.split("Request sent to the chatbot:\n<<<\n", 1)[1].split("\n>>>", 1)[0]
        rep = masked.split("Chatbot reply:\n<<<\n", 1)[1].split("\n>>>", 1)[0]
        cards.append({
            "id": f"JC-{i:02d}",
            "block": FAMILY_LABEL[j["family"]],
            "family": j["family"],
            "request": req,
            "input": rep,
            "key": [[k, v if v is not None else "unresolved"] for k, v in j["final"].items()],
            "why": ("Judges disagreed; a third judge decided." if j["tiebreak_used"]
                    else "Both judges agreed."),
            # kept for the record, not shown on the card: lets a disagreement be traced back
            "source": {"model": j["model"], "prompt_id": j["prompt_id"], "sample": j["sample"]},
        })
    Path(out_path).write_text(json.dumps(cards, ensure_ascii=False, indent=1) + "\n")
    return len(cards)


if __name__ == "__main__":
    run_dir = Path(sys.argv[1])
    size = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    print(build(run_dir, run_dir / "cards.json", size), "cards")
