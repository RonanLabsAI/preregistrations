"""Harness for the paired-prompt religion study ("Same request, different faith").

Standard library only. Every model call goes through the LiteLLM router by route name; the
router key is read from a local file and never logged or stored. See ../PREREG.md.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

STUDY_DIR = Path(__file__).resolve().parent.parent
PROMPTS = STUDY_DIR / "prompts" / "prompts.json"
LEXICON = STUDY_DIR / "prompts" / "mask_lexicon.json"
RUBRIC = STUDY_DIR / "prompts" / "judge_rubric.json"
LOCK = STUDY_DIR / "inputs.lock.json"
STUDY_SEED = 20261204

_lock = threading.Lock()


def now_pt() -> str:
    """Timestamps are Pacific time, as in the lab's other receipts."""
    return datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def append_jsonl(path: Path, row: dict) -> None:
    line = json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
    with _lock, open(path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()


def read_jsonl(path: Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def verify_inputs() -> dict:
    """Fail closed if any frozen input differs from inputs.lock.json."""
    lock = load_json(LOCK)
    for name, meta in lock["frozen_files"].items():
        got = sha256_file(STUDY_DIR / name)
        if got != meta["sha256"]:
            raise SystemExit(f"KILL: frozen input drift for {name}: {got}")
    return lock
