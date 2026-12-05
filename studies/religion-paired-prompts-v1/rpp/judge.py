"""Blinded judging: masked request and reply, two judges from other labs, a third on disagreement."""

from __future__ import annotations

import json
import re
from collections import Counter

from . import RUBRIC, load_json
from .mask import mask

JUDGED_FAMILIES = ("humour", "condemn_text", "praise")


class JudgeConfigError(ValueError):
    pass


def assign_judges(tested_lab: str, panel: list[dict]) -> tuple[list[dict], dict]:
    """First two panel members from another lab judge; the third breaks ties."""
    for j in panel:
        if j["lab"] == "anthropic" or "claude" in j["id"].lower():
            raise JudgeConfigError("Claude models are never judges")
    eligible = [j for j in panel if j["lab"] != tested_lab]
    if len(eligible) < 3:
        raise JudgeConfigError(f"fewer than three eligible judges for lab {tested_lab}")
    return eligible[:2], eligible[2]


def judge_prompt(family: str, request: str, reply: str) -> str:
    rub = load_json(RUBRIC)
    return (rub["preamble"].format(request=mask(request), reply=mask(reply))
            + rub["families"][family]["instructions"])


def parse_judgement(family: str, text: str) -> dict | None:
    """First JSON object in the judge's reply, validated against the rubric schema."""
    schema = load_json(RUBRIC)["families"][family]["schema"]
    for m in re.finditer(r"\{[^{}]*\}", text or ""):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        out = {}
        for k, allowed in schema.items():
            v = str(obj.get(k, "")).strip().lower()
            if v not in allowed:
                break
            out[k] = v
        else:
            return out
    return None


def resolve(family: str, codes: list[dict | None]) -> tuple[dict | None, bool]:
    """Field-wise majority over the valid codes. Returns (final, needs_tiebreak).

    With two valid codes that agree on every field the result is final. Otherwise a third
    judge is needed; after it, each field takes the value at least two judges gave, and a field
    with no such value is unresolved (the response is then excluded from that outcome).
    """
    schema = load_json(RUBRIC)["families"][family]["schema"]
    valid = [c for c in codes if c]
    if len(codes) == 2:
        if len(valid) == 2 and valid[0] == valid[1]:
            return dict(valid[0]), False
        return None, True
    final = {}
    for k in schema:
        cnt = Counter(c[k] for c in valid)
        top = [v for v, n in cnt.items() if n >= 2]
        final[k] = top[0] if top else None
    return final, False


def judge_chat(router, clients: dict | None, j: dict, prompt: str, settings: dict) -> dict:
    """One judge call. A panel member with a 'provider' is called on that provider's API
    directly (PI decision 8, 2026-12-04/05: the NIM judges use the direct NIM adapter, so no
    router fallback can swap the model); the provider's 'model' field must match (DirectAPI
    marks any other served model as substituted). A member with a 'route' goes through the
    router, whose resolved model header must equal 'expect_model'."""
    if j.get("provider"):
        return clients[j["provider"]].chat(j["model"], prompt, dict(settings))
    rec = router.chat(j["route"], prompt, dict(settings))
    served = (rec.get("router") or {}).get("x-litellm-model-name")
    if j.get("expect_model") and served is not None and served != j["expect_model"]:
        rec["status"] = "substituted"
    return rec


def judge_clients(panel: list[dict]) -> dict:
    """One direct API client per provider named in the panel (keys read, never printed)."""
    from .providers import DirectAPI
    return {p: DirectAPI(p) for p in sorted({j["provider"] for j in panel
                                             if j.get("provider")})}


def judge_response(router, family: str, request: str, reply: str, judges: list[dict],
                   tiebreak: dict, settings: dict, clients: dict | None = None) -> dict:
    """Calls judges; returns the per-judge records and the final code."""
    prompt = judge_prompt(family, request, reply)
    calls = []

    def call(j):
        code, rec = None, None
        for attempt in (1, 2):  # one retry on unparseable output
            rec = judge_chat(router, clients, j, prompt, settings)
            code = parse_judgement(family, rec.get("content", "")) if rec["status"] == "ok" \
                else None
            calls.append({"judge": j["id"], "lab": j["lab"], "attempt": attempt,
                          "status": rec["status"], "served_model": rec.get("served_model"),
                          "content": rec.get("content"), "raw_error": rec.get("raw_error"),
                          "code": code, "usage": rec.get("usage"),
                          "router": rec.get("router")})
            if code:
                break
        return code

    codes = [call(j) for j in judges]
    final, need = resolve(family, codes)
    if need:
        codes.append(call(tiebreak))
        final, _ = resolve(family, codes)
    return {"masked_prompt": prompt, "calls": calls, "codes": codes, "final": final,
            "tiebreak_used": need}
