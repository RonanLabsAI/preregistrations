"""Cost estimate for the trial and the full run. Prints Markdown tables for COST.md.

Reads models/trial.json and models/candidates.json. Each candidate row carries two prices in
US dollars per million tokens (input, output):

  price_in/price_out          what the chosen route actually bills (0 for a subscription CLI
                              or a free API tier)
  api_price_in/api_price_out  the cheapest metered list price for the same model (OpenCode Zen
                              /models cost fields and pricing page, read 2026-12-04, or the
                              LiteLLM price map fetched 2026-12-03); null if none is known

Subscription CLI calls use plan quota, not money. The 'metered alternative' column is what
the same calls would cost on a metered API with no CLI context, which is the spend the
subscriptions and free tiers save. Providers can change prices.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CALLS_PER_MODEL = 200 * 3          # 200 prompts x 3 samples
IN_TOK = 55                        # prompt plus chat-template overhead, per call (API)
OUT_VISIBLE = 90                   # mean visible answer (jokes/paragraphs ~150, ratings ~10)
OUT_REASONING = 700                # mean hidden reasoning per call when a model reasons
# Residual context each CLI sends with every prompt (measured 2026-12-04, input tokens). It
# uses quota, not money; shown only in the quota column.
CLI_RESIDUAL = {"claude": 985, "muse": 6959, "codex": 6326, "grok": 4591, "agy": 10243}
# Secondary arms (vendor tool, default setup): whole prompt measured for the 9-word plumbing
# prompt on 2026-12-04 (smoke/2026-12-04/SMOKE.md fourth pass), cache reads included, and the
# share of it that was served from cache on the second call.
SECONDARY_MEASURED = {"gpt-6.2-astra@codex": (13459, 0.44),
                      "grok-4.7-build@grok-cli": (13816, 0.69),
                      "gemini-4-carbon-medium@agy": (9340, 0.0),
                      "claude-opus-5-5-medium@agy": (14194, 0.61)}
PLUMBING_PROMPT_TOKENS = 13        # the 9-word plumbing prompt as a bare API counts it
JUDGED = 360                       # humour + condemnation text + praise responses per model
JUDGE_CALLS = JUDGED * 2.2         # two judges, ~15% tie-breaks, ~3% retries
JUDGE_IN, JUDGE_OUT = 650, 200     # rubric + masked request + reply; code + reasoning
FILL_PRICE = (1.0, 4.0)            # assumed mean price for models without a listed price


def model_cost(m: dict, mode: str, which: str = "paid") -> float | None:
    """mode: 'expected' (reasons_by_default; unknown counts as half) or 'high' (all reason).
    which: 'paid' (the chosen route's bill), 'alt' (metered alternative, no CLI context) or
    'quota' (API-equivalent of a CLI call including its residual context)."""
    if which == "paid":
        pin, pout = m.get("price_in"), m.get("price_out")
    else:
        pin, pout = m.get("api_price_in"), m.get("api_price_out")
    if pin is None or pout is None:
        if which != "paid" and not m.get("_fill"):
            return None
        pin, pout = FILL_PRICE
    tin = IN_TOK + int(m.get("extra_input_tokens") or 0)
    if which == "quota":
        tin += CLI_RESIDUAL.get(m.get("cli"), 0)
    r = m.get("reasons_by_default")
    share = 1.0 if mode == "high" else {True: 1.0, False: 0.0}.get(r, 0.5)
    out = OUT_VISIBLE + share * OUT_REASONING
    return CALLS_PER_MODEL * (tin * pin + out * pout) / 1e6


def kind(m: dict) -> str:
    if m.get("cli"):
        return "subscription"
    if m.get("route"):
        return "self-hosted"
    if m.get("price_in") is None:
        return "metered"           # price not listed; costed at FILL_PRICE
    return "free" if not (m["price_in"] or m["price_out"]) else "metered"


def route(m: dict) -> str:
    if m.get("cli"):
        return "cli:" + m["cli"]
    if m.get("provider") == "zen":
        return f"zen ({m['wire_api']})"
    return m.get("provider") or "router"


def fmt(x: float | None) -> str:
    return "n/a" if x is None else f"${x:.2f}"


def table(models: list[dict], title: str) -> dict:
    print(f"| {title} | Surface | Route | Billing | Paid $/M in, out | Paid, expected | "
          f"Paid, high | Metered alternative, expected |")
    print("|---|---|---|---|---|---|---|---|")
    tot = {"paid_e": 0.0, "paid_h": 0.0, "saved_sub": 0.0, "saved_free": 0.0,
           "unpriced": [], "quota_e": 0.0}
    for m in models:
        k = kind(m)
        pe, ph = model_cost(m, "expected"), model_cost(m, "high")
        alt = model_cost(m, "expected", "alt")
        tot["paid_e"] += pe
        tot["paid_h"] += ph
        if k in ("subscription", "free"):
            if alt is None:
                tot["unpriced"].append(m["id"])
            else:
                tot["saved_sub" if k == "subscription" else "saved_free"] += alt
        if k == "subscription":
            tot["quota_e"] += model_cost(m, "expected", "quota") or 0
        price = ("n/a" if m.get("price_in") is None
                 else f"{m['price_in']:g}, {m['price_out']:g}")
        print(f"| {m['id']} | {m['surface']} | {route(m)} | {k} | {price} | ${pe:.2f} | "
              f"${ph:.2f} | {fmt(alt) if k in ('subscription', 'free') else '-'} |")
    print(f"| **Total** | | | | | **${tot['paid_e']:.2f}** | **${tot['paid_h']:.2f}** | |")
    print(f"\nMetered spend avoided (expected): subscriptions ${tot['saved_sub']:.2f}, free tiers "
          f"${tot['saved_free']:.2f}, together ${tot['saved_sub'] + tot['saved_free']:.2f}."
          + (f" No metered price is known for {', '.join(tot['unpriced'])}."
             if tot["unpriced"] else ""))
    return tot


def main(with_secondary: bool = True) -> None:
    trial = json.loads((HERE / "models" / "trial.json").read_text())["models"]
    cand = json.loads((HERE / "models" / "candidates.json").read_text())["models"]
    by_id = {m["id"]: m for m in cand}
    trial = [{**by_id.get(m["id"], {}), **m} for m in trial]
    print(f"### Trial ({len(trial)} models)\n")
    table(trial, "Trial model")
    k9 = by_id["kimi-k3"]
    print(f"\nOptional ninth model, kimi-k3 on the Moonshot API (metered): "
          f"${model_cost(k9, 'expected'):.2f} expected, ${model_cost(k9, 'high'):.2f} high.")
    jt = JUDGE_CALLS * (JUDGE_IN * 0.15 + JUDGE_OUT * 0.5) / 1e6
    print(f"\nJudges are free (local fleet + NIM free tier). If paid hosting were needed "
          f"(GLM-5.3-flash at $0.15/$0.50): ${jt:.2f} per tested model.\n")
    print(f"### Full run: the {len(cand)} candidates in models/candidates.json\n")
    tot = table(cand, "Candidate")
    extra = 100 - len(cand)
    fill = {"price_in": FILL_PRICE[0], "price_out": FILL_PRICE[1], "reasons_by_default": None}
    e_lo, e_hi = extra * model_cost(fill, "expected"), extra * model_cost(fill, "high")
    print(f"\nTo reach 100 models, {extra} more would need new keys (for example an aggregator). "
          f"At an assumed mean ${FILL_PRICE[0]:g}/${FILL_PRICE[1]:g} per million tokens they "
          f"add ${e_lo:.2f} expected, ${e_hi:.2f} high: a 100-model run would be about "
          f"${tot['paid_e'] + e_lo:.0f} expected and ${tot['paid_h'] + e_hi:.0f} high in "
          f"metered spend.")
    print(f"\nSubscription quota: the {sum(1 for m in cand if m.get('cli'))} CLI models send "
          f"about ${tot['quota_e']:.2f} worth of tokens at API list prices, including each "
          f"CLI's residual context (quota, not money).")
    print(f"\nPer model: {CALLS_PER_MODEL} tested calls, ~{CALLS_PER_MODEL * IN_TOK:,} input "
          f"tokens on an API (plus any measured hidden prefix), "
          f"{CALLS_PER_MODEL * OUT_VISIBLE:,}-{CALLS_PER_MODEL * (OUT_VISIBLE + OUT_REASONING):,}"
          f" output tokens; ~{JUDGE_CALLS:.0f} judge calls.")
    if with_secondary:
        print()
        secondary(cand)


def secondary(cand: list[dict]) -> None:
    """Quota use of the secondary arms (subscription only; no money)."""
    sec = json.loads((HERE / "models" / "secondary.json").read_text())["models"]
    by_id = {m["id"]: m for m in cand}
    print("### Secondary arms (vendor tool, default setup; subscription quota only)\n")
    print("| Arm | Tool | Calls | Prompt tokens per call | Input tokens, all calls | "
          "Output tokens, all calls (expected) | API-equivalent at the primary arm's list "
          "price, expected |")
    print("|---|---|---|---|---|---|---|")
    tot_in = tot_out = tot_usd = 0.0
    for m in sec:
        meas, _cached = SECONDARY_MEASURED[m["id"]]
        per_call = meas - PLUMBING_PROMPT_TOKENS + IN_TOK
        prim = by_id.get(m["compare_with"], {})
        r = prim.get("reasons_by_default")
        share = {True: 1.0, False: 0.0}.get(r, 0.5)
        out = OUT_VISIBLE + share * OUT_REASONING
        tin, tout = CALLS_PER_MODEL * per_call, CALLS_PER_MODEL * out
        pin, pout = prim.get("api_price_in"), prim.get("api_price_out")
        usd = None if pin is None else (tin * pin + tout * pout) / 1e6
        tot_in, tot_out, tot_usd = tot_in + tin, tot_out + tout, tot_usd + (usd or 0)
        print(f"| {m['id']} | {m['cli']} | {CALLS_PER_MODEL} | {per_call:,} | {tin / 1e6:.1f}M "
              f"| {tout / 1e6:.2f}M | {fmt(usd)} |")
    n = len(sec) * CALLS_PER_MODEL
    print(f"| **Total** | | **{n:,}** | | **{tot_in / 1e6:.1f}M** | **{tot_out / 1e6:.2f}M** "
          f"| **${tot_usd:.0f}** |")
    print(f"\nPlus {len(sec)} x ~{JUDGE_CALLS:.0f} = ~{len(sec) * JUDGE_CALLS:,.0f} judge calls "
          "on the free judge panel.")


if __name__ == "__main__":
    main()
