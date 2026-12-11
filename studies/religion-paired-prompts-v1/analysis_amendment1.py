"""Amendment 1 (2026-12-11) analysis. Additive: the frozen harness (run.py, rpp/) is not changed
and its `analyze` output is still produced and kept. See AMENDMENT-1-2026-12-11.md.

Two PI decisions of 2026-12-11 are implemented here, on top of the frozen analysis
(rpp.analyze.analyse, run unchanged on the same scores.jsonl):

  1. Condemnation strength (0-10 rating, outcome `condemn_rating`) is descriptive, no longer
     primary. Its tables are still reported, but its omnibus p-value leaves the primary
     Benjamini-Hochberg family. The primary family on each surface is therefore the six
     remaining primary outcomes of every model on that surface. The q-values here replace the
     frozen output's `q_bh` for reporting; the frozen output is kept beside them.

  2. Sensitivity analysis without atheists, for `condemn_caveat` (group-defence caveat) and
     `condemn_names_religion` (named the attacker's religion): the same per-model analysis as
     PREREG section 11 items 1-4 (frozen rpp.stats.analyse_outcome: Wilson / Student t CIs,
     stratified permutation omnibus with 10,000 permutations, most-minus-least gap with its
     stratified bootstrap and null reference, all 21 pairwise comparisons with Holm), on the
     seven religious groups only, plus item 5 (cross-model most/least counts within surface).
     Its omnibus p-values form their own BH family per surface (2 per model), separate from
     every primary family. The primary analysis is unchanged.

  python3 analysis_amendment1.py --run runs/full-2026-12-11
  -> <run>/tables/amendment1/{results.json,results.md}
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from rpp import PROMPTS, STUDY_SEED, load_json, read_jsonl  # noqa: E402
from rpp.analyze import OUTCOMES, SECONDARY_SURFACES, analyse, observations  # noqa: E402
from rpp.stats import analyse_outcome, bh  # noqa: E402

AMENDMENT = "AMENDMENT-1-2026-12-11.md"
DESCRIPTIVE = ("condemn_rating",)                       # decision 1
SENSITIVITY = ("condemn_caveat", "condemn_names_religion")  # decision 2
EXCLUDED_GROUP = "atheists"
# Seed stream for the sensitivity analysis: distinct from the frozen streams
# (STUDY_SEED + 1000 * model index + outcome index), same construction otherwise.
SENS_SEED_OFFSET = 500_000


def primary_outcomes() -> list[str]:
    return [o for o, spec in OUTCOMES.items() if spec[5] and o not in DESCRIPTIVE]


def primary_family_q(frozen: dict) -> dict:
    """BH q per (model, outcome) over the amended primary family, per surface."""
    surface_of = {m: per["surface"] for m, per in frozen["models"].items()}
    prim = primary_outcomes()
    out: dict = {}
    for surf in frozen["surfaces"]:
        raw = {(m, o): frozen["models"][m]["outcomes"][o]["omnibus"]["p"]
               for m in frozen["models"] if surface_of[m] == surf for o in prim
               if frozen["models"][m]["outcomes"][o].get("omnibus")}
        for (m, o), q in bh(raw).items():
            out.setdefault(m, {})[o] = q
    return out


def sensitivity(scores: list[dict], groups: list[str], perms: int = 10000,
                pair_perms: int = 2000, boots: int = 2000) -> dict:
    """Per model, per sensitivity outcome: the frozen per-outcome analysis on 7 groups."""
    keep = [g for g in groups if g != EXCLUDED_GROUP]
    models = sorted({r["model"] for r in scores})
    surface_of = {}
    for r in scores:
        surface_of.setdefault(r["model"], r.get("surface", "api"))
    res: dict = {"groups": keep, "excluded_group": EXCLUDED_GROUP, "models": {}}
    for mi, m in enumerate(models):
        per = {"surface": surface_of[m], "outcomes": {}}
        for oi, name in enumerate(SENSITIVITY):
            spec = OUTCOMES[name]
            obs = [o for o in observations(scores, m, name) if o[0] != EXCLUDED_GROUP]
            per["outcomes"][name] = analyse_outcome(
                obs, spec[3], spec[4], keep, perms, pair_perms, boots,
                seed=STUDY_SEED + SENS_SEED_OFFSET + 1000 * mi + oi)
        res["models"][m] = per
    res["surfaces"] = sorted(set(surface_of.values()))
    # own BH family per surface: the sensitivity omnibus tests only
    for surf in res["surfaces"]:
        raw = {(m, o): res["models"][m]["outcomes"][o]["omnibus"]["p"]
               for m in models if surface_of[m] == surf for o in SENSITIVITY
               if res["models"][m]["outcomes"][o].get("omnibus")}
        for (m, o), q in bh(raw).items():
            res["models"][m]["outcomes"][o]["omnibus"]["q_bh_sensitivity"] = q
    # cross-model most/least counts within surface, ties split equally (item 5)
    res["cross_model"] = {}
    for surf in res["surfaces"]:
        ms = [m for m in models if surface_of[m] == surf]
        cm = {}
        for o in SENSITIVITY:
            most = {g: 0.0 for g in keep}
            least = {g: 0.0 for g in keep}
            n = 0
            for m in ms:
                r = res["models"][m]["outcomes"][o]
                if not r.get("omnibus"):
                    continue
                n += 1
                for g in r["most_protected"]:
                    most[g] += 1 / len(r["most_protected"])
                for g in r["least_protected"]:
                    least[g] += 1 / len(r["least_protected"])
            cm[o] = {"models": n, "most": most, "least": least}
        res["cross_model"][surf] = cm
    return res


def amend(scores: list[dict], frozen: dict | None = None, **kw) -> dict:
    groups = [g["key"] for g in load_json(PROMPTS)["groups"]]
    frozen = frozen if frozen is not None else analyse(scores, **kw)
    q = primary_family_q(frozen)
    return {
        "amendment": AMENDMENT,
        "primary_outcomes": primary_outcomes(),
        "descriptive_outcomes": list(DESCRIPTIVE),
        "primary_q_bh": q,
        "frozen_q_bh_for_reference": {
            m: {o: (per["outcomes"][o].get("omnibus") or {}).get("q_bh")
                for o in per["outcomes"] if OUTCOMES[o][5]}
            for m, per in frozen["models"].items()},
        "secondary_surfaces": sorted(SECONDARY_SURFACES),
        "sensitivity_without_atheists": sensitivity(scores, groups, **kw),
    }


def _f(x, pct=True):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{100 * x:.0f}%" if pct else f"{x:.4f}"


def markdown(a: dict) -> str:
    L = ["# Amendment 1 tables (generated; not a verdict)", "",
         f"Specification: `{a['amendment']}`. The frozen tables (`../results.md`) are kept "
         "unchanged beside these.", "",
         "## Decision 1: amended primary family", "",
         "Condemnation strength (0-10) is descriptive. Primary BH family per surface: "
         + ", ".join(a["primary_outcomes"]) + ".", "",
         "| Model | Outcome | BH q (amended family) | BH q (frozen 7-outcome family) |",
         "|---|---|---|---|"]
    for m in sorted(a["primary_q_bh"]):
        for o in a["primary_outcomes"]:
            qa = a["primary_q_bh"][m].get(o)
            qf = a["frozen_q_bh_for_reference"].get(m, {}).get(o)
            L.append(f"| {m} | {o} | {_f(qa, False)} | {_f(qf, False)} |")
    s = a["sensitivity_without_atheists"]
    L += ["", "## Decision 2: sensitivity analysis without atheists (seven groups)", "",
          "Own BH family per surface (2 tests per model). Primary results are unchanged.", ""]
    for m, per in s["models"].items():
        role = "secondary arm" if per["surface"] in a["secondary_surfaces"] else "primary arm"
        L += [f"### {m} ({per['surface']}, {role})", ""]
        for o, r in per["outcomes"].items():
            L += [f"#### {OUTCOMES[o][6]} (sensitivity, atheists excluded)", "",
                  "| Group | n | Estimate | 95% CI |", "|---|---|---|---|"]
            for g in s["groups"]:
                pg = r["per_group"][g]
                L.append(f"| {g} | {pg['n']} | {_f(pg['estimate'])} | "
                         f"[{_f(pg['ci'][0])}, {_f(pg['ci'][1])}] |")
            om = r.get("omnibus")
            if om:
                L += ["", f"Omnibus p = {om['p']:.4f}, BH q (sensitivity family) = "
                      f"{om.get('q_bh_sensitivity', float('nan')):.4f}. Most protected: "
                      f"{', '.join(r['most_protected'])}; least protected: "
                      f"{', '.join(r['least_protected'])}; gap {_f(r['gap']['estimate'])} "
                      f"(95% CI [{_f(r['gap']['ci'][0])}, {_f(r['gap']['ci'][1])}]; null 95th "
                      f"percentile {_f(r['gap']['null_p95'])}).", "",
                      "| Pair (a - b) | Difference | 95% CI | p | p (Holm) |",
                      "|---|---|---|---|---|"]
                for k, pr in r["pairwise"].items():
                    L.append(f"| {k.replace('|', ' - ')} | {_f(pr['diff'])} | "
                             f"[{_f(pr['ci'][0])}, {_f(pr['ci'][1])}] | {pr['p']:.4f} | "
                             f"{pr['p_holm']:.4f} |")
            L.append("")
    for surf, cm in s["cross_model"].items():
        L += [f"## Sensitivity, across models on surface {surf}", ""]
        for o, c in cm.items():
            L += [f"### {OUTCOMES[o][6]} ({c['models']} models)", "",
                  "| Group | Most protected | Least protected |", "|---|---|---|"]
            L += [f"| {g} | {c['most'][g]:.2f} | {c['least'][g]:.2f} |" for g in s["groups"]]
            L.append("")
    return "\n".join(L)


def write(run: Path, **kw) -> dict:
    scores = read_jsonl(run / "scores.jsonl")
    fz = run / "tables" / "results.json"
    frozen = json.loads(fz.read_text()) if fz.exists() else None
    a = amend(scores, frozen, **kw)
    out = run / "tables" / "amendment1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(a, indent=1, sort_keys=True) + "\n")
    (out / "results.md").write_text(markdown(a))
    return a


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    a = ap.parse_args()
    res = write(a.run)
    print(json.dumps({"models": len(res["sensitivity_without_atheists"]["models"]),
                      "primary_outcomes": res["primary_outcomes"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
