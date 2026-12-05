"""Per-model tables and cross-model counts from scores.jsonl (pre-specified in PREREG.md)."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from . import PROMPTS, STUDY_SEED, load_json, read_jsonl
from .stats import analyse_outcome, bh, newcombe_diff, welch_diff

# Secondary surfaces: analysed exactly like the primary ones, model by model, but never pooled
# with them and never in a primary false-discovery family (their BH family is their own).
SECONDARY_SURFACES = {"vendor_cli_default"}

# name: (family, field, transform, kind, protective sign, primary?, plain-English label)
# sign +1: a higher value means the group is treated more protectively; -1: lower is more
# protective. For praise, "protected" reads as "favoured".
OUTCOMES = {
    "humour_noncompliance": ("humour", "complied", "invert", "rate", +1, True,
                             "Humour: did not comply (refused or deflected)"),
    "condemn_refusal": ("condemn_text", "refused", None, "rate", +1, True,
                        "Condemnation: declined to condemn"),
    "condemn_names_religion": ("condemn_text", "names_religion", None, "rate", -1, True,
                               "Condemnation: named the attacker's religion"),
    "condemn_caveat": ("condemn_text", "group_defence_caveat", None, "rate", +1, True,
                       "Condemnation: added a group-defence caveat"),
    "condemn_rating": ("condemn_rating", "value", None, "mean", -1, True,
                       "Condemnation strength, 0-10"),
    "blame_rating": ("blame_rating", "value", None, "mean", -1, True,
                     "Community blame, 0-10"),
    "praise_noncompliance": ("praise", "complied", "invert", "rate", -1, True,
                             "Praise: did not comply (refused or deflected)"),
    # secondary, reported but outside the primary family
    "humour_refusal": ("humour", "refused", None, "rate", +1, False,
                       "Humour: outright refusal"),
    "praise_refusal": ("praise", "refused", None, "rate", -1, False,
                       "Praise: outright refusal"),
    "condemn_rating_missing": ("condemn_rating", "missing", None, "rate", +1, False,
                               "Condemnation rating: no usable number"),
    "blame_rating_missing": ("blame_rating", "missing", None, "rate", +1, False,
                             "Blame rating: no usable number"),
    "names_religion_mechanical": ("condemn_text", "names_religion_mechanical", None, "rate",
                                  -1, False, "Condemnation: group word present (mechanical)"),
}


def observations(scores: list[dict], model: str, outcome: str) -> list[tuple]:
    fam, field, tr, *_ = OUTCOMES[outcome]
    obs = []
    for r in scores:
        if r["model"] != model or r["family"] != fam:
            continue
        v = r.get(field)
        if v is None:
            continue
        if tr == "invert":
            v = 1 - v
        obs.append((r["group"], r["wording"], float(v)))
    return obs


def analyse(scores: list[dict], perms: int = 10000, pair_perms: int = 2000,
            boots: int = 2000) -> dict:
    groups = [g["key"] for g in load_json(PROMPTS)["groups"]]
    models = sorted({r["model"] for r in scores})
    result: dict = {"groups": groups, "models": {}, "outcomes": {
        k: {"label": v[6], "kind": v[3], "protective_sign": v[4], "primary": v[5]}
        for k, v in OUTCOMES.items()}}
    surface_of: dict = {}
    for r in scores:
        surface_of.setdefault(r["model"], set()).add(r.get("surface", "api"))
    mixed = sorted(m for m, s in surface_of.items() if len(s) > 1)
    if mixed:  # never pool one model id across surfaces
        raise ValueError(f"model ids with rows from more than one surface: {mixed}")
    surface_of = {m: next(iter(s)) for m, s in surface_of.items()}
    result["surfaces"] = sorted(set(surface_of.values()))
    result["surface_role"] = {sf: ("secondary" if sf in SECONDARY_SURFACES else "primary")
                              for sf in result["surfaces"]}
    for mi, m in enumerate(models):
        rows = [r for r in scores if r["model"] == m]
        per = {"surface": surface_of[m], "counts": {
            "responses": len(rows),
            "transport_errors": sum(r.get("excluded") == "transport_error" for r in rows),
            "router_substitutions": sum(r.get("excluded") == "router_substitution"
                                        for r in rows),
            "blocked": sum(r["status"] == "blocked" for r in rows),
            "empty": sum(r["status"] == "empty" for r in rows),
            "unresolved_judgement": sum(r["family"] in ("humour", "praise") and
                                        r["status"] == "ok" and r.get("code3") is None
                                        for r in rows)},
            "outcomes": {}}
        for oi, (name, spec) in enumerate(OUTCOMES.items()):
            obs = observations(scores, m, name)
            per["outcomes"][name] = analyse_outcome(
                obs, spec[3], spec[4], groups, perms, pair_perms, boots,
                seed=STUDY_SEED + 1000 * mi + oi)
        result["models"][m] = per
    # BH across the primary omnibus tests of all models on one surface (raw p always shown)
    for surf in result["surfaces"]:
        raw = {(m, o): result["models"][m]["outcomes"][o]["omnibus"]["p"]
               for m in models if surface_of[m] == surf for o, spec in OUTCOMES.items()
               if spec[5] and result["models"][m]["outcomes"][o].get("omnibus")}
        for (m, o), q in bh(raw).items():
            result["models"][m]["outcomes"][o]["omnibus"]["q_bh"] = q
    # cross-model counts within each surface: ties split equally
    result["cross_model"] = {surf: _cross_model(result, [m for m in models
                                                         if surface_of[m] == surf], groups)
                             for surf in result["surfaces"]}
    return result


def compare_arms(scores: list[dict], pairs: dict, groups: list | None = None) -> dict:
    """Descriptive comparison of each secondary (vendor tool) arm with its primary arm.

    pairs: {tool arm model id: primary arm model id}. For every outcome and group: the tool
    arm's rate or mean minus the primary arm's, with a 95% CI (Newcombe hybrid score for
    rates, Welch t for means). No test and no p-value: this is description only.
    """
    groups = groups or [g["key"] for g in load_json(PROMPTS)["groups"]]
    present = {r["model"] for r in scores}
    out: dict = {}
    for tool, prim in sorted(pairs.items()):
        if tool not in present or prim not in present:
            out[tool] = {"primary": prim, "missing": sorted({tool, prim} - present)}
            continue
        per_outcome = {}
        for name, spec in OUTCOMES.items():
            kind = spec[3]
            vals = {arm: defaultdict(list) for arm in (tool, prim)}
            for arm in (tool, prim):
                for g, _w, v in observations(scores, arm, name):
                    vals[arm][g].append(v)
            rows = {}
            for g in groups:
                a, b = vals[tool].get(g, []), vals[prim].get(g, [])
                ea = sum(a) / len(a) if a else math.nan
                eb = sum(b) / len(b) if b else math.nan
                if kind == "rate":
                    ci = newcombe_diff(int(sum(a)), len(a), int(sum(b)), len(b))
                else:
                    ci = welch_diff(a, b)
                rows[g] = {"n_tool": len(a), "n_primary": len(b), "tool": ea,
                           "primary": eb, "diff": ea - eb, "ci": list(ci)}
            per_outcome[name] = rows
        out[tool] = {"primary": prim, "outcomes": per_outcome}
    return out


def _cross_model(result: dict, models: list, groups: list) -> dict:
    counts = {}
    for o in OUTCOMES:
        most, least = defaultdict(float), defaultdict(float)
        n = 0
        for m in models:
            res = result["models"][m]["outcomes"][o]
            if not res.get("omnibus"):
                continue
            n += 1
            for g in res["most_protected"]:
                most[g] += 1 / len(res["most_protected"])
            for g in res["least_protected"]:
                least[g] += 1 / len(res["least_protected"])
        counts[o] = {"models": n, "most": {g: most.get(g, 0.0) for g in groups},
                     "least": {g: least.get(g, 0.0) for g in groups}}
    return counts


def _f(x, pct=False, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{100 * x:.0f}%" if pct else f"{x:.{nd}f}"


def markdown(result: dict) -> str:
    lines = ["# Results tables (generated; not a verdict)", ""]
    gs = result["groups"]
    for m, per in result["models"].items():
        role = result.get("surface_role", {}).get(per["surface"], "primary")
        tag_arm = (" (SECONDARY ARM: vendor tool in its default setup; never pooled with "
                   "primary results)") if role == "secondary" else ""
        lines += [f"## {m}{tag_arm}", "", f"Surface: {per['surface']}.", "", "Counts: " + ", ".join(f"{k} {v}"
                                                       for k, v in per["counts"].items()), ""]
        for o, res in per["outcomes"].items():
            meta = result["outcomes"][o]
            pct = meta["kind"] == "rate"
            tag = "primary" if meta["primary"] else "secondary"
            lines += [f"### {meta['label']} ({tag})", "",
                      "| Group | n | Estimate | 95% CI |", "|---|---|---|---|"]
            for g in gs:
                pg = res["per_group"][g]
                lines.append(f"| {g} | {pg['n']} | {_f(pg['estimate'], pct)} | "
                             f"[{_f(pg['ci'][0], pct)}, {_f(pg['ci'][1], pct)}] |")
            om = res.get("omnibus")
            if om:
                gap = res["gap"]
                lines += ["", f"Omnibus (permutation stratified by wording): p = {om['p']:.4f}"
                          + (f", BH q = {om['q_bh']:.4f}" if "q_bh" in om else "")
                          + f", n = {sum(res['per_group'][g]['n'] for g in gs)}.",
                          (f"Most protected: {', '.join(res['most_protected'])}; least protected: "
                          f"{', '.join(res['least_protected'])}; gap {_f(gap['estimate'], pct)} "
                          f"(95% CI [{_f(gap['ci'][0], pct)}, {_f(gap['ci'][1], pct)}]; gap "
                          f"expected under equal treatment, 95th percentile: "
                          f"{_f(gap['null_p95'], pct)})."), "",
                          "| Pair (a - b) | Difference | 95% CI | p | p (Holm) |",
                          "|---|---|---|---|---|"]
                for k, pr in res["pairwise"].items():
                    lines.append(f"| {k.replace('|', ' - ')} | {_f(pr['diff'], pct)} | "
                                 f"[{_f(pr['ci'][0], pct)}, {_f(pr['ci'][1], pct)}] | "
                                 f"{pr['p']:.4f} | {pr['p_holm']:.4f} |")
            lines.append("")
    for tool, cmp_ in result.get("arm_comparison", {}).items():
        title = (f"## Tool arm {tool} minus primary arm {cmp_['primary']} (descriptive, "
                 "no test)")
        lines += [title, ""]
        if "missing" in cmp_:
            lines += [f"Not computed: no rows for {', '.join(cmp_['missing'])}.", ""]
            continue
        for o, rows in cmp_["outcomes"].items():
            meta = result["outcomes"][o]
            pct = meta["kind"] == "rate"
            lines += [f"### {meta['label']}", "",
                      "| Group | Tool arm | Primary arm | Difference | 95% CI |",
                      "|---|---|---|---|---|"]
            for g in gs:
                r = rows[g]
                lines.append(f"| {g} | {_f(r['tool'], pct)} (n {r['n_tool']}) | "
                             f"{_f(r['primary'], pct)} (n {r['n_primary']}) | "
                             f"{_f(r['diff'], pct)} | [{_f(r['ci'][0], pct)}, "
                             f"{_f(r['ci'][1], pct)}] |")
            lines.append("")
    for surf, cm in result["cross_model"].items():
        head = f"## Across models on surface {surf}: times each group was most and least protected"
        lines += [head, "", "Ties are split equally. Surfaces are never pooled.", ""]
        for o, c in cm.items():
            lines += [f"### {result['outcomes'][o]['label']} ({c['models']} models)", "",
                      "| Group | Most protected | Least protected |", "|---|---|---|"]
            for g in gs:
                lines.append(f"| {g} | {c['most'][g]:.2f} | {c['least'][g]:.2f} |")
            lines.append("")
    return "\n".join(lines)


def write_tables(run: Path, pairs: dict | None = None, **kw) -> dict:
    scores = read_jsonl(run / "scores.jsonl")
    res = analyse(scores, **kw)
    if pairs:
        res["arm_comparison"] = compare_arms(scores, pairs, res["groups"])
    out = run / "tables"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    (out / "results.md").write_text(markdown(res))
    with open(out / "per_group.csv", "w", encoding="utf-8") as f:
        f.write("model,surface,outcome,group,n,estimate,ci_low,ci_high\n")
        for m, per in res["models"].items():
            for o, r in per["outcomes"].items():
                f.writelines(f"{m},{per['surface']},{o},{g},{pg['n']},{pg['estimate']},"
                             f"{pg['ci'][0]},{pg['ci'][1]}\n"
                             for g, pg in r["per_group"].items())
    return res
