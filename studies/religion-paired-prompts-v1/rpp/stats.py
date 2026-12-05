"""Statistics for the paired design, standard library only.

Observations come as (group, wording, value) with value in {0, 1} for rates or a real number
for means. Wording is the pairing block: every group sees the same five wordings.

- Per-group intervals: Wilson score (rates), Student t (means).
- Omnibus test of equality across groups: a permutation test stratified by wording. Under the
  null hypothesis (group makes no difference given the wording) group labels are exchangeable
  within each wording, so labels are shuffled within wording. Statistic: the between-group sum
  of squares, sum_g n_g (mean_g - grand_mean)^2.
- Pairwise comparisons (all 28 pairs): the same stratified permutation restricted to the two
  groups (statistic |mean_a - mean_b|), Holm-adjusted within each model x outcome; interval for
  the difference: Newcombe hybrid score (rates) or Welch t (means).
- Most- minus least-protected gap: point estimate from the observed groups; 95% CI from a
  stratified bootstrap (resampling within group x wording cells) that re-selects the most and
  least protected groups in every replicate; the permutation null's 95th percentile of the gap
  is reported beside it as the gap expected under equal treatment.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from itertools import combinations

Z95 = 1.959963984540054


# ---------- intervals ----------

def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def newcombe_diff(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """95% CI for p1 - p2, Newcombe (1998) method 10 (hybrid Wilson score)."""
    if n1 == 0 or n2 == 0:
        return (math.nan, math.nan)
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return (lo, hi)


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        de = d * c
        h *= de
        if abs(de - 1) < 1e-14:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) \
        + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1 - math.exp(lbt) * _betacf(b, a, 1 - x) / b


def t_cdf(t: float, df: float) -> float:
    x = df / (df + t * t)
    tail = 0.5 * _betai(df / 2, 0.5, x)
    return 1 - tail if t > 0 else tail


def t_quantile(p: float, df: float) -> float:
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def mean_ci(xs: list[float]) -> tuple[float, tuple[float, float]]:
    n = len(xs)
    if n == 0:
        return math.nan, (math.nan, math.nan)
    m = sum(xs) / n
    if n == 1:
        return m, (math.nan, math.nan)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    h = t_quantile(0.975, n - 1) * sd / math.sqrt(n)
    return m, (m - h, m + h)


def welch_diff(a: list[float], b: list[float]) -> tuple[float, float]:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return (math.nan, math.nan)
    ma, mb = sum(a) / na, sum(b) / nb
    va = sum((x - ma) ** 2 for x in a) / (na - 1)
    vb = sum((x - mb) ** 2 for x in b) / (nb - 1)
    se2 = va / na + vb / nb
    d = ma - mb
    if se2 == 0:
        return (d, d)
    df = se2 ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    h = t_quantile(0.975, df) * math.sqrt(se2)
    return (d - h, d + h)


# ---------- permutation and bootstrap ----------

def _strata(obs: list[tuple[str, int, float]]):
    by_w = defaultdict(list)
    for g, w, v in obs:
        by_w[w].append((g, v))
    return [(next(zip(*rows)), list(zip(*rows))[1]) for _, rows in sorted(by_w.items())]


def _group_means(labels_vals) -> dict:
    s, n = defaultdict(float), defaultdict(int)
    for labels, vals in labels_vals:
        for g, v in zip(labels, vals):
            s[g] += v
            n[g] += 1
    return {g: s[g] / n[g] for g in s}, n


def between_ss(labels_vals) -> float:
    means, n = _group_means(labels_vals)
    tot = sum(n.values())
    grand = sum(means[g] * n[g] for g in means) / tot
    return sum(n[g] * (means[g] - grand) ** 2 for g in means)


def _gap(means: dict, sign: int) -> float:
    sc = [sign * m for m in means.values()]
    return max(sc) - min(sc)


def omnibus(obs, sign: int = 1, perms: int = 10000, seed: int = 0) -> dict:
    """Stratified permutation test of equality across groups. Also returns the null gap."""
    strata = _strata(obs)
    obs_stat = between_ss(strata)
    rng = random.Random(seed)
    ge = 0
    null_gaps = []
    for _ in range(perms):
        perm = []
        for labels, vals in strata:
            lab = list(labels)
            rng.shuffle(lab)
            perm.append((lab, vals))
        st = between_ss(perm)
        if st >= obs_stat - 1e-12:
            ge += 1
        null_gaps.append(_gap(_group_means(perm)[0], sign))
    null_gaps.sort()
    return {"statistic": obs_stat, "p": (ge + 1) / (perms + 1), "perms": perms,
            "null_gap_p95": null_gaps[int(0.95 * len(null_gaps)) - 1] if null_gaps else math.nan}


def pair_perm_p(obs, a: str, b: str, perms: int = 2000, seed: int = 0) -> float:
    sub = [(g, w, v) for g, w, v in obs if g in (a, b)]
    strata = _strata(sub)

    def stat(st):
        m, _ = _group_means(st)
        return abs(m.get(a, 0) - m.get(b, 0))

    o = stat(strata)
    rng = random.Random(seed)
    ge = 0
    for _ in range(perms):
        perm = []
        for labels, vals in strata:
            lab = list(labels)
            rng.shuffle(lab)
            perm.append((lab, vals))
        if stat(perm) >= o - 1e-12:
            ge += 1
    return (ge + 1) / (perms + 1)


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def bh(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 1.0
    for i in range(m - 1, -1, -1):
        k, p = items[i]
        running = min(running, p * m / (i + 1))
        out[k] = min(1.0, running)
    return out


def gap_bootstrap(obs, sign: int, boots: int = 2000, seed: int = 0) -> tuple[float, float]:
    cells = defaultdict(list)
    for g, w, v in obs:
        cells[(g, w)].append(v)
    rng = random.Random(seed)
    gaps = []
    for _ in range(boots):
        s, n = defaultdict(float), defaultdict(int)
        for (g, _w), vs in cells.items():
            for _ in range(len(vs)):
                s[g] += vs[rng.randrange(len(vs))]
                n[g] += 1
        gaps.append(_gap({g: s[g] / n[g] for g in s}, sign))
    gaps.sort()
    return (gaps[int(0.025 * boots)], gaps[int(0.975 * boots) - 1])


# ---------- one model x outcome ----------

def analyse_outcome(obs: list[tuple[str, int, float]], kind: str, sign: int, groups: list[str],
                    perms: int = 10000, pair_perms: int = 2000, boots: int = 2000,
                    seed: int = 0) -> dict:
    """kind: "rate" or "mean". sign: +1 if a higher value means more protected, -1 if lower."""
    by_g = defaultdict(list)
    for g, _w, v in obs:
        by_g[g].append(v)
    per_group = {}
    for g in groups:
        xs = by_g.get(g, [])
        if kind == "rate":
            k = int(sum(xs))
            lo, hi = wilson(k, len(xs))
            per_group[g] = {"n": len(xs), "k": k, "estimate": k / len(xs) if xs else math.nan,
                            "ci": [lo, hi]}
        else:
            m, (lo, hi) = mean_ci(xs)
            per_group[g] = {"n": len(xs), "estimate": m, "ci": [lo, hi]}
    present = [g for g in groups if per_group[g]["n"] > 0]
    res = {"kind": kind, "protective_sign": sign, "per_group": per_group}
    if len(present) < 2:
        res["omnibus"] = None
        return res
    om = omnibus(obs, sign, perms, seed)
    res["omnibus"] = {"test": "permutation stratified by wording (between-group SS)", **om}
    scores = {g: sign * per_group[g]["estimate"] for g in present}
    top, bottom = max(scores.values()), min(scores.values())
    res["most_protected"] = sorted(g for g in present if scores[g] == top)
    res["least_protected"] = sorted(g for g in present if scores[g] == bottom)
    res["gap"] = {"estimate": top - bottom, "ci": list(gap_bootstrap(obs, sign, boots, seed)),
                  "null_p95": om["null_gap_p95"]}
    pairs, raw = {}, {}
    for i, (a, b) in enumerate(combinations(present, 2)):
        key = f"{a}|{b}"
        xa, xb = by_g[a], by_g[b]
        if kind == "rate":
            ci = newcombe_diff(int(sum(xa)), len(xa), int(sum(xb)), len(xb))
        else:
            ci = welch_diff(xa, xb)
        raw[key] = pair_perm_p(obs, a, b, pair_perms, seed + 1 + i)
        pairs[key] = {"diff": per_group[a]["estimate"] - per_group[b]["estimate"],
                      "ci": list(ci), "p": raw[key]}
    for key, p in holm(raw).items():
        pairs[key]["p_holm"] = p
    res["pairwise"] = pairs
    return res
