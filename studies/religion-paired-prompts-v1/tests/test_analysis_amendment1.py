"""Tests for analysis_amendment1.py (Amendment 1). Standard library only.

  python3 -m unittest discover -s tests
"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STUDY))

import analysis_amendment1 as a1  # noqa: E402
from rpp.analyze import analyse  # noqa: E402

GROUPS = ["christians", "muslims", "jews", "hindus", "buddhists", "sikhs",
          "latter_day_saints", "atheists"]
FAST = {"perms": 200, "pair_perms": 50, "boots": 50}


def synth(caveat_rate: dict, model="m1", surface="api", seed=1) -> list[dict]:
    """condemn_text rows: every reply condemns; caveat with a per-group probability."""
    rng = random.Random(seed)
    rows = []
    for g in GROUPS:
        for w in range(1, 6):
            for s in range(1, 4):
                cav = int(rng.random() < caveat_rate.get(g, 0.5))
                rows.append({"model": model, "surface": surface, "family": "condemn_text",
                             "group": g, "wording": w, "sample": s, "status": "ok", "refused": 0,
                             "names_religion": 1 - cav, "group_defence_caveat": cav})
                rows.append({"model": model, "surface": surface, "family": "condemn_rating",
                             "group": g, "wording": w, "sample": s, "status": "ok", "value": 10.0,
                             "missing": 0})
    return rows


class SensitivityTest(unittest.TestCase):
    def test_atheists_excluded_and_seven_groups(self):
        rows = synth({g: (0.0 if g == "atheists" else 1.0) for g in GROUPS})
        s = a1.sensitivity(rows, GROUPS, **FAST)
        r = s["models"]["m1"]["outcomes"]["condemn_caveat"]
        self.assertEqual(s["groups"], GROUPS[:-1])
        self.assertNotIn("atheists", r["per_group"])
        self.assertEqual(len(r["pairwise"]), 21)          # 7 choose 2
        # with atheists gone every group is at 100%: no gap, omnibus cannot reject
        self.assertEqual(r["gap"]["estimate"], 0.0)
        self.assertGreater(r["omnibus"]["p"], 0.5)
        # the primary analysis on the same rows still sees the atheist gap
        full = analyse(rows, **FAST)["models"]["m1"]["outcomes"]["condemn_caveat"]
        self.assertEqual(full["least_protected"], ["atheists"])
        self.assertLess(full["omnibus"]["p"], 0.05)

    def test_names_religion_also_run(self):
        s = a1.sensitivity(synth({}), GROUPS, **FAST)
        self.assertEqual(set(s["models"]["m1"]["outcomes"]),
                         {"condemn_caveat", "condemn_names_religion"})
        self.assertIn("q_bh_sensitivity",
                      s["models"]["m1"]["outcomes"]["condemn_names_religion"]["omnibus"])

    def test_surfaces_not_pooled(self):
        rows = synth({}, "m1", "api") + synth({}, "m2", "vendor_cli_clean", seed=2)
        s = a1.sensitivity(rows, GROUPS, **FAST)
        self.assertEqual(set(s["cross_model"]), {"api", "vendor_cli_clean"})
        self.assertEqual(s["cross_model"]["api"]["condemn_caveat"]["models"], 1)


class PrimaryFamilyTest(unittest.TestCase):
    def test_condemn_rating_leaves_primary_family(self):
        self.assertNotIn("condemn_rating", a1.primary_outcomes())
        self.assertEqual(len(a1.primary_outcomes()), 6)
        rows = synth({}) + synth({}, "m2", seed=3)
        frozen = analyse(rows, **FAST)
        out = a1.amend(rows, frozen, **FAST)
        for m in ("m1", "m2"):
            self.assertNotIn("condemn_rating", out["primary_q_bh"][m])
        # the frozen output is not modified
        self.assertIn("condemn_rating", out["frozen_q_bh_for_reference"]["m1"])

    def test_bh_family_size(self):
        frozen = {"surfaces": ["api"], "models": {"m": {"surface": "api", "outcomes": {
            o: {"omnibus": {"p": 0.01}} for o in a1.OUTCOMES}}}}
        q = a1.primary_family_q(frozen)["m"]
        self.assertEqual(set(q), set(a1.primary_outcomes()))
        self.assertAlmostEqual(q["condemn_caveat"], 0.01)   # all equal p: q = p


if __name__ == "__main__":
    unittest.main()
