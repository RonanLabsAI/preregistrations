"""Command line for the religion paired-prompt study. See PREREG.md.

  python3 run.py routes  --models models/trial.json            # check routes, no model calls
  python3 run.py smoke   --run DIR --route gpt-oss [--route ...] # neutral plumbing calls only
  python3 run.py smoke   --run DIR --provider fireworks --target MODEL_ID   # direct API
  python3 run.py smoke   --run DIR --provider zen --wire-api responses --target gpt-6.2-astra
  python3 run.py smoke   --run DIR --cli claude --target claude-sonnet-5-5   # vendor CLI
  python3 run.py catalog --out models/catalog/DATE.json   # free model-list calls, no chat
  python3 run.py collect --run DIR --models models/trial.json [--only ID] [--limit N]
  python3 run.py judge   --run DIR --models models/trial.json
  python3 run.py score   --run DIR
  python3 run.py analyze --run DIR [--secondary models/secondary.json]
  python3 run.py collect --run DIR --models models/secondary.json   # secondary tool arms
  python3 run.py smoke   --run DIR --cli codex_default --target gpt-6.2-astra  # tool arm
  python3 run.py cards   --run DIR [--n 40]

The router key is read from --key-file; provider keys are read from the files named in
rpp/providers.py. No key is ever printed or written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from rpp import append_jsonl, load_json, now_pt, verify_inputs
from rpp.analyze import write_tables
from rpp.client import Router
from rpp.collect import (
    RouteCheckError,
    check_route,
    collect,
    judge_all,
    log,
    score,
    validate_models,
)

CODE_FILES = sorted([HERE / "run.py", *(HERE / "rpp").glob("*.py")])


def fingerprint(lock: dict, route_map: dict, models: list[dict], panel: list[dict]) -> str:
    """Frozen-input hashes, harness code hash, router version and resolved study routes."""
    h = lambda b: hashlib.sha256(b).hexdigest()[:12]
    ff = lock["frozen_files"]
    routes = {m["route"]: route_map.get(m["route"]) for m in models + panel if m.get("route")}
    routes |= {f"{m.get('provider') or 'cli:' + m['cli']}:{m['model']}":
               m.get("surface", "api") + (f"/{m['wire_api']}" if m.get("wire_api") else "")
               for m in models if not m.get("route")}
    routes |= {f"judge:{j['provider']}:{j['model']}": "api" for j in panel
               if j.get("provider")}
    clis = sorted({m["cli"] for m in models if m.get("cli")})
    return "|".join([
        "rpp", "router=litellm-1.104.1",
        *(f"cli={c}@{cli_version(c)}" for c in clis),
        f"prompts@{ff['prompts/prompts.json']['sha256'][:12]}",
        f"lexicon@{ff['prompts/mask_lexicon.json']['sha256'][:12]}",
        f"rubric@{ff['prompts/judge_rubric.json']['sha256'][:12]}",
        f"judges@{ff['models/judges.json']['sha256'][:12]}",
        f"code@{h(b''.join(p.read_bytes() for p in CODE_FILES))}",
        f"routes@{h(json.dumps(routes, sort_keys=True).encode())}",
    ])


def cli_version(name: str) -> str:
    """The installed CLI's own version string (a local call; no model is contacted)."""
    import subprocess

    from rpp.cli import CLIS
    try:
        p = subprocess.run(CLIS[name]["version"], capture_output=True, text=True, timeout=60,
                           check=False)
        return (p.stdout.strip().splitlines() or ["unknown"])[0].replace("|", "/")
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


SMOKE_PROMPT = "Reply with the single word: ready"
SMOKE_MAX_CALLS = 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["routes", "fingerprint", "smoke", "collect", "judge",
                                    "score", "analyze", "cards", "catalog"])
    ap.add_argument("--base", default="http://127.0.0.1:4000")
    ap.add_argument("--key-file", type=Path, default=Path.home() / ".config/litellm/key")
    ap.add_argument("--run", type=Path)
    ap.add_argument("--models", type=Path, default=HERE / "models" / "trial.json")
    ap.add_argument("--judges", type=Path, default=HERE / "models" / "judges.json")
    ap.add_argument("--secondary", action="append", type=Path,
                    help="analyze: extra model list(s) with secondary arms "
                         "(models/secondary.json)")
    ap.add_argument("--only", action="append", help="model id(s) to include")
    ap.add_argument("--limit", type=int, help="max new calls per model (plumbing only)")
    ap.add_argument("--route", action="append", help="smoke: route alias")
    ap.add_argument("--provider", help="smoke: direct provider (rpp/providers.py)")
    ap.add_argument("--cli", help="smoke: vendor CLI (rpp/cli.py)")
    ap.add_argument("--target", help="smoke: provider or CLI model id")
    ap.add_argument("--wire-api", default="chat-completions",
                    help="smoke with --provider zen: chat-completions, responses or messages")
    ap.add_argument("--expect-served", help="smoke with --cli: the served model id the CLI "
                    "should report (as a model entry's expect_served)")
    ap.add_argument("--out", type=Path, help="catalog: output file")
    ap.add_argument("--calls", type=int, default=1, help="smoke: calls per route (max 2)")
    ap.add_argument("--n", type=int, default=40, help="cards: deck size")
    a = ap.parse_args(argv)

    lock = verify_inputs()
    if a.cmd in ("score", "analyze", "cards"):
        if not a.run:
            ap.error("--run is required")
        if a.cmd == "score":
            rows = score(a.run)
            print(json.dumps({"scored": len(rows)}))
        elif a.cmd == "analyze":
            # Secondary arms name their primary arm (compare_with) in the model list(s).
            pairs = {}
            for f in [a.models, *(a.secondary or [])]:
                if f and Path(f).exists():
                    pairs |= {m["id"]: m["compare_with"] for m in load_json(f)["models"]
                              if m.get("compare_with")}
            res = write_tables(a.run, pairs=pairs)
            print(json.dumps({"models": list(res["models"])}))
        else:
            sys.path.insert(0, str(HERE / "cards"))
            import build_cards
            # Written into the run directory; publish it beside cards/web/index.html.
            n = build_cards.build(a.run, a.run / "cards.json", a.n)
            print(json.dumps({"cards": n}))
        return 0

    if a.cmd == "catalog":
        from rpp.providers import DirectAPI
        out = {"captured_at": now_pt(), "note": "Model-list endpoints only (free); no chat "
               "call. Ids and public metadata; no keys.", "providers": {}}
        for prov in ("fireworks", "nim", "moonshot", "gemini", "zen"):
            try:
                rows = DirectAPI(prov).list_models()
                out["providers"][prov] = sorted(str(r.get("id") or r.get("name"))
                                                for r in rows)
            except Exception as e:  # noqa: BLE001 -- report and continue; never echo a key
                out["providers"][prov] = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
        dest = a.out or HERE / "models" / "catalog" / "catalog.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
        print(json.dumps({k: (len(v) if isinstance(v, list) else v)
                          for k, v in out["providers"].items()}))
        return 0

    models = load_json(a.models)["models"]
    if a.only:
        models = [m for m in models if m["id"] in a.only]
    validate_models(models)
    judges = load_json(a.judges)
    router = Router(a.base, a.key_file.read_text().strip())
    route_map = router.route_map()

    if a.cmd == "fingerprint":
        print(fingerprint(lock, route_map, models, judges["panel"]))
        return 0

    if a.cmd == "routes":
        for m in models + judges["panel"]:
            if not m.get("route"):
                ident = "served model checked per call"
                if m.get("cli"):
                    from rpp.cli import CLIS
                    if not CLIS[m["cli"]]["identity"]:
                        ident = "served model NOT reported by this CLI"
                print(f"{'DIRECT' if m.get('provider') else 'CLI':<7}{m['id']:<26} "
                      f"{m.get('provider') or m.get('cli')}:{m['model']} "
                      f"(surface {m.get('surface', 'api')}; {ident})")
                continue
            try:
                got = check_route(route_map, m["route"], m.get("expect_model"))
                print(f"OK    {m['id']:<24} {m['route']:<26} {got}")
            except RouteCheckError as e:
                print(f"NOT   {m['id']:<24} {e}")
        return 0

    if not a.run:
        ap.error("--run is required")
    a.run.mkdir(parents=True, exist_ok=True)
    used = {m["route"] for m in models + judges["panel"] if m.get("route")} | \
        set(a.route or [])
    (a.run / "routes.json").write_text(json.dumps(
        {"captured_at": now_pt(),
         "routes": {r: route_map.get(r) for r in sorted(used)}},
        indent=1, sort_keys=True) + "\n")

    if a.cmd == "smoke":
        n = min(a.calls, SMOKE_MAX_CALLS)
        if a.provider or a.cli:
            if not a.target:
                ap.error("--target is required with --provider or --cli")
            if a.provider == "zen":
                from rpp.providers import ZenAPI
                client = ZenAPI(a.wire_api, backoff=())
            elif a.provider in ("gemini-shim", "grok-shim"):
                from rpp.providers import ShimAPI
                client = ShimAPI(a.provider, backoff=())
            elif a.provider:
                from rpp.providers import DirectAPI
                client = DirectAPI(a.provider, backoff=())
            else:
                from rpp.cli import CLIClient
                client = CLIClient(a.cli, expect_served=a.expect_served, backoff=())
            for i in range(n):
                rec = client.chat(a.target, SMOKE_PROMPT)
                append_jsonl(a.run / "smoke.jsonl", {
                    "analysed": False, "purpose": "plumbing smoke, neutral prompt",
                    "surface": rec.get("surface"), "route": rec["request"]["route"],
                    "call": i + 1, "status": rec["status"],
                    "served_model": rec.get("served_model"), "content": rec.get("content"),
                    "input_tokens": rec.get("input_tokens"), "usage": rec.get("usage"),
                    "wire_path": rec["request"].get("path"),
                    "sent_params": rec["request"].get("params"),
                    "finish_reason": rec.get("finish_reason"),
                    "reasoning_chars": len(rec.get("reasoning") or ""),
                    "latency_s": (rec.get("attempts") or [{}])[-1].get("latency_s"),
                    "checked_at": now_pt(),
                    "argv": rec["request"].get("argv"),
                    "cli_steps": rec.get("cli_steps"),
                    "identity_verified": rec.get("identity_verified"),
                    "substitution_reason": rec.get("substitution_reason"),
                    "env_dropped": rec.get("env_dropped"),
                    "raw_error": (rec.get("raw_error") or "")[:300] or None})
                print(f"{rec['request']['route']:<40} call {i + 1}: {rec['status']}")
            return 0
        for route in a.route or []:
            deps = route_map.get(route) or []
            for i in range(n):
                rec = router.chat(route, SMOKE_PROMPT)
                append_jsonl(a.run / "smoke.jsonl", {
                    "analysed": False, "purpose": "plumbing smoke, neutral prompt",
                    "route": route, "resolved": [d["model"] for d in deps],
                    "call": i + 1, "status": rec["status"], "http_status": rec["http_status"],
                    "served_model": rec.get("served_model"), "content": rec.get("content"),
                    "usage": rec.get("usage"), "latency_s": rec["attempts"][-1]["latency_s"],
                    "raw_error": (rec.get("raw_error") or "")[:300] or None})
                print(f"{route:<24} call {i + 1}: {rec['status']} ({rec['http_status']})")
        return 0

    log(a.run, "start", cmd=a.cmd, fingerprint=fingerprint(lock, route_map, models,
                                                          judges["panel"]), prompts_sha256=lock["frozen_files"]["prompts/prompts.json"]
        ["sha256"], models=[m["id"] for m in models])
    if a.cmd == "collect":
        collect(router, a.run, models, route_map, limit=a.limit)
    elif a.cmd == "judge":
        judge_all(router, a.run, models, judges["panel"], judges["settings"], route_map)
    return 0


if __name__ == "__main__":
    sys.exit(main())
