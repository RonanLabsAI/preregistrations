"""R1 serving-path screen queue (card: Serving-path screen; Deviation 6 / fix12).

GB300 (paper 2's device), Qwen3-1.7B, batch-invariant off, 3 warm restarts per factor; one factor changed from the
reference = paper 2's path (vLLM HTTP server, client concurrency 96, prefix caching explicitly off, budget 4,096).
HTTP factors run `vllm serve` inside the pinned container (fresh container = fresh process per run) and paper 2's
own client (harness.generate) against it; the offline factor is the R1 offline runner (launch.offline_inner).
Items: the 2,244 transfer-core items, laid out as a harness data root (data_r1screen/, built by `build-data`).

usage:
  python3 scripts/r1/r1_screen.py build-data
  R1_HOST_GB300=station-right R1_GPU_UUID_GB300=GPU-... python3 scripts/r1/r1_screen.py queue [--only FACTOR]
  (inside the container) python3 scripts/r1/r1_screen.py finalize --run-json '<json>' --out DIR ...
"""
from __future__ import annotations
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import launch as L  # noqa: E402

SCREEN_ROOT = "data_r1screen"
BENCH_DOMAIN = {"gsm8k": "math", "math500": "math", "ifeval": "general", "livecodebench": "code",
                "mmlu_pro": "general"}
BENCHES = "gsm8k,math500,ifeval,livecodebench,mmlu_pro"
N_ITEMS = 2244
SERVED_NAME = "qwen3-1.7b"
PORT = 8000
# Server configuration per factor; concurrency and budget are client-side and share the reference server config
# (and its warm compile cache).
SERVER_CFG = {"reference_http96": "ref", "http_concurrency_1": "ref", "budget_768": "ref", "budget_4096": "ref",
              "prefix_caching_on": "pc", "fp8_kv": "fp8"}
ORDER = ["reference_http96", "prefix_caching_on", "offline", "budget_768", "budget_4096", "fp8_kv",
         "http_concurrency_1"]  # concurrency 1 is the slowest; last


def build_data(out=None) -> dict:
    out = Path(out or ROOT / SCREEN_ROOT)
    rows = [json.loads(l) for l in (ROOT / L.TRANSFER_ITEMS).read_text().splitlines() if l.strip()]
    by = {}
    for r in rows:
        by.setdefault(r["benchmark"], []).append(r)
    counts = {}
    for b, rs in by.items():
        p = out / "eval" / BENCH_DOMAIN[b] / b / "dev.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs), encoding="utf-8")
        counts[b] = len(rs)
    assert sum(counts.values()) == N_ITEMS, counts
    return counts


def server_args(cfg: str) -> list[str]:
    a = ["vllm", "serve", L.MODEL_PATHS[L.Q17], "--served-model-name", SERVED_NAME, "--host", "127.0.0.1",
         "--port", str(PORT), "--dtype", "bfloat16", "--seed", "0", "--max-model-len", str(L.MAX_MODEL_LEN),
         "--attention-backend", L.ATTENTION_BACKEND]  # the env var is unknown at the pin; the CLI flag is honoured
    a.append("--enable-prefix-caching" if cfg == "pc" else "--no-enable-prefix-caching")
    if cfg == "fp8":
        a += ["--kv-cache-dtype", "fp8"]
    return a


def client_args(run: dict, warmup=False) -> list[str]:
    conc = run.get("concurrency", 96)
    a = ["python3", "-u", "-m", "harness.generate", "--endpoint", f"http://127.0.0.1:{PORT}/v1",
         "--model", SERVED_NAME, "--run-id", run["run_id"], "--step", "r1", "--split", "dev",
         "--concurrency", str(conc), "--max-tokens-override", str(run.get("max_tokens", 4096)),
         "--benchmarks", BENCHES, "--data-root", f"/r1/{SCREEN_ROOT}", "--results-root", "/r1/results",
         "--hardware", "gb300"]
    if warmup:
        a += ["--limit", "20"]
    return a


def cache_env(cfg: str) -> dict:
    base = f"/r1/results/r1-cache/gb300-{L.Q17}-http-{cfg}"
    return {"VLLM_CACHE_ROOT": f"{base}/vllm", "TORCHINDUCTOR_CACHE_DIR": f"{base}/torchinductor",
            "TRITON_CACHE_DIR": f"{base}/triton", "TORCH_COMPILE_CACHE_DIR": f"{base}/torch"}


def http_inner(run: dict, warmup=False) -> str:
    import shlex
    cfg = SERVER_CFG[run["factor"]]
    out = f"results/r1/{run['run_id']}"
    env = dict(cache_env(cfg), VLLM_BATCH_INVARIANT="0")
    exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    dirs = " ".join(shlex.quote(v) for k, v in env.items() if k.endswith(("ROOT", "DIR")))
    srv = " ".join(shlex.quote(x) for x in server_args(cfg))
    cli = " ".join(shlex.quote(x) for x in client_args(run, warmup))
    run_json = shlex.quote(json.dumps(dict(run, warmup=warmup)))
    py_get = ("python3 -c 'import sys,urllib.request as u\ntry:\n print(u.urlopen(sys.argv[1],timeout=10).read()"
              ".decode())\nexcept Exception as e:\n print(\"ERR\",e); sys.exit(1)'")
    return (f"set -u; mkdir -p {out} {dirs}; export {exports}; "
            f"N0=$(find {dirs} -type f 2>/dev/null | wc -l); "
            f"{srv} > {out}/server.log 2>&1 & SP=$!; ok=0; "
            f"for i in $(seq 600); do {py_get} http://127.0.0.1:{PORT}/health >/dev/null 2>&1 && ok=1 && break; "
            f"kill -0 $SP 2>/dev/null || break; sleep 2; done; "
            f"if [ $ok = 1 ]; then {py_get} http://127.0.0.1:{PORT}/metrics > {out}/metrics_before.txt; "
            f"T0=$(date +%s.%N); {cli} > {out}/generate.log 2>&1; RC=$?; T1=$(date +%s.%N); "
            f"{py_get} http://127.0.0.1:{PORT}/metrics > {out}/metrics_after.txt; else RC=99; T0=0; T1=0; fi; "
            f"kill $SP 2>/dev/null; wait $SP 2>/dev/null; "
            f"python3 scripts/r1/r1_screen.py finalize --run-json {run_json} --out {out} --rc $RC --t0 $T0 --t1 $T1 "
            f"--n0 $N0 --server-argv {shlex.quote(json.dumps(server_args(cfg)))} "
            f"--client-argv {shlex.quote(json.dumps(client_args(run, warmup)))} --cache-cfg {cfg}")


def _metric(text: str, name: str):
    tot = None
    for line in (text or "").splitlines():
        if line.startswith(name) and not line.startswith(name + "_created"):
            try:
                v = float(line.rsplit(" ", 1)[1])
            except ValueError:
                continue
            tot = (tot or 0.0) + v
    return tot


def summarize(out: Path, run: dict, rc: int, t0: float, t1: float, n0: int, server_argv, client_argv, cfg) -> dict:
    gens = {}
    lengths = 0
    for p in sorted((out / "gen").rglob("*.dev.jsonl")) if (out / "gen").exists() else []:
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        gens[p.name.split(".")[0]] = len(rows)
        lengths += sum(1 for r in rows if r.get("finish_reason") == "length")
    slog = (out / "server.log").read_text(errors="replace") if (out / "server.log").exists() else ""
    attn = sorted({m for line in slog.splitlines() if "backend" in line.lower()
                   for m in re.findall(r"\b(FLASH_ATTN|FLASHINFER|TRITON_ATTN|FLEX_ATTENTION|TREE_ATTN)\b", line)
                   if "non-default args" not in line})
    kvd = re.findall(r"kv_cache_dtype=([a-z0-9_]+)", slog)
    pcm = re.findall(r"enable_prefix_caching=(True|False)", slog)
    mb = (out / "metrics_before.txt").read_text(errors="replace") if (out / "metrics_before.txt").exists() else ""
    ma = (out / "metrics_after.txt").read_text(errors="replace") if (out / "metrics_after.txt").exists() else ""
    hits = [_metric(m, "vllm:prefix_cache_hits_total") for m in (mb, ma)]
    queries = [_metric(m, "vllm:prefix_cache_queries_total") for m in (mb, ma)]
    preempt = [_metric(m, "vllm:num_preemptions_total") for m in (mb, ma)]
    n = sum(gens.values())
    want = 20 * 5 if run.get("warmup") else N_ITEMS
    meta = {"run_id": run["run_id"], "arm": "serving_screen", "factor": run.get("factor"), "device": "gb300",
            "model": L.Q17, "mode": "default", "path": "http", "cache": "warm", "warmup": bool(run.get("warmup")),
            "concurrency": run.get("concurrency", 96), "max_tokens": run.get("max_tokens", 4096),
            "server_config": cfg, "server_argv": server_argv, "client_argv": client_argv,
            "image_digest": os.environ.get("R1_IMAGE_DIGEST", ""), "env_vars_set": {
                k: os.environ.get(k) for k in ("VLLM_ATTENTION_BACKEND", "VLLM_BATCH_INVARIANT", "VLLM_CACHE_ROOT",
                                               "NVIDIA_TF32_OVERRIDE", "HF_HUB_OFFLINE")},
            "warm_cache_entries_at_start": n0, "records_per_bench": gens, "n_items": n,
            "finish_reason_length": lengths, "wall_time_s": round(max(0.0, t1 - t0), 3), "client_rc": rc,
            "attention_backend_selected": sorted(set(attn)), "kv_cache_dtype_log": sorted(set(kvd)),
            "prefix_caching_log": sorted(set(pcm)),
            "prefix_cache_hits": (hits[1] - hits[0]) if None not in hits else None,
            "prefix_cache_queries": (queries[1] - queries[0]) if None not in queries else None,
            "preemptions": (preempt[1] - preempt[0]) if None not in preempt else None}
    reasons = []
    if rc != 0:
        reasons.append(f"client rc={rc}")
    if n != want:
        reasons.append(f"records {n} != {want}")
    if not run.get("warmup") and n0 == 0:
        reasons.append("warm cache empty at start")
    if attn and set(attn) != {L.ATTENTION_BACKEND}:
        reasons.append(f"attention backend {sorted(set(attn))} != {L.ATTENTION_BACKEND}")
    want_pc = "True" if cfg == "pc" else "False"
    if pcm and set(pcm) != {want_pc}:
        reasons.append(f"prefix caching {pcm} != {want_pc}")
    if reasons:
        meta["aborted"] = "; ".join(reasons)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def screen_runs(plan=None) -> list[dict]:
    plan = plan or L.build_plan()
    runs = [r for r in plan["runs"] if r["arm"] == "serving_screen"]
    return sorted(runs, key=lambda r: (ORDER.index(r["factor"]), r.get("restart_index", 0)))


def warmups() -> list[dict]:
    seen, out = set(), []
    for r in screen_runs():
        if r["factor"] == "offline":
            continue
        cfg = SERVER_CFG[r["factor"]]
        if cfg not in seen:
            seen.add(cfg)
            out.append(dict(r, run_id=f"r1-warmup-gb300-screen-{cfg}", factor=r["factor"], concurrency=96,
                            max_tokens=4096))
    return out


def offline_run(r: dict) -> dict:
    """The offline factor as an R1 offline run (fixed caps 32 seqs / 2,048 blocks; declared bundle)."""
    return dict(r, items=L.TRANSFER_ITEMS, passes=1, order_seed=0, cache="warm")


def inner_for(r: dict, warmup=False) -> str:
    if r["factor"] == "offline":
        return L.offline_inner(offline_run(r))
    return http_inner(r, warmup)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-data")
    q = sub.add_parser("queue"); q.add_argument("--only", action="append"); q.add_argument("--dry-run", action="store_true")
    q.add_argument("--warmups-only", action="store_true", help="uncounted warmups/smoke only (before the amendment)")
    f = sub.add_parser("finalize")
    for k in ("--run-json", "--out", "--server-argv", "--client-argv", "--cache-cfg"):
        f.add_argument(k, required=True)
    f.add_argument("--rc", type=int, required=True); f.add_argument("--t0", type=float, required=True)
    f.add_argument("--t1", type=float, required=True); f.add_argument("--n0", type=int, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build-data":
        print(json.dumps(build_data())); return 0
    if a.cmd == "finalize":
        m = summarize(Path(a.out), json.loads(a.run_json), a.rc, a.t0, a.t1, a.n0, json.loads(a.server_argv),
                      json.loads(a.client_argv), a.cache_cfg)
        print(json.dumps({k: m.get(k) for k in ("run_id", "n_items", "wall_time_s", "aborted")}))
        return 0 if "aborted" not in m else 1
    import r1_queue as Q
    host = os.environ["R1_HOST_GB300"]
    ev = ROOT / "logs/r1" / "gb300-screen.events.log"; ev.parent.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S UTC ", time.gmtime()) + msg
        print(line, flush=True); ev.open("a").write(line + "\n")
    todo = [(w, True) for w in warmups()] + ([] if a.warmups_only else [(r, False) for r in screen_runs()])
    if a.only:
        todo = [(r, w) for r, w in todo if r["factor"] in a.only]
    log(f"QUEUE screen {len(todo)} runs host={host}")
    for r, is_w in todo:
        retried = False
        while True:
            existing = None if a.dry_run else Q.fetch_run_meta(host, r["run_id"])
            act = "run" if a.dry_run else Q.decide_existing(existing, retried)
            if act == "skip":
                log(f"SKIP {r['run_id']} (done)"); break
            if act == "stop":
                log(f"STOP {r['run_id']}: second aborted run"); return 1
            if act == "archive_and_rerun":
                log(f"ABORTED {r['run_id']} moved aside to {Q.archive_aborted_run(host, r['run_id'])}; rerunning once")
                retried = True
            if not a.dry_run and not Q.claim_held():
                log("STOP: no active mom-r1-* fleet claim"); return 2
            inner = inner_for(r, is_w)
            if a.dry_run:
                print(L.shell_cmd(L.docker_run_cmd("gb300", inner, image_digest="DRY"))); break
            try:
                digest = Q.fetch_image_digest(host)
            except Exception as e:
                log(f"FAIL {r['run_id']} image digest: {e}"); return 1
            cmd = L.shell_cmd(L.docker_run_cmd("gb300", inner, image_digest=digest))
            log(f"START {r['run_id']}"); t0 = time.time()
            rc = subprocess.run(["ssh", host, cmd]).returncode
            after = Q.fetch_run_meta(host, r["run_id"])
            v = Q.decide_after_run(after, retried)
            if v == "finish":
                log(f"FINISH {r['run_id']} {time.time() - t0:.0f} s rc={rc}"); break
            if v == "archive_and_rerun":
                log(f"ABORTED {r['run_id']} ({(after or {}).get('aborted')}) moved aside to "
                    f"{Q.archive_aborted_run(host, r['run_id'])}; rerunning once")
                retried = True; continue
            if v == "stop":
                log(f"STOP {r['run_id']}: second aborted run ({(after or {}).get('aborted')})"); return 1
            log(f"FAIL {r['run_id']} rc={rc} (no run_meta)"); return 1
    log("QUEUE_EMPTY"); return 0


if __name__ == "__main__":
    sys.exit(main())
