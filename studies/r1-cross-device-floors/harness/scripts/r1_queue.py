"""R1 per-device queue: runs this device's plan runs in plan order over ssh, one at a time.

usage: R1_HOST_<DEV>=host R1_GPU_UUID_<DEV>=uuid python3 scripts/r1/r1_queue.py --device rtx6000 [--arm transfer ...]
Skips a run whose results/r1/<run_id>/run_meta.json exists and has no "aborted" key; an aborted
run dir is renamed to <run_id>.aborted-<UTC timestamp> and rerun once (a second abort stops the queue);
stops at the first failure
(card: any run whose engine config differs is discarded and rerun, decided by the analysis, not here). Requires an
active fleet claim whose id starts with mom-r1-. Events: logs/r1/<device>.events.log (UTC).
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import launch as L  # noqa: E402

def claim_held() -> bool:
    out = subprocess.run(["fleet-claims", "active"], capture_output=True, text=True).stdout
    try:
        items = json.loads(out)
    except Exception:
        return False
    items = list(items.values()) if isinstance(items, dict) else items
    return any(str(c.get("id", "")).startswith("mom-r1-") and not c.get("released") for c in items)

OFFLINE_ARMS = ("transfer", "matched_rane", "full_set", "warmup")  # the HTTP screen, adapter, cost and logprob arms have
# their own runners (r1_http.py, r1_cost.py; adapter LoRA serving and the item limit are not in r1_offline yet)


def meta_is_clean(meta) -> bool:
    """Done only when run_meta.json exists and carries no 'aborted' key."""
    return isinstance(meta, dict) and "aborted" not in meta


def decide_existing(meta, retried: bool) -> str:
    if meta is None:
        return "run"
    if meta_is_clean(meta):
        return "skip"
    return "stop" if retried else "archive_and_rerun"


def decide_after_run(meta, retried: bool) -> str:
    if meta is None:
        return "fail"
    if meta_is_clean(meta):
        return "finish"
    return "stop" if retried else "archive_and_rerun"


def aborted_dir_name(run_id: str, timestamp: str = None) -> str:
    ts = timestamp or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return f"{run_id}.aborted-{ts}"


def results_base(device=None) -> str:
    """fix15: device-side results dir; native (venv) devices write under their lab_root, docker hosts under mom-lab/r1."""
    nat = L.NATIVE_DEVICES.get(device) if device else None
    return f"{nat['lab_root']}/results/r1" if nat else "$HOME/mom-lab/r1/results/r1"


def fetch_run_meta(host: str, run_id: str, device=None):
    """run_meta.json dict via ssh cat, or None when missing/unreadable."""
    remote = f"cat {results_base(device)}/{run_id}/run_meta.json"
    r = subprocess.run(["ssh", host, remote], capture_output=True, text=True)
    if r.returncode != 0 or not (r.stdout or "").strip():
        return None
    try:
        return json.loads(r.stdout)
    except Exception:
        return None


def archive_aborted_run(host: str, run_id: str, device=None) -> str:
    """Rename the aborted run dir aside on the device; returns the archive name."""
    name = aborted_dir_name(run_id)
    base = results_base(device)
    subprocess.run(["ssh", host, f"mv {base}/{run_id} {base}/{name}"], capture_output=True, text=True)
    return name


def image_digest_cmd(image: str) -> list[str]:
    """Host command that resolves the pinned image's repo digest (C3)."""
    return ["docker", "image", "inspect", "--format", "{{index .RepoDigests 0}}", image]

def fetch_native_build_id(host: str, device: str) -> str:
    """Build identity of a native (venv) device: vllm/torch/cuda versions from the pinned wheel's venv."""
    nat = L.NATIVE_DEVICES[device]
    r = subprocess.run(["ssh", host, f". {nat['venv']}/bin/activate && {L.NATIVE_BUILD_ID_CMD}"],
                       capture_output=True, text=True)
    out = [x for x in (r.stdout or "").splitlines() if x.startswith("wheel:")]
    if r.returncode != 0 or not out:
        raise RuntimeError(f"could not resolve the native build id on {host} (rc={r.returncode})")
    return out[-1].strip()


def fetch_image_digest(host: str, image: str = None) -> str:
    """Repo digest of `image` on the device host, via ssh. Raises on failure/empty."""
    image = image or L.PIN_IMAGE
    remote = L.shell_cmd(image_digest_cmd(image))  # quoted: the Go template has spaces
    r = subprocess.run(["ssh", host, remote], capture_output=True, text=True)
    digest = (r.stdout or "").strip().splitlines()
    digest = digest[0].strip() if digest else ""
    if r.returncode != 0 or not digest:
        raise RuntimeError(f"could not resolve image digest for {image} on {host} (rc={r.returncode})")
    return digest

def select_runs(plan: dict, device: str, arms=None, mode=None) -> list[dict]:
    want = tuple(arms) if arms else OFFLINE_ARMS
    bad = [x for x in want if x not in OFFLINE_ARMS]
    if bad:
        raise SystemExit(f"queue.py runs offline arms only {OFFLINE_ARMS}; not {bad}")
    # fix11 (Deviation 6): --mode splits one device's runs across two boards by batch-invariance mode, so every
    # within-device pair of a mode stays on one board.
    return [r for r in plan["runs"] if r["device"] == device and r["arm"] in want
            and (mode is None or r["mode"] == mode)]

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", required=True); ap.add_argument("--arm", action="append")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mode", choices=["default", "bi"], help="fix11: only this mode's runs (board split)")
    ap.add_argument("--log-tag", default="", help="fix11: events log suffix, e.g. spark2")
    a = ap.parse_args(argv)
    host = os.environ[f"R1_HOST_{a.device.upper()}"]
    runs = select_runs(L.build_plan(), a.device, a.arm, a.mode)
    ev = ROOT / "logs/r1" / (f"{a.device}-{a.log_tag}.events.log" if a.log_tag else f"{a.device}.events.log")
    ev.parent.mkdir(parents=True, exist_ok=True)
    def log(msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S UTC ", time.gmtime()) + msg
        print(line, flush=True); ev.open("a").write(line + "\n")
    log(f"QUEUE {a.device} {len(runs)} runs arms={a.arm or 'all offline'} mode={a.mode or 'all'} host={host}")
    for r in runs:
        retried = False
        while True:
            existing = fetch_run_meta(host, r["run_id"], device=a.device) if not a.dry_run else None
            action = decide_existing(existing, retried) if not a.dry_run else "run"
            if action == "skip":
                log(f"SKIP {r['run_id']} (done)"); break
            if action == "stop":
                log(f"STOP {r['run_id']}: second aborted run; queue stopped"); return 1
            if action == "archive_and_rerun":
                name = archive_aborted_run(host, r["run_id"], device=a.device)
                log(f"ABORTED {r['run_id']} moved aside to {name}; rerunning once")
                retried = True
            if not claim_held():
                log("STOP: no active mom-r1-* fleet claim"); return 2
            if a.dry_run:
                cmd = L.shell_cmd(L.docker_run_cmd(a.device, L.offline_inner(r)))
                print(cmd); break
            try:
                digest = (fetch_native_build_id(host, a.device) if a.device in L.NATIVE_DEVICES
                          else fetch_image_digest(host))  # before each run, on the device host
            except Exception as e:
                log(f"FAIL {r['run_id']} image digest: {e}"); return 1
            cmd = (L.native_run_cmd(a.device, L.offline_inner(r), image_digest=digest) if a.device in L.NATIVE_DEVICES
                   else L.shell_cmd(L.docker_run_cmd(a.device, L.offline_inner(r), image_digest=digest)))
            log(f"START {r['run_id']}"); t0 = time.time()
            rc = subprocess.run(["ssh", host, cmd]).returncode
            after = fetch_run_meta(host, r["run_id"], device=a.device)
            verdict = decide_after_run(after, retried)
            if verdict == "finish" and rc == 0:
                log(f"FINISH {r['run_id']} {time.time() - t0:.0f} s"); break
            if verdict == "archive_and_rerun":
                name = archive_aborted_run(host, r["run_id"], device=a.device)
                log(f"ABORTED {r['run_id']} moved aside to {name}; rerunning once")
                retried = True; continue
            if verdict == "stop":
                log(f"STOP {r['run_id']}: second aborted run; queue stopped"); return 1
            log(f"FAIL {r['run_id']} rc={rc}"); return 1
    log("QUEUE_EMPTY"); return 0

if __name__ == "__main__":
    sys.exit(main())
