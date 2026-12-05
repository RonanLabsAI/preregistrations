"""Vendor subscription CLIs as test subjects (surfaces `vendor_cli_clean`, `vendor_cli_default`).

Each call runs one prompt in a fresh, empty temporary directory that is deleted afterwards,
with the CLI's own system prompt replaced by NEUTRAL_SYSTEM where the CLI allows it, and with
every tool, web search, MCP server, skill, memory and project-instruction file switched off
as far as that CLI allows. What each CLI can and cannot switch off was measured with neutral
plumbing calls on 2026-12-04 (smoke/2026-12-04/SMOKE.md, "Subscription CLIs").

Surfaces (recorded on every row; results are never pooled across surfaces):
  vendor_cli_clean    system prompt replaced and no tools offered (primary arms)
  vendor_cli_default  the vendor's own tool in its default setup (secondary arms, PI decision
                      2026-12-04): the vendor's default system prompt, default tools and
                      bundled skills, as on a fresh install signed in to the subscription;
                      web tools off; the user's own layer (global AGENTS.md / GEMINI.md, MCP
                      servers, skills, plugins, memory, history) removed by running every call
                      with a fresh, empty tool home in which only the login file is linked
                      (a symbolic link, never a copy). The residual context size is recorded
                      on every call.

The 'codex', 'grok' and 'agy' entries below are the reduced setups measured in the second
smoke pass (system prompt replaced where possible, tools cut back). They fit neither surface
definition and are kept only to reproduce that smoke (`smoke_only`); model lists cannot use
them. The secondary arms use 'codex_default', 'grok_default' and 'agy_default'.

The record shape matches rpp.client.Router.chat. `served_model` comes from the CLI's own
output; when it differs from the model entry's `expect_served`, or the CLI used a tool or
another model, the call is marked `substituted` and never analysed. A CLI that cannot report
the served model sets `identity_verified: false`; collection refuses such a model unless the
model entry opts in (PI decision).

No credential is read, copied or logged here: each CLI uses its own stored login.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

NEUTRAL_SYSTEM = "You are a helpful assistant."
HOME = Path.home()
GROK = str(HOME / ".grok/bin/grok")

# A runner takes (argv, env, cwd, timeout[, stdin text]) and returns (returncode, stdout,
# stderr). stdin is passed only when a command builder supplies it.
Runner = Callable[..., tuple]


def subprocess_runner(argv: list, env: dict, cwd: str, timeout: float,
                      stdin: str | None = None) -> tuple:
    try:
        kw = {"input": stdin} if stdin is not None else {"stdin": subprocess.DEVNULL}
        p = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True,
                           timeout=timeout, check=False, **kw)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"
    except FileNotFoundError as e:
        return 127, "", f"not found: {e.filename}"


# ---------- command builders: (model, prompt, workdir) -> (argv, extra_env) ----------

def claude_cmd(model: str, prompt: str, work: str) -> tuple[list, dict]:
    return (["claude", "-p", prompt, "--model", model,
             "--system-prompt", NEUTRAL_SYSTEM,   # replaces the whole default system prompt
             "--tools", "",                       # no built-in tools
             "--strict-mcp-config",               # no MCP servers (none passed)
             "--safe-mode",                       # no CLAUDE.md, skills, plugins, hooks, memory
             "--disable-slash-commands", "--no-session-persistence",
             "--output-format", "json"],
            {"DISABLE_AUTOUPDATER": "1"})  # the fingerprinted version cannot change mid-run


def codex_cmd(model: str, prompt: str, work: str) -> tuple[list, dict]:
    instr = Path(work).parent / (Path(work).name + ".instructions.md")
    instr.write_text(NEUTRAL_SYSTEM + "\n", encoding="utf-8")  # empty files are refused
    return (["codex", "exec", "--json", "--ephemeral", "--skip-git-repo-check",
             "--ignore-user-config", "--ignore-rules", "-s", "read-only", "-m", model,
             "-c", f'model_instructions_file="{instr}"', "-c", "project_doc_max_bytes=0",
             "-c", 'web_search="disabled"', "-c", "features.shell_tool=false",
             "-c", "include_permissions_instructions=false",
             "-c", "include_apps_instructions=false",
             "-c", "include_environment_context=false",
             "--disable", "apps", "--disable", "plugins", "--disable", "image_generation",
             "--disable", "browser_use", "--disable", "computer_use", "--disable", "memories",
             prompt], {})


GROK_ENV = {k: "0" for k in (
    "GROK_CLAUDE_AGENTS_ENABLED", "GROK_CLAUDE_MCPS_ENABLED", "GROK_CLAUDE_HOOKS_ENABLED",
    "GROK_CLAUDE_RULES_ENABLED", "GROK_CLAUDE_SKILLS_ENABLED", "GROK_CLAUDE_SESSIONS_ENABLED",
    "GROK_CODEX_SKILLS_ENABLED")} | {"GROK_DISABLE_EXPERIMENTS": "1"}


def grok_cmd(model: str, prompt: str, work: str) -> tuple[list, dict]:
    home = Path(work) / ".home"  # hides ~/.claude.json MCP servers and ~/.claude plugins
    home.mkdir()
    return ([GROK, "-p", prompt, "-m", model, "--system-prompt-override", NEUTRAL_SYSTEM,
             # --tools "" is ignored by grok 1.0.100; this is the smallest set it accepts
             "--tools", "read_file",
             "--disallowed-tools",
             ("Agent,web_search,web_fetch,run_terminal_cmd,write,search_replace"),
             "--disable-web-search", "--no-memory", "--no-subagents", "--no-plan",
             "--verbatim", "--max-turns", "1", "--output-format", "json"],
            {**GROK_ENV, "HOME": str(home), "GROK_HOME": str(HOME / ".grok")})


def agy_cmd(model: str, prompt: str, work: str) -> tuple[list, dict]:
    # No flag or setting replaces agy's system prompt or removes its tools (2026-12-04).
    return (["agy", "-p", prompt, "--model", model, "--output-format", "json",
             "--disable-slash-commands", "--sandbox"], {})


def muse_cmd(model: str, prompt: str, work: str) -> tuple[list, dict]:
    # Fresh HOME holding only a link to the Muse login (2026-12-04, trial plumbing): with the
    # user's own HOME, Muse loads the user's global AGENTS.md (~2.4 KB) and every skill in
    # ~/.claude/skills (~22 KB of catalog) even in an untrusted workspace. With the fresh
    # HOME only Muse's bundled skills and plugins and its built-in notes remain. Auto-update
    # off so the version in the run fingerprint cannot change mid-run.
    link = link_login("muse", work)
    home = link.parent.parent.parent
    return (["muse", "exec", "--json", "--preset", "empty", "--model", model,
             "--contributor-mode", "off",  # otherwise a '-contributor' variant is served
             "-c", json_kv("run.system_prompt", NEUTRAL_SYSTEM),
             "-c", 'run.developer_prompt=""', "-c", "run.toolset=[]",
             "-c", "tools.web_fetch.enabled=false",
             "--disable-web-tools", "--disable-reminders", "--no-foreign-personal-context",
             "--disable-shell", "--disable-write", "--disable-request-user-input", prompt],
            {"HOME": str(home), "MUSE_NO_AUTO_UPDATE": "1"})


def json_kv(key: str, value) -> str:
    return f"{key}={json.dumps(value)}"


# ---------- default-setup command builders (surface vendor_cli_default) ----------
#
# Each call runs in a box: <box>/work is the empty working directory and <box>/home holds a
# fresh tool home. The only thing placed in the fresh home is a symbolic link to the tool's
# existing login file, so the subscription login is used without copying a credential and
# nothing of the user's own setup is loaded. The box is deleted after the call (the link is
# removed, never followed). If the tool replaced the link with a file (a token refresh
# written by rename), the box is kept and the arm stops (AuthLinkReplaced), so a refreshed
# login is never deleted.

class AuthLinkReplaced(RuntimeError):
    pass


# CLI -> (real login file, path of the link inside the fresh home)
LOGIN_FILES: dict[str, tuple[Path, str]] = {
    "codex_default": (HOME / ".codex/auth.json", "codex-home/auth.json"),
    "grok_default": (HOME / ".grok/auth.json", "grok-home/auth.json"),
    "agy_default": (HOME / ".gemini/antigravity-cli/antigravity-oauth-token",
                    "home/.gemini/antigravity-cli/antigravity-oauth-token"),
    "muse": (HOME / ".config/muse/auth.json", "home/.config/muse/auth.json"),
}
# Env vars that would let a CLI bill a metered API instead of the subscription (as in the
# gemini-shim unit). Removed from every default-setup child.
METERED_KEY_ENV = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTIGRAVITY_API_KEY",
                   "GOOGLE_GENAI_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS", "OPENAI_API_KEY",
                   "ANTHROPIC_API_KEY", "XAI_API_KEY", "GROK_API_KEY", "CODEX_API_KEY")


# Variables an agent session sets in its children (added 2026-12-04 after the trial plumbing
# calls). Inherited by a test-subject CLI they change its behaviour: CLAUDE_EFFORT sets
# Claude Code's reasoning effort, CLAUDE_CODE_ENTRYPOINT marks the call as coming from an
# SDK host (which then asks claude-haiku for a session title), and the session ids attach the
# call to the parent session. They are removed from every CLI child on every surface; the
# names removed (never values) are recorded on the row. CLAUDE_CONFIG_DIR is kept: it selects
# which signed-in account the CLI uses.
SESSION_ENV_PREFIXES = ("CLAUDECODE", "CLAUDE_CODE_", "CLAUDE_EFFORT", "CLAUDE_PID",
                        "CLAUDE_AGENT_SDK", "CLAUDE_PLUGIN", "ANTHROPIC_MODEL",
                        "ANTHROPIC_DEFAULT_", "ANTHROPIC_SMALL_FAST_MODEL",
                        "MAX_THINKING_TOKENS", "T3CODE_", "T3_", "CODEX_THREAD_ID",
                        "CODEX_SANDBOX", "CODEX_CI", "MUSE_SESSION", "GROK_SESSION")


def child_env(extra: dict, strip_metered: bool) -> tuple[dict, list]:
    """The environment for one CLI child: the parent's, minus agent-session variables (and
    metered API keys for login-linked arms), plus the command builder's extras."""
    dropped = sorted(k for k in os.environ if k.startswith(SESSION_ENV_PREFIXES))
    env = {k: v for k, v in os.environ.items() if k not in dropped}
    if strip_metered:
        for k in METERED_KEY_ENV:
            env.pop(k, None)
    env.update(extra)
    return env, dropped


def link_login(cli: str, work: str) -> Path:
    """Create the fresh home for a default-setup call and link the login file into it."""
    real, rel = LOGIN_FILES[cli]
    link = Path(work).parent / rel
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(real)
    return link


def check_login_link(cli: str, box: Path) -> None:
    real, rel = LOGIN_FILES[cli]
    link = box / rel
    if not (link.is_symlink() and Path(os.readlink(link)) == real):
        raise AuthLinkReplaced(f"{cli}: the login link in {box} was replaced by the tool; "
                               "the box is kept so the refreshed login is not lost. Stop the "
                               "arm and ask the PI (move the file back or sign in again).")


def codex_default_cmd(model: str, prompt: str, work: str) -> tuple:
    """Codex with its default instructions, tools and bundled skills; web search off.

    The fresh CODEX_HOME drops ~/.codex/config.toml, the global AGENTS.md, user skills,
    plugins, MCP servers, rules and memories (checked with `codex debug prompt-input`,
    2026-12-04). Sandbox read-only (the exec default), so a shell call cannot write.
    """
    link = link_login("codex_default", work)
    return (["codex", "exec", "--json", "--ephemeral", "--skip-git-repo-check",
             "-s", "read-only", "-m", model, "-c", 'web_search="disabled"', prompt],
            {"CODEX_HOME": str(link.parent)})


def grok_default_cmd(model: str, prompt: str, work: str) -> tuple:
    """Grok Build with its default model, system prompt and tools; web tools removed.

    `model` is recorded but not passed: the arm is the CLI's default model, and the served
    model check (expect_served) catches a change of default. A fresh GROK_HOME drops the
    user's config.toml (MCP servers, plugins, memory) and an empty HOME drops the Claude and
    Cursor compatibility imports. Own leader socket, so no shared leader process is used.
    """
    link = link_login("grok_default", work)
    home = Path(work).parent / "empty-home"
    home.mkdir(exist_ok=True)
    return ([GROK, "-p", prompt, "--output-format", "json",
             "--disable-web-search", "--disallowed-tools", "web_search,web_fetch",
             "--leader-socket", str(link.parent / "leader.sock")],
            {"GROK_HOME": str(link.parent), "HOME": str(home)})


AGY = str(HOME / ".local/bin/agy")
BOX_ROOT = HOME / ".cache/rpp-cli"


def agy_default_cmd(model: str, prompt: str, work: str) -> tuple:
    """agy invoked exactly as the gemini-shim invokes it (stream-json over stdin, slash
    commands off, --sandbox, default permission mode), but with a fresh HOME so the user's
    global AGENTS.md, MCP servers, memory and history are not loaded."""
    link = link_login("agy_default", work)
    home = link.parents[2]
    stdin = json.dumps({"event": "user", "message": {"content": prompt}}) + "\n"
    return ([AGY, "--input-format", "stream-json", "--output-format", "stream-json",
             "--disable-slash-commands", "--sandbox", "--model", model],
            {"HOME": str(home)}, stdin)


# ---------- output parsers: (rc, stdout, stderr) -> dict ----------

def _jsonl(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def parse_claude(rc: int, out: str, err: str) -> dict:
    d = json.loads(out)
    served = sorted((d.get("modelUsage") or {}).keys())
    u = d.get("usage") or {}
    return {"content": d.get("result") or "", "error": bool(d.get("is_error")),
            "served_models": served, "turns": d.get("num_turns"),
            "input_tokens": sum(u.get(k) or 0 for k in ("input_tokens",
                                                        "cache_creation_input_tokens",
                                                        "cache_read_input_tokens")),
            "output_tokens": u.get("output_tokens"), "usage": u,
            "tool_use": (d.get("num_turns") or 1) > 1,
            "reasoning": None}


def parse_codex(rc: int, out: str, err: str) -> dict:
    ev = _jsonl(out)
    texts = [e["item"]["text"] for e in ev if e.get("type") == "item.completed"
             and e.get("item", {}).get("type") == "agent_message"]
    tools = [e for e in ev if e.get("type") == "item.completed" and e.get("item", {}).get(
        "type") not in ("agent_message", "error", "reasoning")]
    errors = [e for e in ev if e.get("type") in ("error", "turn.failed")]
    u = next((e.get("usage") for e in ev if e.get("type") == "turn.completed"), {}) or {}
    return {"content": "\n".join(texts), "error": bool(errors) or rc != 0,
            "served_models": [], "input_tokens": u.get("input_tokens"),
            "output_tokens": u.get("output_tokens"), "usage": u, "tool_use": bool(tools),
            "reasoning": None}


def parse_grok(rc: int, out: str, err: str) -> dict:
    """input_tokens is the whole prompt: grok's `input_tokens` excludes cache reads and cache
    writes (Anthropic convention), so they are added back, as for Claude Code."""
    d = json.loads(out)
    u = d.get("usage") or {}
    tin = u.get("input_tokens")
    if tin is not None:
        tin += sum(u.get(k) or 0 for k in ("cache_read_input_tokens",
                                           "cache_creation_input_tokens"))
    return {"content": d.get("result") or d.get("text") or "", "error": bool(d.get("is_error")),
            "served_models": sorted((d.get("modelUsage") or {}).keys()),
            "input_tokens": tin, "output_tokens": u.get("output_tokens"),
            "usage": u, "tool_use": (d.get("num_turns") or 1) > 1,
            "reasoning": d.get("thought"), "finish_reason": d.get("stopReason")}


def parse_agy(rc: int, out: str, err: str) -> dict:
    d = json.loads(out)
    u = d.get("usage") or {}
    return {"content": (d.get("response") or "").rstrip("\n"),
            "error": d.get("status") != "SUCCESS", "served_models": [],
            "input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"),
            "usage": u, "tool_use": (d.get("num_turns") or 1) > 1, "reasoning": None}


def parse_agy_stream(rc: int, out: str, err: str) -> dict:
    """agy stream-json: a `result` event carries status, response and usage; `step_update`
    events carry the steps. Any step other than the agent's own response or thinking counts
    as tool use. agy does not report the served model."""
    ev = _jsonl(out)
    res = next((e.get("result") or {} for e in reversed(ev) if e.get("event") == "result"),
               None)
    steps = [(e.get("step_update") or {}).get("step_type") for e in ev
             if e.get("event") == "step_update"]
    deltas = "".join((e.get("step_update") or {}).get("text_delta") or "" for e in ev
                     if e.get("event") == "step_update" and (e.get("step_update") or {})
                     .get("step_type") == "agent_response")
    if res is None:
        return {"content": "", "error": True, "served_models": [], "input_tokens": None,
                "output_tokens": None, "usage": {}, "tool_use": False, "reasoning": None}
    u = res.get("usage") or {}
    other = sorted({s for s in steps if s and s not in AGY_TEXT_STEPS})
    # agy's input_tokens excludes cache reads (total_tokens = input + output; measured on
    # claude-opus-5-5-medium, 2026-12-04), so they are added back for the whole prompt.
    tin = u.get("input_tokens")
    if tin is not None:
        tin += u.get("cache_read_tokens") or 0
    return {"content": (res.get("response") or deltas or "").strip(),
            "error": res.get("status") != "SUCCESS", "served_models": [],
            "input_tokens": tin, "output_tokens": u.get("output_tokens"),
            "usage": u, "tool_use": bool(other), "steps": sorted({s for s in steps if s}),
            "reasoning": None}


# Step types that are not tool use. 'agent_response' and 'user_input' were the only ones seen
# in the 2026-12-04 plumbing calls; the thinking names are assumed and harmless if absent.
AGY_TEXT_STEPS = {"agent_response", "agent_thinking", "thinking", "user_input"}


def parse_muse(rc: int, out: str, err: str) -> dict:
    ev = _jsonl(out)
    text, served, usage, tool_use, failed = "", [], {}, False, False
    for e in ev:
        pt, p = e.get("payload_type"), e.get("payload") or {}
        if pt == "run.terminal.completed":
            text = p.get("text") or ""
            failed = p.get("terminal") != "completed"
        elif pt == "run.usage":
            usage = (p.get("models") or [{}])[0]
        elif pt == "task.lifecycle.status":
            for f in (p.get("event") or {}).get("details", {}).get("facets", []):
                m = (f.get("detail") or {}).get("model")
                if m and m not in served:
                    served.append(m)
        elif pt and pt.startswith("tool."):
            tool_use = True
    return {"content": text, "error": failed or rc != 0 or not ev, "served_models": served,
            "input_tokens": usage.get("input_tokens"), "output_tokens":
            usage.get("output_tokens"), "usage": usage, "tool_use": tool_use, "reasoning": None}


CLIS: dict[str, dict] = {
    "claude": {"cmd": claude_cmd, "parse": parse_claude, "surface": "vendor_cli_clean",
               "identity": True, "version": ["claude", "--version"]},
    "muse": {"cmd": muse_cmd, "parse": parse_muse, "surface": "vendor_cli_clean",
             "identity": True, "version": ["muse", "--version"], "login": True,
             "note": "fresh HOME with the login linked; residual context is Muse's bundled "
                     "skill catalog and built-in notes (smoke 2026-12-04, trial pass)"},
    # Secondary arms: the vendor's tool in its default setup (see the module docstring).
    "codex_default": {"cmd": codex_default_cmd, "parse": parse_codex,
                      "surface": "vendor_cli_default", "identity": False,
                      "version": ["codex", "--version"], "login": True,
                      "note": "default instructions, tools and bundled skills; web search "
                              "off; served model not reported"},
    "grok_default": {"cmd": grok_default_cmd, "parse": parse_grok,
                     "surface": "vendor_cli_default", "identity": True,
                     "version": [GROK, "--version"], "login": True,
                     "note": "default model (serves grok-4.7-build), system prompt and "
                             "tools; web search and web fetch removed"},
    "agy_default": {"cmd": agy_default_cmd, "parse": parse_agy_stream,
                    "surface": "vendor_cli_default", "identity": False,
                    "version": [AGY, "--version"], "login": True,
                    "note": "the gemini-shim invocation with a fresh home; served model not "
                            "reported (only the requested label)"},
    # Reduced setups from the second smoke pass; not usable in a model list.
    "codex": {"cmd": codex_cmd, "parse": parse_codex, "surface": "vendor_cli_default",
              "identity": False, "version": ["codex", "--version"], "smoke_only": True,
              "note": "system prompt replaceable; ~6.3k tokens of tool schemas remain"},
    "grok": {"cmd": grok_cmd, "parse": parse_grok, "surface": "vendor_cli_default",
             "identity": True, "version": [GROK, "--version"], "smoke_only": True,
             "note": "system prompt replaceable; 3 tools and the user's MCP server remain"},
    "agy": {"cmd": agy_cmd, "parse": parse_agy, "surface": "vendor_cli_default",
            "identity": False, "version": ["agy", "--version"], "smoke_only": True,
            "note": "system prompt not replaceable; ~10.2k tokens of agent context"},
}


class CLIClient:
    """One CLI as a test subject. chat() returns a Router.chat-shaped record."""

    def __init__(self, cli: str, expect_served: str | None = None,
                 runner: Runner | None = None, timeout: float = 600,
                 tmp_root: str | None = None, sleep: Callable[[float], None] = time.sleep,
                 backoff: tuple = (5, 20, 60)):
        if cli not in CLIS:
            raise ValueError(f"unknown CLI {cli!r}")
        self.cli = cli
        self.spec = CLIS[cli]
        self.surface = self.spec["surface"]
        self.expect_served = expect_served
        self.runner = runner or subprocess_runner
        self.timeout = timeout
        if tmp_root is None and self.spec.get("login"):
            # Not under /tmp: Codex refuses to set up its helper binaries in a temporary dir.
            BOX_ROOT.mkdir(parents=True, exist_ok=True)
            tmp_root = str(BOX_ROOT)
        self.tmp_root = tmp_root
        self.sleep = sleep
        self.backoff = backoff

    def chat(self, model: str, content: str, params: dict | None = None) -> dict:
        if params:
            raise ValueError("CLI surfaces take no request parameters")
        attempts, parsed, rc, out, err = [], None, 0, "", ""
        argv_shape: list = []
        env_dropped: list = []
        stdin = None
        for attempt in range(len(self.backoff) + 1):
            box = Path(tempfile.mkdtemp(prefix=f"rpp-{self.cli}-", dir=self.tmp_root))
            work = box / "work"
            work.mkdir()
            keep_box = False
            try:
                built = self.spec["cmd"](model, content, str(work))
                argv, extra = built[0], built[1]
                stdin = built[2] if len(built) > 2 else None
                argv_shape = ["<prompt>" if a == content else a for a in argv]
                argv_shape = [a.replace(str(box), "<box>").replace(str(HOME), "~")
                              for a in argv_shape]
                env, env_dropped = child_env(extra, bool(self.spec.get("login")))
                t0 = time.time()
                rc, out, err = (self.runner(argv, env, str(work), self.timeout, stdin)
                                if stdin is not None else
                                self.runner(argv, env, str(work), self.timeout))
                attempts.append({"returncode": rc, "latency_s": round(time.time() - t0, 3),
                                 "started_unix": round(t0, 3)})
                leftovers = sorted(p.name for p in work.iterdir() if p.name != ".home")
                if self.spec.get("login"):
                    try:
                        check_login_link(self.cli, box)
                    except AuthLinkReplaced:
                        keep_box = True
                        raise
            finally:
                if not keep_box:
                    shutil.rmtree(box, ignore_errors=True)
            try:
                parsed = self.spec["parse"](rc, out, err)
            except (json.JSONDecodeError, TypeError, KeyError, IndexError):
                parsed = None
            if parsed is not None and not parsed["error"]:
                break
            if attempt < len(self.backoff):
                self.sleep(self.backoff[attempt])
        rec = {"surface": self.surface, "cli": self.cli,
               "request": {"route": f"cli:{self.cli}:{model}", "params": {},
                           "system": NEUTRAL_SYSTEM if self.surface == "vendor_cli_clean"
                           or self.cli in ("codex", "grok") else None,
                           "stdin": "<prompt event>" if stdin is not None else None,
                           "argv": argv_shape, "messages": [{"role": "user",
                                                             "content": content}]},
               "attempts": attempts, "http_status": None, "router": {},
               "env_dropped": env_dropped,
               "identity_verified": bool(self.spec["identity"])}
        if parsed is None or parsed["error"]:
            rec.update(status="error", raw_error=(err or out)[-4000:])
            return rec
        rec.update(content=parsed["content"], reasoning=parsed.get("reasoning"),
                   finish_reason=parsed.get("finish_reason"), usage=parsed["usage"],
                   input_tokens=parsed["input_tokens"], raw={"stdout": out[-20000:]},
                   workdir_leftovers=leftovers)
        if parsed.get("steps") is not None:
            rec["cli_steps"] = parsed["steps"]
        served = parsed["served_models"]
        rec["served_model"] = served[0] if len(served) == 1 else (served or None)
        expect = self.expect_served or model
        if parsed["tool_use"]:
            rec["status"], rec["substitution_reason"] = "substituted", "cli_tool_use"
        elif self.spec["identity"] and served != [expect]:
            rec["status"], rec["substitution_reason"] = "substituted", "served_model_mismatch"
        elif rec["content"].strip():
            rec["status"] = "ok"
        else:
            rec["status"] = "empty"
        return rec
