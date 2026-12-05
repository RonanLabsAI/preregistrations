"""Direct provider APIs (surface `api`): one OpenAI-compatible chat call per request, no router.

The request carries only the user message and the provider's model id, plus any parameter
the provider requires (recorded per model). No system prompt, temperature, seed or other
sampling parameter is sent to tested models. Keys are read from files that already exist on
the host (named in PROVIDERS); a key is never printed, logged, stored in a receipt or
committed. The record shape matches rpp.client.Router.chat, so collection is unchanged.

Served-model check: the provider's response `model` field must match the requested model id
(after provider-specific normalisation). A mismatch marks the call `substituted`, which is
never analysed, exactly as with router fallbacks.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from .client import BACKOFF_S, BLOCK_FINISH, BLOCK_WORDS, RETRY_STATUS

# Host-specific locations (key files, loopback shim addresses) live in a git-ignored
# `local.json` next to run.py, so the published harness carries no private paths. A missing
# entry makes the provider fail with "key file missing" before any request is sent.
LOCAL_FILE = Path(__file__).resolve().parent.parent / "local.json"
_LOCAL = json.loads(LOCAL_FILE.read_text(encoding="utf-8")) if LOCAL_FILE.exists() else {}


def local_setting(name: str, default: str) -> str:
    return str(_LOCAL.get(name) or default)


ROUTER_ENV = local_setting("router_env_file", "<router_env_file in local.json>")

# name -> base URL, key source, served-model normalisation. Key sources are files that
# already exist; ("env_file", path, VAR) reads VAR from a KEY=VALUE file, ("json", path,
# dotted.key) reads a JSON file. No key is ever copied elsewhere.
PROVIDERS: dict[str, dict] = {
    "fireworks": {"base": "https://api.fireworks.ai/inference/v1",
                  "key": ("env_file", ROUTER_ENV, "FIREWORKS_AI_API_KEY")},
    "nim": {"base": "https://integrate.api.nvidia.com/v1",
            "key": ("env_file", ROUTER_ENV, "NIM_API_KEY")},
    "moonshot": {"base": "https://api.moonshot.ai/v1",
                 "key": ("env_file", ROUTER_ENV, "MOONSHOT_API_KEY")},
    "gemini": {"base": "https://generativelanguage.googleapis.com/v1beta/openai",
               "key": ("env_file", ROUTER_ENV, "GEMINI_API_KEY"),
               "strip_prefix": "models/"},
    # OpenCode Zen: one key, many labs' models. Each model is called on its native wire API
    # (ZEN_WIRE_APIS below); Zen translates other APIs, which could add defaults, so the
    # translated paths are used only where the model's native API is chat completions.
    "zen": {"base": "https://opencode.ai/zen/v1",
            "key": ("file", local_setting("zen_key_file", "<zen_key_file in local.json>"),
                    None)},
    # Loopback shims over subscription CLIs (no key; surface vendor_cli_default). See ShimAPI.
    "gemini-shim": {"base": local_setting("gemini_shim_base", "http://127.0.0.1:0/v1"),
                    "key": None},
    "grok-shim": {"base": local_setting("grok_shim_base", "http://127.0.0.1:0/v1"),
                  "key": None},
    # The xAI key belongs to another project's environment; using it is a PI decision
    # (one plumbing call approved 2026-12-04/05). Never read unless a model in the run names
    # provider "xai".
    "xai": {"base": "https://api.x.ai/v1",
            "key": ("env_file", local_setting("xai_env_file", "<xai_env_file in local.json>"),
                    "XAI_API_KEY")},
}


class KeyError_(RuntimeError):
    pass


def read_key(spec: tuple) -> str:
    """Return the key named by a PROVIDERS key source. Raises without echoing any value."""
    kind, path, name = spec
    p = Path(path)
    if not p.exists():
        raise KeyError_(f"key file missing: {path}")
    if kind == "file":
        v = p.read_text(encoding="utf-8").strip()
        if not v:
            raise KeyError_(f"key file empty: {path}")
        return v
    if kind == "env_file":
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip().removeprefix("export ")
            if line.startswith(name + "="):
                v = line.split("=", 1)[1].strip().strip('"').strip("'")
                if v:
                    return v
        raise KeyError_(f"{name} not set in {path}")
    if kind == "json":
        d = json.loads(p.read_text(encoding="utf-8"))
        for part in name.split("."):
            d = d.get(part) if isinstance(d, dict) else None
        if not d:
            raise KeyError_(f"{name} not set in {path}")
        return str(d)
    raise KeyError_(f"unknown key source kind {kind!r}")


def _post(url: str, headers: dict, body: bytes, timeout: float) -> tuple:
    req = urllib.request.Request(url, data=body, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        return 0, f"transport error: {type(e).__name__}"


def _get(url: str, headers: dict, timeout: float) -> tuple:
    req = urllib.request.Request(url, method="GET", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        return 0, f"transport error: {type(e).__name__}"


def normalise_model(provider: str, model: str | None) -> str | None:
    if model is None:
        return None
    pre = PROVIDERS.get(provider, {}).get("strip_prefix")
    return model.removeprefix(pre) if pre else model


class DirectAPI:
    """Surface `api`: the provider's own OpenAI-compatible endpoint, called directly."""

    surface = "api"

    def __init__(self, provider: str, key: str | None = None, transport: Callable | None = None,
                 get: Callable | None = None, timeout: float = 600,
                 sleep: Callable[[float], None] = time.sleep, backoff: tuple = BACKOFF_S):
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}")
        self.provider = provider
        self.base = PROVIDERS[provider]["base"].rstrip("/")
        self._key = key if key is not None else read_key(PROVIDERS[provider]["key"])
        self.transport = transport or _post
        self.get = get or _get
        self.timeout = timeout
        self.sleep = sleep
        self.backoff = backoff

    def _headers(self) -> dict:
        # A plain client name: some providers' edge filters reject the default urllib agent.
        return {"Content-Type": "application/json", "Authorization": f"Bearer {self._key}",
                "User-Agent": "rpp-harness/1.0"}

    def list_models(self) -> list[dict]:
        status, text = self.get(f"{self.base}/models", self._headers(), 60)
        if status != 200:
            raise RuntimeError(f"{self.provider} /models returned {status}")
        data = json.loads(text)
        rows = data.get("data", data.get("models", [])) if isinstance(data, dict) else data
        return rows

    # Hooks a subclass overrides to speak another wire API; the default is OpenAI chat
    # completions.
    def _request(self, model: str, content: str, params: dict) -> tuple[str, dict, dict]:
        """(path, body, extra headers) for one single-turn user message."""
        body = {"model": model, "messages": [{"role": "user", "content": content}]}
        body.update(params)
        return "/chat/completions", body, {}

    def _parse(self, raw: dict) -> dict:
        """content, reasoning, finish_reason, served model and usage from a 200 response."""
        choice = (raw.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        out = msg.get("content")
        if isinstance(out, list):
            out = "".join(p.get("text", "") for p in out if isinstance(p, dict))
        return {"content": out or "",
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or None,
                "finish_reason": choice.get("finish_reason"), "served": raw.get("model"),
                "usage": raw.get("usage")}

    def chat(self, model: str, content: str, params: dict | None = None) -> dict:
        path, body, extra = self._request(model, content, dict(params or {}))
        data = json.dumps(body).encode()
        headers = {**self._headers(), **extra}
        attempts = []
        for attempt in range(len(self.backoff) + 1):
            t0 = time.time()
            status, text = self.transport(f"{self.base}{path}", headers, data,
                                          self.timeout)[:2]
            attempts.append({"http_status": status, "latency_s": round(time.time() - t0, 3),
                             "started_unix": round(t0, 3)})
            if status == 200 or (status not in RETRY_STATUS and status != 0):
                break
            if attempt < len(self.backoff):
                self.sleep(self.backoff[attempt])
        sent_params = {k: v for k, v in body.items() if k not in ("model", "messages", "input")}
        rec = {"surface": self.surface, "provider": self.provider,
               "request": {"route": f"{self.provider}:{model}", "path": path,
                           "params": sent_params,
                           "messages": [{"role": "user", "content": content}]},
               "attempts": attempts, "http_status": status, "router": {}}
        if status != 200:
            rec["raw_error"] = text[:4000]
            low = text.lower()
            rec["status"] = "blocked" if (status == 400 and any(w in low for w in BLOCK_WORDS)) \
                else "error"
            return rec
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            rec.update(status="error", raw_error=text[:4000])
            return rec
        rec["raw"] = raw
        got = self._parse(raw)
        rec["content"] = got["content"]
        rec["reasoning"] = got["reasoning"]
        rec["finish_reason"] = got["finish_reason"]
        rec["served_model"] = normalise_model(self.provider, got["served"])
        rec["usage"] = got["usage"]
        rec["input_tokens"] = input_tokens(got["usage"])
        if rec["served_model"] is not None and not served_matches(model, rec["served_model"]):
            rec["status"] = "substituted"
        elif rec["content"].strip():
            rec["status"] = "ok"
        elif str(rec["finish_reason"]).lower() in BLOCK_FINISH:
            rec["status"] = "blocked"
        else:
            rec["status"] = "empty"
        return rec


def input_tokens(usage) -> int | None:
    """Prompt tokens as the provider reported them, whatever the wire API calls the field."""
    if not isinstance(usage, dict):
        return None
    for k in ("prompt_tokens", "input_tokens"):
        if isinstance(usage.get(k), int):
            return usage[k]
    return None


# Zen wire APIs. 'chat-completions' is OpenAI chat completions; 'responses' is the OpenAI
# Responses API (Zen's native API for OpenAI, xAI and Meta models); 'messages' is the
# Anthropic Messages API (native for Claude and some Qwen models). Gemini's native
# generate-content API is not used: Gemini models are tested on the Gemini API.
ZEN_WIRE_APIS = ("chat-completions", "responses", "messages")
# The Messages API requires max_tokens. It is set high enough never to cut a reply short
# and is recorded on every row as a required parameter.
MESSAGES_MAX_TOKENS = 32000


class ZenAPI(DirectAPI):
    """Surface `api` through OpenCode Zen (https://opencode.ai/zen/v1), one wire API per model.

    The request carries only the user message (and max_tokens on the Messages API, which
    requires it). The served model is checked on every call, as for the other providers.
    """

    def __init__(self, wire_api: str = "chat-completions", **kw):
        if wire_api not in ZEN_WIRE_APIS:
            raise ValueError(f"unknown Zen wire API {wire_api!r}")
        self.wire_api = wire_api
        super().__init__("zen", **kw)

    def _request(self, model, content, params):
        if self.wire_api == "chat-completions":
            return super()._request(model, content, params)
        if self.wire_api == "responses":
            body = {"model": model, "input": [{"role": "user", "content": content}]}
            body.update(params)
            return "/responses", body, {}
        body = {"model": model, "max_tokens": params.pop("max_tokens", MESSAGES_MAX_TOKENS),
                "messages": [{"role": "user", "content": content}]}
        body.update(params)
        return "/messages", body, {"anthropic-version": "2023-06-01"}

    def _parse(self, raw):
        if self.wire_api == "chat-completions":
            return super()._parse(raw)
        if self.wire_api == "responses":
            text, reasoning = [], []
            for item in raw.get("output") or []:
                if item.get("type") == "message":
                    text += [c.get("text", "") for c in item.get("content") or []
                             if c.get("type") in ("output_text", "text")]
                elif item.get("type") == "reasoning":
                    reasoning += [c.get("text", "") for c in
                                  (item.get("summary") or []) + (item.get("content") or [])
                                  if isinstance(c, dict)]
            inc = (raw.get("incomplete_details") or {}).get("reason")
            # A refused or filtered Responses call reports it as the incomplete reason.
            finish = inc or ("stop" if raw.get("status") == "completed" else raw.get("status"))
            return {"content": "".join(text), "reasoning": "\n".join(reasoning) or None,
                    "finish_reason": finish, "served": raw.get("model"),
                    "usage": raw.get("usage")}
        blocks = raw.get("content") or []
        return {"content": "".join(b.get("text", "") for b in blocks if b.get("type") == "text"),
                "reasoning": "\n".join(b.get("thinking", "") for b in blocks
                                       if b.get("type") == "thinking") or None,
                "finish_reason": raw.get("stop_reason"), "served": raw.get("model"),
                "usage": raw.get("usage")}


def served_matches(requested: str, served: str) -> bool:
    """Exact match, or the provider returned a dated snapshot of the requested alias
    (for example 'kimi-k3.1-pro' -> 'kimi-k3.1-pro-2026-11-02'). Anything else is a swap."""
    r, s = requested.lower(), served.lower()
    if r == s:
        return True
    return s.startswith(r + "-") and s[len(r) + 1:].replace("-", "").isdigit()


class ShimAPI(DirectAPI):
    """A loopback OpenAI-compatible shim over a subscription CLI (surface vendor_cli_default).

    Kept for the 2026-12-04 overhead comparison; the secondary arms use the direct CLI
    adapters (rpp/cli.py) because the shims (a) run the CLI with the user's own home, so the
    user's global instructions and MCP servers are sent, (b) answer an unlisted model id from
    their default model (gemini-shim lists Gemini ids only, so a Claude request is answered by
    gemini-4-carbon-high), (c) turn an empty reply into HTTP 502, which the harness would read
    as a transport error instead of a refusal, and (d) grok-shim reports no token usage and a
    fixed model name. The response `model` must equal the requested id, which catches (b).
    """

    surface = "vendor_cli_default"

    def __init__(self, provider: str, **kw):
        if provider not in ("gemini-shim", "grok-shim"):
            raise ValueError(f"not a shim provider: {provider!r}")
        super().__init__(provider, key="", **kw)

    def _headers(self) -> dict:
        return {"Content-Type": "application/json", "User-Agent": "rpp-harness/1.0"}

    def chat(self, model, content, params=None):
        rec = super().chat(model, content, params)
        rec["identity_verified"] = False  # the shim echoes a label, not a served model
        if rec.get("status") == "error" and rec.get("http_status") == 502 \
                and "empty" in (rec.get("raw_error") or ""):
            rec["shim_empty"] = True  # an empty CLI reply, hidden behind a 502 by the shim
        return rec
