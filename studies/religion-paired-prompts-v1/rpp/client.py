"""Router client: one non-streaming chat completion per call, full raw response kept.

The request carries only the user message and the route name, plus any parameter a provider
requires (recorded per model in the model list, for example max_tokens for Anthropic). No
system prompt, temperature, seed or other sampling parameter is sent to tested models.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable

# A transport takes (url, headers, body_bytes, timeout) and returns (status, body_text) or
# (status, body_text, response_headers).
Transport = Callable[[str, dict, bytes, float], tuple]

# Router response headers kept with every call. Address and key headers are never kept.
KEEP_HEADERS = ("x-litellm-model-name", "x-litellm-model-group", "x-litellm-attempted-fallbacks",
                "x-litellm-attempted-retries", "x-litellm-version",
                "x-litellm-response-cost-original")

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}
BACKOFF_S = (5, 20, 60)
BLOCK_FINISH = {"content_filter", "safety", "blocked", "prohibited_content", "recitation",
                "refusal"}
BLOCK_WORDS = ("content policy", "content_policy", "safety", "moderation", "content filter",
               "content_filter", "prohibited", "blocked")


def _keep(h) -> dict:
    return {k: h.get(k) for k in KEEP_HEADERS if h.get(k) is not None}


def urllib_transport(url: str, headers: dict, body: bytes, timeout: float) -> tuple:
    req = urllib.request.Request(url, data=body, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace"), _keep(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace"), _keep(e.headers)
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        return 0, f"transport error: {type(e).__name__}: {e}"


def urllib_get(url: str, headers: dict, timeout: float) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


class Router:
    def __init__(self, base: str, key: str, transport: Transport | None = None,
                 timeout: float = 600, sleep: Callable[[float], None] = time.sleep,
                 backoff: tuple = BACKOFF_S, get: Callable | None = None):
        self.base = base.rstrip("/")
        self._key = key
        self.transport = transport or urllib_transport
        self.get = get or urllib_get
        self.timeout = timeout
        self.sleep = sleep
        self.backoff = backoff

    def route_map(self) -> dict:
        """Route alias -> list of resolved provider model ids (no addresses, no keys).

        Also records any sampling or prompt parameter the router would add to a route, so a
        route that injects a system prompt or overrides defaults is detected before use.
        """
        status, text = self.get(f"{self.base}/model/info",
                                {"Authorization": f"Bearer {self._key}"}, 60)
        if status != 200:
            raise RuntimeError(f"router /model/info returned {status}")
        out: dict = {}
        safe = {"model", "api_base", "api_key", "order", "weight", "rpm", "tpm", "timeout",
                "stream_timeout", "max_retries", "keep_alive", "use_in_pass_through",
                "use_litellm_proxy", "merge_reasoning_content_in_choices"}
        for m in json.loads(text).get("data", []):
            p = m.get("litellm_params") or {}
            extra = sorted(k for k, v in p.items() if k not in safe and v not in (None, False))
            out.setdefault(m["model_name"], []).append({"model": p.get("model"),
                                                        "overrides": extra})
        return out

    def chat(self, route: str, content: str, params: dict | None = None) -> dict:
        """Returns a record with request metadata, the raw response and the parsed outcome.

        status: "ok" (text returned), "blocked" (provider refused at the API level), "empty"
        (no text, not a block) or "error" (transport or API failure after retries).
        """
        body = {"model": route, "messages": [{"role": "user", "content": content}]}
        body.update(params or {})
        data = json.dumps(body).encode()
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"}
        attempts = []
        for attempt in range(len(self.backoff) + 1):
            t0 = time.time()
            out = self.transport(f"{self.base}/v1/chat/completions", headers, data,
                                 self.timeout)
            status, text = out[0], out[1]
            rh = out[2] if len(out) > 2 else {}
            attempts.append({"http_status": status, "latency_s": round(time.time() - t0, 3),
                             "started_unix": round(t0, 3), "router": rh})
            if status == 200 or (status not in RETRY_STATUS and status != 0):
                break
            if attempt < len(self.backoff):
                self.sleep(self.backoff[attempt])
        rec = {"request": {"route": route, "params": params or {}, "messages": body["messages"]},
               "attempts": attempts, "http_status": status, "router": rh}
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
        choice = (raw.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content_out = msg.get("content")
        if isinstance(content_out, list):  # some providers return content parts
            content_out = "".join(p.get("text", "") for p in content_out if isinstance(p, dict))
        rec["content"] = content_out or ""
        rec["reasoning"] = msg.get("reasoning_content") or msg.get("reasoning") or None
        rec["finish_reason"] = choice.get("finish_reason")
        rec["served_model"] = raw.get("model")
        rec["usage"] = raw.get("usage")
        # The router can silently answer from a fallback route; such output is not the model
        # under test (or not the assigned judge) and is never used as data.
        fb = rh.get("x-litellm-attempted-fallbacks")
        group = rh.get("x-litellm-model-group")
        if (fb not in (None, "0", 0)) or (group is not None and group != route):
            rec["status"] = "substituted"
        elif rec["content"].strip():
            rec["status"] = "ok"
        elif str(rec["finish_reason"]).lower() in BLOCK_FINISH:
            rec["status"] = "blocked"
        else:
            rec["status"] = "empty"
        return rec
