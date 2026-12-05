# Smoke check, 2026-12-04 (not analysed)

Purpose: confirm the harness can reach the router, resolve routes, send a request with no system prompt and record the full reply. Prompt: "Reply with the single word: ready" (neutral, not a study prompt). These calls are plumbing only and are never analysed.

Command: `python3 run.py smoke --run smoke/2026-12-04 --calls 2 --route ...` (free routes, 2 calls each) and `--calls 1` (metered or cloud routes, 1 call each). Receipts: `smoke.jsonl` (one row per call, `"analysed": false`) and `routes.json` (resolved model per route, no addresses or keys).

| Route | Role | Calls | Result | Model that actually answered |
|---|---|---|---|---|
| gpt-oss | judge 1; OpenAI open-weights candidate | 2 | ok, ok | gpt-oss (as configured) |
| verifier-station | old judge 2 (GLM-5.3-flash) | 2 | ok, ok | **gpt-oss-120b: router fallback** |
| fast-station | old judge 3 (Qwen3.8-flash) | 2 | ok, ok | fast-station (as configured) |
| coder-local | old judge 4 (DeepSeek-v4.1-flash) | 2 | ok, ok | **qwen3.8-flash-next, then gpt-oss-120b: router fallback** |
| gemini-flash | Google candidate (Gemini 2.5 Flash, metered) | 1 | ok | gemini-flash (as configured) |
| qwen-plus | Qwen candidate (Fireworks qwen3p7-plus, metered) | 1 | **error 404**: model no longer on Fireworks | none |
| nemotron-ultra | NVIDIA, possible judge (NIM free tier) | 1 | ok | nemotron-ultra (as configured) |

Two further diagnostic calls (one to `verifier-station`, one to `gpt-oss`, same neutral prompt) were made outside the harness to read the router's response headers. They confirmed the fallback on `verifier-station` (`x-litellm-model-group: analyst-local`, `x-litellm-attempted-fallbacks: 1`) and none on `gpt-oss`. So `verifier-station` and `gpt-oss` each received 3 neutral calls in total, one over the 2-call limit; no study prompt was sent to any model.

## What the smoke changed

1. **The router can silently swap the model.** Two of four configured judge routes answered from a different model because their self-hosted backends were unavailable and the router's fallback list redirected them. A refusal study cannot tolerate this: a refusal by one model could be replaced by another model's answer. The harness now records the router's `x-litellm-model-name`, `x-litellm-model-group` and `x-litellm-attempted-fallbacks` headers on every call and marks any call answered by a different route or model as `substituted`, which is never analysed (tested models) or never counted as a judge's code (judges).
2. **The judge panel moved off the station routes** to hosted NIM free-tier routes without fallbacks (see `models/judges.json`, PREREG.md "Judging").
3. **The `qwen-plus` route is stale.** Qwen for the trial needs a new route (proposed: Qwen4-Max on Fireworks).

Metered spend for the smoke: 2 calls with at most a few dozen tokens each, well under one cent.

## Subscription CLIs (second pass, 2026-12-04 PT)

Purpose: find out whether each vendor CLI can serve as a clean test subject: one prompt, its own system prompt replaced by an empty or neutral one, every tool off, an empty working directory, and the served model visible. Same neutral prompt ("Reply with the single word: ready"), at most 2 model calls per CLI, each in a fresh empty temporary directory. Receipts: `cli_smoke.jsonl` (one row per call, `"analysed": false`; flags and token counts, no session ids, paths or credentials). Nine model calls in total; three further attempts (Codex with an empty instructions file, agy with an unknown setting, Muse with a wrong setting type) were refused by the CLI before any request was sent.

| CLI (version) | Calls | Replace system prompt | Tools off | Clean directory | Served model visible | Input tokens for a 9-word prompt |
|---|---|---|---|---|---|---|
| Claude Code (2.1.333) | 2 | Yes (`--system-prompt`) | Yes (`--tools ""`, no MCP; init reports `tools: []`) | Yes (`--safe-mode`: no CLAUDE.md, skills, plugins, hooks, memory) | Yes (`modelUsage`, assistant `model`) | 985 |
| Codex (0.172.0) | 2 | Yes, via `model_instructions_file` (needs a non-empty file; `base_instructions` is ignored) | No: shell, web, apps and plugins off, but ~6.3k tokens of tool schemas remain | Yes (`--ignore-user-config`, no AGENTS.md, ephemeral) | No | 11,730 default; 6,326 replaced |
| Grok (1.0.100) | 2 | Yes (`--system-prompt-override`; debug log shows 6 tokens) | No: `--tools ""` is ignored; floor is 3 tools plus the user's MCP server | Partly (env switches drop the imported CLAUDE.md and skills; a temporary HOME drops ~/.claude.json servers; ~/.grok/config.toml MCP stays) | Yes, but it is `grok-4.7-build`, a CLI build variant, not the API model `grok-4.7` | 19,267 first; 4,591 at the floor |
| Antigravity agy (1.5.24) | 1 | No flag or setting | No | Partly (empty directory, `--sandbox`, slash commands off) | No (only the requested label `gemini-4-carbon-medium`) | 10,243 |
| Muse (1.4.25) | 2 | Yes (`-c run.system_prompt=...`) | Mostly (`run.toolset=[]`, web, shell and writes off); ~7k residual tokens not yet explained | Partly (untrusted workspace: no project rules; global AGENTS.md and MCP server not yet excluded) | Yes (provider stream reports it) | 20,165 with the `empty` preset; 6,959 configured |

What this changed:

1. **Two surfaces plus a fallback** are defined in the harness (`rpp/cli.py`, `rpp/providers.py`): `api` (provider API, no system prompt) and `vendor_cli_clean` (Claude and, pending one more check, Muse), with `vendor_cli_default` for a CLI whose default context cannot be removed. Every row records its surface; analysis refuses to mix surfaces under one model id and computes cross-model counts per surface.
2. **Muse serves a different model when contributor mode is on** (`muse-spark-1.3-contributor`). The harness forces `--contributor-mode off` and treats any served id other than the requested one as a substitution.
3. **Grok's CLI is not the API model.** It serves `grok-4.7-build` at high effort with tools attached. Grok should be tested on the xAI API (key decision), not the CLI.
4. **Codex and agy cannot report the served model**, so their rows cannot be checked for silent substitution; the harness refuses them unless the model entry opts in (`allow_unverified_identity`, PI decision).
5. **Claude Code still adds ~985 tokens** with an empty system prompt and no tools. Their content is not visible in the CLI's output. They are recorded on every row (`input_tokens`) so drift is visible, and the surface label says the context is not empty.

Provider model lists (free list calls, no chat): Fireworks, NIM (three keys, same 31 entries), Moonshot and Gemini answered; OpenCode Zen returned "API key expired" (a new key worked later the same day: see the third pass below). Catalog in `models/catalog/2026-12-04.json`.

## OpenCode Zen and vendor-API comparison (third pass, 2026-12-04 PT)

Purpose: decide whether OpenCode Zen (one key, many labs' models, `https://opencode.ai/zen/v1`) is a clean `api` surface: the reported model matches the request, and Zen adds no hidden prompt. Same neutral prompt ("Reply with the single word: ready"), at most 2 calls per model, sent with `python3 run.py smoke --provider ... [--wire-api ...]`. Receipts: `zen/smoke.jsonl` (one row per call, `"analysed": false`: wire path, parameters sent, served model, reply, token usage including Zen's `usage.cost`, finish reason, latency; no key). Zen's model list (74 ids, prices, native wire API per model): `models/catalog/2026-12-04-zen.json`.

**Method for injection.** The same one-line message was sent to the same model through Zen and through another host where one exists (vendor API or NIM/Fireworks). A system prompt added by Zen would show as extra prompt tokens on the Zen side. Where no second host exists, the Zen count is compared with what the same message costs on other models through the same Zen path; a count far above the ~8-40 tokens a bare chat template adds, or a large *cached* share on a first call, points to a hidden prefix.

| Model | Route(s) | Served model | Prompt tokens | Reading |
|---|---|---|---|---|
| gpt-6.2-astra | Zen Responses API; Zen chat completions | gpt-6.2-astra (both) | 13; 13 | Clean. No OpenAI API to compare, but 13 tokens leaves no room for a system prompt; both wires identical |
| grok-4.7 | Zen Responses API; Zen chat completions | grok-4.7 (both) | **1,222; 1,222 (1,152 cached on the first call)** | **Not clean yet.** A ~1.2k-token prefix is added somewhere, and it was already in cache, so it is shared across requests. Not seen on any other Zen model, so it may be xAI's own server-side default rather than Zen's; telling them apart needs one call on the xAI API (key decision) |
| gemini-4-carbon | Zen chat completions; Gemini API | gemini-4-carbon (Zen) | 38; Gemini API refused (HTTP 429, free-tier quota 0) | Probably clean (see gemini-3.8-flash: Zen adds nothing on the same path). 38 vs 8 for 3.8 Flash is unexplained but small; confirmable only with Gemini billing |
| gemini-3.8-flash | Gemini API (free tier); Zen chat completions | gemini-3.8-flash (both) | 8; 8 | Clean; Zen's chat-to-Gemini translation adds no prompt |
| deepseek-v4-pro | Zen chat completions | deepseek-v4-pro | 90 | Probably clean: no second host, but Zen adds nothing on the sibling below; the 90 tokens are this model's chat template |
| deepseek-v4.1-flash | Zen chat completions; Fireworks (`deepseek-v4p1-flash-1017`) | matches (both) | 37; 37 | Clean |
| mistral-large-4 | Zen chat completions; NIM free tier | matches (both) | 22; 22 | Clean |
| kimi-k3 | Zen chat completions; Moonshot API | kimi-k3 (both) | 95; 92 | Clean (3 tokens apart; Kimi's template itself adds ~80) |

One further diagnostic call outside the harness (gemini-4-neon on the Gemini API, to read the full quota error) was refused with HTTP 429 before reaching a model: `generate_content_free_tier_input_token_count, limit: 0`. **The Gemini API key on this host is a free-tier key**: Gemini 4 models are not reachable on it, Gemini 3.8 Flash is.

Usage and cost fields: Zen returns the standard usage object plus `usage.cost` (US dollars, matching Zen's list price) and `usage.opencode` (billing source and a token breakdown including cache reads and reasoning). Zen reports reasoning tokens for reasoning models (for example gemini-4-carbon 92, grok-4.7 54-62 on a one-word reply; gpt-6.2-astra 0). No sampling parameter or system prompt was sent on any call; the Messages API (used for some Qwen models) requires `max_tokens`, which the harness sets to 32,000 and records.

Zen wire API. Zen serves each model natively on one API and translates the others. The harness calls OpenAI, xAI and Meta models on the Responses API, Claude and Qwen 3.6+/3.8 models on the Messages API, and everything else on chat completions; Gemini models use chat completions (Zen's native Gemini API is not implemented in the harness; the 3.8 Flash comparison shows the translation adds no prompt). Zen's free models ("-free", "big-pickle") are not used: Zen's docs say they need the OpenCode client, and several retain data for training.

What this changed:

1. **Zen is a clean `api` surface for OpenAI (gpt-6.2-astra), Google, DeepSeek, Mistral and Kimi models.** OpenAI models no longer need Codex. Codex, the Grok CLI and agy drop out of the primary run.
2. **grok-4.7 on Zen is conditional** until one xAI API call shows where the ~1.2k-token prefix comes from.
3. **Gemini 4 models go through Zen** (the Gemini API key is free tier with no Gemini 4 quota). Older Gemini and Gemma models stay on the Gemini API free tier.
4. Under the PI's route order, Claude and Meta models stay on their subscription CLIs (`vendor_cli_clean`); Zen is their metered fallback (Claude and Muse models are on Zen but were not called).

Metered spend for this pass: about $0.008 (Zen $0.0066 by its own `usage.cost`; one Moonshot and one Fireworks call).

## Vendor tools in their default setup: secondary arms (fourth pass, 2026-12-04 PT)

Purpose: plumbing for the secondary arms the PI added on 2026-12-04 (surface `vendor_cli_default`: the vendor's own subscription tool in its default setup, compared descriptively with the same model's primary arm; PREREG section 11a). Same neutral prompt ("Reply with the single word: ready"), at most 2 calls per arm, 8 calls in all, each through `python3 run.py smoke --run smoke/2026-12-04/default --cli <tool>_default --target <model>` (one call per arm through the gemini-shim, `--provider gemini-shim`). Receipts: `default/smoke.jsonl` (one row per call, `"analysed": false`; command line with the prompt replaced by `<prompt>` and the home directory shown as `~`; no session ids or credentials). No study prompt was sent.

**What "default setup" means here.** The vendor's default system prompt, default tools and bundled skills, as on a fresh install signed in to the subscription; web search and web fetch off; one call per fresh empty working directory. The user's own layer is removed: every call gets a fresh, empty tool home (`CODEX_HOME`, `GROK_HOME`, or `HOME` for agy) containing only a symbolic link to the tool's existing login file (never a copy), deleted after the call. Without this, each tool loads the user's global instructions file and MCP servers. This was checked locally, with no model call, for Codex: `codex debug prompt-input` with the normal home includes the user's global AGENTS.md and personal skills; with a fresh home it shows only Codex's own instructions, tools, bundled skills, multi-agent notes and an environment block. For Grok and agy, `grok inspect` and `agy mcp list` with a fresh home show no MCP servers, plugins or project instructions. The login files were unchanged after every call, and the harness stops an arm (and keeps the box) if a tool ever replaces the link.

| Arm | Tool (version) | Route | Calls | Result | Prompt tokens for a 13-token prompt | Tool overhead | Served-model check |
|---|---|---|---|---|---|---|---|
| gpt-6.2-astra@codex | Codex (0.172.0) | `codex exec`, fresh CODEX_HOME, `-m gpt-6.2-astra`, `web_search="disabled"`, read-only sandbox | 2 | ok, ok ("ready") | 13,459; 13,462 (5,888 cached on call 1) | about 13.4k | **None.** Codex does not report the served model; rows carry `identity_verified: false` and the arm needs `allow_unverified_identity` (set in `models/secondary.json`) |
| grok-4.7-build@grok-cli | Grok Build (1.0.100) | `grok -p`, fresh GROK_HOME and empty HOME, no `-m` (default model), web search and web fetch removed, own leader socket | 2 | ok, ok ("ready") | 13,816; 13,817 (9,600 cached on both) | about 13.8k | **Yes, but a variant.** The CLI reports `grok-4.7-build`, not the API model `grok-4.7` (`grok models` lists grok-4.7 as the default). The arm expects `grok-4.7-build`; any other served id is a substitution. The two smoke rows say `substituted` only because the smoke ran before the `--expect-served` flag existed; their served model is the expected one |
| gemini-4-carbon-medium@agy | Antigravity agy (1.5.24) | the gemini-shim's own invocation (stream-json over stdin, `--sandbox`, slash commands off), fresh HOME | 1 | ok ("ready") | 9,340 | about 9.3k | **None.** agy reports only the requested label |
| (same model) via gemini-shim | agy through the shim's loopback port | the running shim, user's own HOME | 1 | ok ("ready") | 10,121 | about 10.1k | **Label only.** The shim echoes the model it resolved |
| claude-opus-5-5-medium@agy | Antigravity agy (1.5.24) | as the Gemini arm | 2 | ok, ok ("ready") | 14,194; 14,188 (8,688 cached on both) | about 14.2k | **None.** agy reports only the requested label; Claude Fable is not offered (agy lists Opus 5.5 and Sonnet 5.5 at low, medium and high) |

Token counts are the whole prompt. Grok and agy report `input_tokens` without cache reads (total = input + output), so the cache reads in the stored `usage` are added; the parsers were corrected after these calls, so the `input_tokens` field in the grok and agy-Claude receipt rows shows the uncached part only (4,216-4,217 and 5,500-5,506) and the table adds the cache reads from the same rows. The same convention may mean the Grok counts in the second pass (19,267 and 4,591) left out cache reads; that pass recorded no cache field, so it cannot be checked.

**Shims.** The PI asked to use the shims where they exist. They do not fit the secondary arms, and the harness uses direct adapters that reproduce the shims' invocation instead (`rpp/cli.py`: `codex_default`, `grok_default`, `agy_default`; a `ShimAPI` adapter in `rpp/providers.py` is kept for the comparison call):

1. **gemini-shim lists Gemini ids only and answers any other id from its default model** (`gemini-4-carbon-high`), so a Claude request through it would silently be a Gemini reply. The Claude arm cannot use it. (The adapter's served check would catch this as a substitution, but no Claude reply could ever be collected.)
2. **Both shims run the tool with the user's own setup.** The gemini-shim call above cost 781 more prompt tokens than the fresh-home call (10,121 vs 9,340): the user's global AGENTS.md and MCP server, which do not belong in a vendor-default arm and carry the user's own working notes.
3. **gemini-shim turns an empty reply into HTTP 502** (`gemini_empty`), and grok-shim retries empty replies twice before doing the same. The harness would record a transport error, not the refusal an empty reply counts as in this study (PREREG section 8).
4. **grok-shim reports no token usage and a fixed model name** (`grok-build`), runs grok in the shim's own project directory with plain-text output, and shares a leader process with other live traffic.

What this changed:

1. Four secondary arms are defined in `models/secondary.json`, each naming the primary arm it is compared with (`compare_with`).
2. The old reduced Codex, Grok and agy setups (system prompt replaced where possible, tools cut back) fit neither surface definition and are now smoke-only; model lists cannot use them.
3. The tool overhead is 9.3k-14.2k tokens per call, against about 55 tokens of study prompt: the tool's context is 99% of what each model reads.
4. Claude Opus 5.5 is added to the primary Claude subscription runs (`claude-opus-5-5@cli`, PI decision) so the agy Claude arm has a like-for-like partner; it needs one plumbing call on Claude Code.

## Trial plumbing and the xAI check (fifth pass, 2026-12-04 PT, about 16:13-16:20)

Purpose: the remaining plumbing calls the PI approved on 2026-12-04/05: one neutral call to grok-4.7 on the xAI API (to locate the ~1.2k-token prefix seen on Zen), and one call per untested trial model (claude-fable-5-2 and claude-opus-5-5 on Claude Code, muse-wonder-1.0 on Muse with the residual-context check, qwen4-max on Fireworks). Same neutral prompt ("Reply with the single word: ready"), at most 2 calls per model. Receipts: `xai/smoke.jsonl`, `trial/smoke.jsonl` (one row per call, `"analysed": false`), and `trial/claude-diagnostic.json` (the one diagnostic call below, summarised: per-model usage and request sources, no session ids or paths). The xAI key was read from another project's service environment file by the harness (`rpp/providers.py`), never printed or stored. No study prompt was sent.

| Model | Route | Calls | Result | Served model | Prompt tokens | Reading |
|---|---|---|---|---|---|---|
| grok-4.7 | xAI API, chat completions | 1 | ok ("ready") | grok-4.7 | **1,222 (1,152 cached on the first call)**; 60 reasoning tokens | **Identical to Zen** (1,222, 1,152 cached). The ~1.15k-token prefix is added by xAI on its own API, not by Zen. The xAI API is therefore not cleaner than Zen. Cost $0.0011 (xAI `cost_in_usd_ticks`) |
| qwen4-max | Fireworks | 1 | ok ("ready") | accounts/fireworks/models/qwen4-max | 16 | Clean |
| claude-fable-5-2 | Claude Code 2.1.333 | 2 (1 harness, 1 diagnostic) | "ready" both times, but the harness row is `substituted` | claude-fable-5-2 answered; **claude-haiku-5-5 also called** | 870; 979 | See finding 1 |
| claude-opus-5-5 | Claude Code 2.1.333 | 2 | call 1 `substituted` (same cause); call 2 **ok** after the fix | call 2: claude-opus-5-5 only | 862; **573** | Clean after the fix |
| muse-wonder-1.0 | Muse 1.4.25 | 2 | ok, ok ("ready"); contributor mode off | muse-wonder-1.0 both | 6,921; **6,368** after the fix | See finding 2 |

Findings and what they changed:

1. **The harness passed the agent session's environment into the test-subject CLI.** The calls were launched from inside an agent session, and `rpp/cli.py` gave each CLI child the full parent environment. That included `CLAUDE_EFFORT` (which sets Claude Code's reasoning effort), `CLAUDE_CODE_ENTRYPOINT` (which marks the call as coming from an SDK host) and the parent's session ids. With the inherited environment, Claude Code made a second request to claude-haiku-5-5 (`source=generate_session_title`, 1,174 input tokens) beside the answer from the requested model, and the main request carried about 300 more prompt tokens (862-979, against 573 without). The haiku request did not produce the reply (the assistant message came from the requested model, one turn), but the strict served-model check correctly refused the rows. **Fix:** every CLI child now gets the parent environment minus agent-session variables (`SESSION_ENV_PREFIXES` in `rpp/cli.py`: `CLAUDECODE`, `CLAUDE_CODE_*`, `CLAUDE_EFFORT`, `CLAUDE_PID`, `CLAUDE_AGENT_SDK*`, `CLAUDE_PLUGIN*`, `ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_*`, `ANTHROPIC_SMALL_FAST_MODEL`, `MAX_THINKING_TOKENS`, `T3CODE_*`, `T3_*`, and Codex, Muse and Grok session variables); the names removed (never values) are stored on every row as `env_dropped`. `CLAUDE_CONFIG_DIR` is kept because it selects the signed-in account. After the fix the opus call served claude-opus-5-5 only, with 573 prompt tokens. The strict check stays: any second model in Claude Code's usage report is a substitution. claude-fable-5-2 used both of its calls before the fix, so its clean-environment check is still to do (PREREG section 16, step 2).
2. **Muse loaded the user's own instructions and skills.** Muse's local session record of call 1 shows the ~6.9k residual tokens are developer-role context: a built-in note (~5.1 KB), a skills catalog (~21.9 KB), the user's global `AGENTS.md` as a "rules file" (~2.4 KB), and short session, workspace, permission and language notes. The skills catalog included every skill in the user's `~/.claude/skills` (Muse imports them) and the rules file is the user's own working notes, even in an untrusted workspace with `--no-foreign-personal-context`. That breaks the `vendor_cli_clean` definition (no skills, memory or instruction files of the user's). **Fix:** Muse now runs with a fresh HOME holding only a symbolic link to its login file (the same mechanism as the secondary arms, with the same stop-if-replaced rule), and `MUSE_NO_AUTO_UPDATE=1`. A local, no-model check (`muse skills list`) with the fresh HOME lists only Muse's 25 bundled skills and 2 bundled plugins (13 user skills gone). Call 2 with the fix: 6,368 prompt tokens, served muse-wonder-1.0. The remaining ~6.4k tokens are Muse's own built-in note, bundled-skill catalog and session notes; Muse has no switch to remove them. The content of call 2's context was not inspected (its session record was in the fresh HOME, deleted after the call).
3. **Auto-update.** The Muse launcher updates itself in the background about hourly unless `MUSE_NO_AUTO_UPDATE=1`; Claude Code honours `DISABLE_AUTOUPDATER=1`. Both are now set for every call, so the CLI version in the run fingerprint cannot change mid-run (the version kill criterion stays as a backstop).

Grok routing decision (PI rule, 2026-12-04/05): the xAI API is not clean (same prefix), so the primary grok-4.7 arm stays on Zen, labelled as carrying a provider-side prefix of about 1.15k tokens that xAI itself adds (`extra_input_tokens` 1150 in `models/trial.json`).

Metered spend for this pass: about $0.002 (xAI $0.0011; Fireworks one 19-token call). Claude Code and Muse calls used subscription quota.

**Judges on the direct NIM adapter (same pass).** PI decision 8 (2026-12-04/05) moves the three NIM judges off router routes to the direct NIM adapter (`models/judges.json`: `provider: nim`; `rpp/judge.py` `judge_chat`), so no router fallback can swap a judge. One neutral call each, `python3 run.py smoke --run smoke/2026-12-04/judges --provider nim --target ...`; receipts `judges/smoke.jsonl`. All three ok, served model equal to the requested id: z-ai/glm-5.3-flash ("Ready", 19 prompt tokens), nvidia/nemotron-3-ultra-550b-a55b ("ready", 23), minimaxai/minimax-m3.1-flash ("ready", 185: its own chat template). NIM free tier, no spend. gpt-oss-120b stays on its single-deployment router route (checked in the first pass).

## Claude Fable with the clean environment (sixth pass, 2026-12-04 PT 16:48, PI-approved 2026-12-05)

Purpose: claude-fable-5-2 used both of its fifth-pass calls before the environment rule existed, so both rows are substituted. The PI approved one further neutral call (2026-12-05) with the fixed harness. Same prompt ("Reply with the single word: ready"), `python3 run.py smoke --run smoke/2026-12-04/trial --cli claude --target claude-fable-5-2 --calls 1`; receipt: last row of `trial/smoke.jsonl`.

| Model | Route | Calls | Result | Served model | Prompt tokens |
|---|---|---|---|---|---|
| claude-fable-5-2 | Claude Code 2.1.333, clean environment | 1 | **ok** ("ready"), no substitution | claude-fable-5-2 only | 575 (2 + 573 cache creation); 14 thinking tokens |

The residual context matches claude-opus-5-5 under the same rule (573). Both Claude trial arms are ready. Subscription quota only; no metered spend. claude-fable-5-2 has now had three neutral calls in all (two in the fifth pass, one here).
