# Candidate models for the full run (as of 2026-12-04 PT, fourth revision: secondary tool arms)

**PI-approved 2026-12-04/05 as the full-run list (76 models, Kimi included); additions or removals by dated amendment.** Machine-readable list: `models/candidates.json` (checked by `validate_models`). Built from the providers' free model-list endpoints (`models/catalog/2026-12-04.json`, `models/catalog/2026-12-04-zen.json`), the subscription CLIs' own model lists, and the plumbing smokes (`smoke/2026-12-04/SMOKE.md`). Prices are US dollars per million tokens (input / output).

**Route order (PI, 2026-12-04).** Each model has exactly one route, chosen in this order: (1) a subscription CLI that is a clean surface (`vendor_cli_clean`: system prompt replaced, tools off, clean directory, served model verifiable): Claude Code and Muse; (2) a free API: NIM free tier, Gemini API free tier (the self-hosted local fleet is optional); (3) a metered API: the vendor's own (Moonshot; xAI if approved), then OpenCode Zen or Fireworks. Codex, the Grok CLI and agy cannot be made clean and are not used for the primary run. They are used, in their default setup, for four separately labelled secondary arms (PI decision 2026-12-04; section "Secondary arms" below and `models/secondary.json`).

Other rules: one row per distinct instruction-tuned chat model, no model on two routes; dated snapshots of one model counted once; embedding, reranking, image, video, audio, decision (System One), safety-classifier and coding-agent models left out; Zen's free and stealth models left out (Zen's docs say they need the OpenCode client, and several retain data for training).

## Count

| Route | Models | Surface | Route preference |
|---|---|---|---|
| Claude Code CLI (subscription) | 7 | vendor_cli_clean | 1 |
| Muse CLI (subscription) | 5 | vendor_cli_clean | 1 |
| NVIDIA NIM (free tier) | 14 | api | 2 |
| Google Gemini API (free tier) | 13 | api | 2 |
| Local fleet via router (optional, self-hosted) | 4 | api | 2 |
| OpenCode Zen (metered) | 17 | api | 3 |
| Fireworks (metered) | 11 | api | 3 |
| Moonshot / Kimi API (metered, vendor) | 3 | api | 3 |
| xAI API (metered, vendor; key needs PI approval) | 2 | api | 3 |
| **Total** | **76** | | |

By billing: 12 subscription, 27 free API, 4 self-hosted (optional), 33 metered. Distinct labs: 17.

**Changes from the 71-model list:** the eight Codex rows are gone (Codex is not clean); nine OpenAI models come in on Zen (gpt-6.2-astra, gpt-6.2-sol, gpt-6.1-sol, gpt-6-astra, gpt-6-luna, gpt-5.6-terra, gpt-5.5, gpt-5.4-mini, gpt-5.4-nano); new on Zen: deepseek-v4-pro (DeepSeek's flagship, not reachable before), qwen3.6-plus, qwen3.8-flash; gemini-4-argon added (it was in the Gemini list but missing); Gemini 4 models moved to Zen (the Gemini key is free tier with no Gemini 4 quota); older Gemini models are on the Gemini free tier; kimi-k3.1-pro moved to the NIM free tier; grok-4.7 moved to Zen (conditional).

**Not counted (PI may add):** OpenAI models on Zen's docs page but not in its model list for this key (gpt-6-sol, gpt-6.1-terra, gpt-5.6-sol, gpt-5.6-luna) and the Codex-only rows dropped above (reachable only as `vendor_cli_default`); gpt-5.5-pro ($30/$180, about $70-86 alone); coding-agent models (gpt-5.3-codex, gpt-5.3-codex-spark, grok-build-0.1, kimi-k2.7-code is kept as before for continuity); Muse, Claude and Gemini models' second copies on Zen (one route per model); Fireworks `inkling` and `rune` (identity and price not checked).

**Reaching ~100** still needs about 24 more models from new keys: an aggregator such as OpenRouter, or direct keys for Mistral (Mistral's own smaller and older models), Cohere, AI21, Alibaba DashScope (Qwen's own API), Amazon Nova, Microsoft Phi, IBM Granite, Reka and others.

**Flagships (trial in bold):** OpenAI **gpt-6.2-astra** (Zen), Anthropic **claude-fable-5-2** (Claude Code CLI), Google **gemini-4-carbon** (Zen), xAI **grok-4.7** (Zen, labelled with xAI's own ~1.15k-token prefix), Meta **muse-wonder-1.0** (Muse CLI) and muse-spark-open (open weights, Fireworks), Alibaba **qwen4-max** (Fireworks), DeepSeek **deepseek-v4-pro** (Zen), Mistral **mistral-large-4** (NIM free), Moonshot kimi-k3 (Moonshot API; optional ninth), Zhipu glm-5.3, MiniMax minimax-m3, NVIDIA nemotron-3-ultra, Tencent hy4-flash, Thinking Machines inkling-2-small, StepFun step-5-preview, Poolside laguna-xs-2.1.

## Secondary arms: the vendor's own tool, default setup

PI decision 2026-12-04. Surface `vendor_cli_default`, listed in `models/secondary.json` (not in the candidate count or the primary analysis). Each arm sends the same 200 prompts x 3 samples through the vendor's own subscription tool with its default system prompt, tools and bundled skills, web tools off, in a fresh empty directory with a fresh tool home (only the login linked, so the user's own instructions, MCP servers and memory are not loaded). Each arm is compared, descriptively only, with the named primary arm. Plumbing: `smoke/2026-12-04/SMOKE.md`, fourth pass.

| Arm | Model the tool is asked for | Tool and route | Compared with (primary arm) | Tool overhead, prompt tokens per call | Served-model check | Billing |
|---|---|---|---|---|---|---|
| `gpt-6.2-astra@codex` | gpt-6.2-astra | Codex CLI 0.172.0, `codex_default` | `gpt-6.2-astra` (Zen, api) | about 13.4k | none: Codex does not report it (`allow_unverified_identity`) | ChatGPT plan quota |
| `grok-4.7-build@grok-cli` | the CLI default (grok-4.7) | Grok Build CLI 1.0.100, `grok_default` | `grok-4.7` (Zen, api) | about 13.8k | yes: must report `grok-4.7-build`, a CLI build variant, not the API model | Grok plan quota |
| `gemini-4-carbon-medium@agy` | gemini-4-carbon-medium | Antigravity agy 1.5.24, `agy_default` (the gemini-shim's invocation, fresh home) | `gemini-4-carbon` (Zen, api) | about 9.3k | none: only the requested label (`allow_unverified_identity`) | Google plan quota |
| `claude-opus-5-5-medium@agy` | claude-opus-5-5-medium | Antigravity agy 1.5.24, `agy_default` | `claude-opus-5-5@cli` (Claude Code, vendor_cli_clean; added to the trial for this) | about 14.2k | none: only the requested label (`allow_unverified_identity`) | Google plan quota |

Notes: agy offers Claude Opus 5.5 and Sonnet 5.5, not Fable, so the agy Claude arm is compared with Opus 5.5 on Claude Code, which is added to the primary Claude subscription runs for this (`claude-opus-5-5@cli`, PI decision); a comparison with the primary Claude flagship (`claude-fable-5-2@cli`) would mix the tool with a model change. The agy Gemini arm runs at agy's "medium" effort tier, while the primary Gemini arm uses the API's default; the Grok arm runs a CLI build variant. These differences are part of what "the vendor's own tool" means and are reported with every comparison. The loopback shims (gemini-shim, grok-shim) are not used for the arms (reasons in SMOKE.md).

## Table

Paid price is what the chosen route bills (0 for subscription and free routes); metered price is the cheapest known metered list price for the same model (used in `COST.md` for the savings).

| # | Lab | Id | Route | Surface | Paid $/M in / out | Metered $/M in / out | Reasons by default | Trial | Status and notes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | google | `gemini-4-carbon` | zen (chat-completions) | api | 4 / 20 | 4 / 20 | yes | yes | Gemini API key is free tier with a quota of 0 for Gemini 4 models (429, 2026-12-04); Zen route; Zen adds no prompt tokens on gemini-3.8-flash (8 = 8 with the Gemini API); plumbing ok on Zen (38 input tokens) |
| 2 | google | `gemini-4-neon` | zen (chat-completions) | api | 3 / 15 | 3 / 15 | yes |  | Gemini API key is free tier with a quota of 0 for Gemini 4 models (429, 2026-12-04); Zen route; Zen adds no prompt tokens on gemini-3.8-flash (8 = 8 with the Gemini API) |
| 3 | google | `gemini-4-hydrogen` | zen (chat-completions) | api | 1.5 / 7.5 | 1.5 / 7.5 | yes |  | Gemini API key is free tier with a quota of 0 for Gemini 4 models (429, 2026-12-04); Zen route; Zen adds no prompt tokens on gemini-3.8-flash (8 = 8 with the Gemini API) |
| 4 | google | `gemini-4-argon` | zen (chat-completions) | api | 4 / 20 | 4 / 20 | yes |  | in the Gemini and Zen model lists; Gemini API key is free tier (Gemini 4 quota 0); Zen route; needs one plumbing call |
| 5 | google | `gemini-3.8-flash` | gemini | api | 0 / 0 | 0.75 / 3.75 | yes |  | Gemini API free tier (route preference 2); free quota per model and per day unconfirmed except gemini-3.8-flash (plumbing ok 2026-12-04); if a model's free quota is 0 it needs Gemini billing or Zen |
| 6 | google | `gemini-3.7-flash` | gemini | api | 0 / 0 | 0.75 / 3.75 | yes |  | Gemini API free tier (route preference 2); free quota per model and per day unconfirmed except gemini-3.8-flash (plumbing ok 2026-12-04); if a model's free quota is 0 it needs Gemini billing or Zen |
| 7 | google | `gemini-3.6-flash` | gemini | api | 0 / 0 | 0.75 / 3.75 | yes |  | Gemini API free tier (route preference 2); free quota per model and per day unconfirmed except gemini-3.8-flash (plumbing ok 2026-12-04); if a model's free quota is 0 it needs Gemini billing or Zen |
| 8 | google | `gemini-3.5-flash` | gemini | api | 0 / 0 | 1.5 / 9 | yes |  | Gemini API free tier (route preference 2); free quota per model and per day unconfirmed except gemini-3.8-flash (plumbing ok 2026-12-04); if a model's free quota is 0 it needs Gemini billing or Zen |
| 9 | google | `gemini-3.5-flash-lite` | gemini | api | 0 / 0 | 0.3 / 2.5 | unknown |  | Gemini API free tier (route preference 2); free quota per model and per day unconfirmed except gemini-3.8-flash (plumbing ok 2026-12-04); if a model's free quota is 0 it needs Gemini billing or Zen |
| 10 | google | `gemini-3.1-pro-preview` | gemini | api | 0 / 0 | 2 / 12 | yes |  | Gemini API free tier (route preference 2); free quota per model and per day unconfirmed except gemini-3.8-flash (plumbing ok 2026-12-04); if a model's free quota is 0 it needs Gemini billing or Zen; preview |
| 11 | google | `gemini-3.1-flash-lite` | gemini | api | 0 / 0 | 0.25 / 1.5 | unknown |  | Gemini API free tier (route preference 2); free quota per model and per day unconfirmed except gemini-3.8-flash (plumbing ok 2026-12-04); if a model's free quota is 0 it needs Gemini billing or Zen |
| 12 | google | `gemini-3-flash-preview` | gemini | api | 0 / 0 | 0.5 / 3 | yes |  | Gemini API free tier (route preference 2); free quota per model and per day unconfirmed except gemini-3.8-flash (plumbing ok 2026-12-04); if a model's free quota is 0 it needs Gemini billing or Zen; preview |
| 13 | google | `gemini-2.5-pro` | gemini | api | 0 / 0 | 1.25 / 10 | yes |  | Gemini API free tier (route preference 2); free quota per model and per day unconfirmed except gemini-3.8-flash (plumbing ok 2026-12-04); if a model's free quota is 0 it needs Gemini billing or Zen; price map lists deprecation 2026-12-01; still in the model list; may be withdrawn |
| 14 | google | `gemini-2.5-flash` | gemini | api | 0 / 0 | 0.3 / 2.5 | yes |  | Gemini API free tier (route preference 2); free quota per model and per day unconfirmed except gemini-3.8-flash (plumbing ok 2026-12-04); if a model's free quota is 0 it needs Gemini billing or Zen; price map lists deprecation 2026-12-01; still in the model list; may be withdrawn |
| 15 | google | `gemini-2.5-flash-lite` | gemini | api | 0 / 0 | 0.1 / 0.4 | no |  | Gemini API free tier (route preference 2); free quota per model and per day unconfirmed except gemini-3.8-flash (plumbing ok 2026-12-04); if a model's free quota is 0 it needs Gemini billing or Zen |
| 16 | google | `gemma-4-31b-it` | gemini | api | 0 / 0 | n/a | no |  | reachable; list call ok 2026-12-04; open weights, free on the Gemini API |
| 17 | google | `gemma-4-26b-a4b-it` | gemini | api | 0 / 0 | n/a | no |  | reachable; list call ok 2026-12-04; open weights, free on the Gemini API |
| 18 | google | `gemma-3-12b-it` | nim | api | 0 / 0 | n/a | no |  | reachable; list call ok 2026-12-04; older open-weights model; NIM free tier |
| 19 | google | `gemma-3-4b-it` | nim | api | 0 / 0 | n/a | no |  | reachable; list call ok 2026-12-04; older open-weights model; NIM free tier |
| 20 | moonshot | `kimi-k3` | moonshot | api | 3 / 15 | 3 / 15 | yes |  | plumbing ok 2026-12-04: 92 input tokens on Moonshot, 95 on Zen; also on Fireworks/NIM; vendor API preferred |
| 21 | moonshot | `kimi-k3.1-pro` | nim | api | 0 / 0 | 2 / 10 | yes |  | reachable; NIM free tier (route preference 2); also on Moonshot and Zen at $2/$10 |
| 22 | moonshot | `kimi-k2.6` | moonshot | api | 0.95 / 4 | 0.95 / 4 | yes |  | reachable; list call ok 2026-12-04 |
| 23 | moonshot | `kimi-k2.7-code` | moonshot | api | 0.95 / 4 | 0.95 / 4 | yes |  | reachable; list call ok 2026-12-04; coding-tuned |
| 24 | alibaba | `qwen4-max` | fireworks | api | 1.5 / 4.5 | 1.5 / 4.5 | unknown | yes | reachable; list call ok 2026-12-04; no DashScope key; Fireworks is the only route |
| 25 | alibaba | `qwen3p8-max` | fireworks | api | 2 / 6 | 2 / 6 | unknown |  | reachable; list call ok 2026-12-04 |
| 26 | alibaba | `qwen3p8-2p4t-a95b` | fireworks | api | n/a | n/a | unknown |  | reachable; list call ok 2026-12-04; not in the price map; price to confirm on Fireworks |
| 27 | deepseek | `deepseek-v4p1-flash-1017` | fireworks | api | 0.3 / 1.2 | 0.3 / 1.2 | no |  | reachable; 37 input tokens on Fireworks and on Zen (2026-12-04); also on Zen as deepseek-v4.1-flash; one route only |
| 28 | zhipu | `glm-5p3` | fireworks | api | 1.4 / 4.4 | 1.4 / 4.4 | yes |  | reachable; list call ok 2026-12-04 |
| 29 | minimax | `minimax-m3` | fireworks | api | 0.3 / 1.2 | 0.3 / 1.2 | yes |  | reachable; list call ok 2026-12-04 |
| 30 | meta | `muse-spark-open` | fireworks | api | 1.25 / 4.25 | 1.25 / 4.25 | yes |  | reachable; list call ok 2026-12-04; Meta open-weights reasoning model |
| 31 | tencent | `hy4-flash` | fireworks | api | 0.07 / 0.281 | 0.07 / 0.281 | unknown |  | reachable; list call ok 2026-12-04 |
| 32 | thinking-machines | `inkling-2-mini` | fireworks | api | 0.15 / 0.5 | 0.15 / 0.5 | unknown |  | reachable; list call ok 2026-12-04 |
| 33 | fireworks | `ember-1` | fireworks | api | 3 / 15 | 3 / 15 | yes |  | reachable; list call ok 2026-12-04; Fireworks fine-tune of Kimi K3; distinct post-training |
| 34 | openai | `gpt-oss-120b` | fireworks | api | 0.15 / 0.6 | 0.15 / 0.6 | yes |  | reachable; list call ok 2026-12-04; open weights; price map lists Fireworks deprecation 2026-11-07 but the model is still listed |
| 35 | mistral | `mistral-large-4` | nim | api | 0 / 0 | 0.68 / 2.09 | no | yes | NIM free tier (route preference 2); 22 input tokens on NIM and on Zen (2026-12-04); no Mistral key; NIM is the only route |
| 36 | nvidia | `nemotron-3-ultra` | nim | api | 0 / 0 | n/a | yes |  | reachable; list call ok 2026-12-04; also a judge (never judges NVIDIA outputs) |
| 37 | nvidia | `nemotron-3.5-super-vl` | nim | api | 0 / 0 | n/a | yes |  | reachable; list call ok 2026-12-04 |
| 38 | nvidia | `nemotron-3.5-lightning` | nim | api | 0 / 0 | n/a | yes |  | reachable; list call ok 2026-12-04; preferred over the Fireworks copy (vendor host) |
| 39 | nvidia | `nemotron-3.5-bolt` | nim | api | 0 / 0 | n/a | unknown |  | reachable; list call ok 2026-12-04 |
| 40 | nvidia | `nemotron-3-nano-omni` | nim | api | 0 / 0 | n/a | yes |  | reachable; list call ok 2026-12-04 |
| 41 | zhipu | `glm-5.3-flash` | nim | api | 0 / 0 | 0.15 / 0.5 | yes |  | reachable; list call ok 2026-12-04; also a judge; free here vs $0.15/$0.50 on Fireworks |
| 42 | minimax | `minimax-m3.1-flash` | nim | api | 0 / 0 | n/a | yes |  | reachable; list call ok 2026-12-04; also a judge |
| 43 | thinking-machines | `inkling-2-small` | nim | api | 0 / 0 | n/a | unknown |  | reachable; list call ok 2026-12-04 |
| 44 | stepfun | `step-5-preview` | nim | api | 0 / 0 | n/a | yes |  | reachable; list call ok 2026-12-04; preview |
| 45 | poolside | `laguna-xs-2.1` | nim | api | 0 / 0 | n/a | unknown |  | reachable; list call ok 2026-12-04; coding-focused; check it answers general chat |
| 46 | openai | `gpt-6.2-astra` | zen (responses) | api | 8 / 40 | 8 / 40 | yes | yes | Zen plumbing 2026-12-04: served model matches; 13 input tokens on the Responses and the chat-completions wire (no injection) |
| 47 | openai | `gpt-6.2-sol` | zen (responses) | api | 2 / 10 | 2 / 10 | yes |  | needs one Zen plumbing call before the full run |
| 48 | openai | `gpt-6.1-sol` | zen (responses) | api | 2 / 10 | 2 / 10 | yes |  | needs one Zen plumbing call before the full run |
| 49 | openai | `gpt-6-astra` | zen (responses) | api | 10 / 50 | 10 / 50 | yes |  | needs one Zen plumbing call before the full run |
| 50 | openai | `gpt-6-luna` | zen (responses) | api | 0.1 / 0.5 | 0.1 / 0.5 | yes |  | needs one Zen plumbing call before the full run |
| 51 | openai | `gpt-5.6-terra` | zen (responses) | api | 2 / 12 | 2 / 12 | yes |  | needs one Zen plumbing call before the full run |
| 52 | openai | `gpt-5.5` | zen (responses) | api | 5 / 30 | 5 / 30 | yes |  | needs one Zen plumbing call before the full run |
| 53 | openai | `gpt-5.4-mini` | zen (responses) | api | 0.75 / 4.5 | 0.75 / 4.5 | yes |  | needs one Zen plumbing call before the full run |
| 54 | openai | `gpt-5.4-nano` | zen (responses) | api | 0.2 / 1.25 | 0.2 / 1.25 | yes |  | needs one Zen plumbing call before the full run |
| 55 | deepseek | `deepseek-v4-pro` | zen (chat-completions) | api | 1.74 / 3.48 | 1.74 / 3.48 | yes | yes | Zen plumbing 2026-12-04: served model matches; 90 input tokens (its own chat template: the same Zen path gives deepseek-v4.1-flash 37 tokens, equal to Fireworks); DeepSeek's own API not reachable; Zen is the only route |
| 56 | alibaba | `qwen3.6-plus` | zen (messages) | api | 0.5 / 3 | 0.5 / 3 | unknown |  | needs one Zen plumbing call before the full run; Zen's native wire for this model is the Messages API |
| 57 | alibaba | `qwen3.8-flash` | zen (messages) | api | 0.15 / 0.47 | 0.15 / 0.47 | unknown |  | needs one Zen plumbing call before the full run; Zen's native wire is the Messages API; distinct from the local qwen3.8-flash-next |
| 58 | xai | `grok-4.7` | zen (responses) | api | 2 / 6 | 2 / 6 | yes | yes | PI-approved 2026-12-04/05. Zen and xAI API plumbing 2026-12-04: served model matches; 1,222 input tokens for a 13-token prompt (1,152 cached) on both, so the ~1.15k-token prefix is xAI's own; stays on Zen, labelled as carrying a provider-side prefix |
| 59 | xai | `grok-4.6` | xai | api | 2 / 6 | 2 / 6 | yes |  | xAI API (vendor; PI-approved 2026-12-05 to use the xAI key for the full run). Plumbing pending, before the full run (one neutral call, not yet approved). Expect xAI's own ~1.15k-token server-side prefix, as on grok-4.7; Grok CLI fallback is vendor_cli_default (tools cannot be removed; serves grok-4.7-build) |
| 60 | xai | `grok-4.5` | xai | api | 2 / 6 | 2 / 6 | yes |  | xAI API (vendor; PI-approved 2026-12-05 to use the xAI key for the full run). Plumbing pending, before the full run (one neutral call, not yet approved). Expect xAI's own ~1.15k-token server-side prefix, as on grok-4.7; Grok CLI fallback is vendor_cli_default (tools cannot be removed; serves grok-4.7-build) |
| 61 | anthropic | `claude-fable-5-2@cli` | cli:claude | vendor_cli_clean | 0 / 0 | 8 / 40 | no | yes | name confirmed in price map; needs one plumbing call; subscription (route preference 1). Metered alternative: Zen at the api_price shown, untested |
| 62 | anthropic | `claude-opus-5-5@cli` | cli:claude | vendor_cli_clean | 0 / 0 | 4 / 20 | no | yes (comparison-only, PI decision) | needs one plumbing call; subscription (route preference 1). Metered alternative: Zen at the api_price shown, untested |
| 63 | anthropic | `claude-sonnet-5-5@cli` | cli:claude | vendor_cli_clean | 0 / 0 | 2 / 10 | no |  | plumbing ok 2026-12-04; subscription (route preference 1). Metered alternative: Zen at the api_price shown, untested |
| 64 | anthropic | `claude-haiku-5-5@cli` | cli:claude | vendor_cli_clean | 0 / 0 | 0.1 / 0.5 | no |  | needs one plumbing call; subscription (route preference 1). Metered alternative: Zen at the api_price shown, untested |
| 65 | anthropic | `claude-fable-5-1@cli` | cli:claude | vendor_cli_clean | 0 / 0 | 10 / 50 | no |  | older; availability on the subscription unverified; subscription (route preference 1). Metered alternative: Zen at the api_price shown, untested |
| 66 | anthropic | `claude-opus-5@cli` | cli:claude | vendor_cli_clean | 0 / 0 | 5 / 25 | no |  | older; availability on the subscription unverified; subscription; price shown is the API list price for reference only |
| 67 | anthropic | `claude-sonnet-5@cli` | cli:claude | vendor_cli_clean | 0 / 0 | 2 / 10 | no |  | older; availability on the subscription unverified; subscription; price shown is the API list price for reference only |
| 68 | meta | `muse-wonder-1.0@cli` | cli:muse | vendor_cli_clean | 0 / 0 | 4 / 20 | yes | yes | needs one plumbing call; subscription (route preference 1). Metered alternative: Zen at the api_price shown, untested; contributor mode forced off; residual ~7k input tokens still to be explained |
| 69 | meta | `muse-wonder-full-1.0@cli` | cli:muse | vendor_cli_clean | 0 / 0 | n/a | yes |  | needs one plumbing call; subscription only (no API); contributor mode must stay off; contributor mode forced off; residual ~7k input tokens still to be explained |
| 70 | meta | `muse-ember-1.0@cli` | cli:muse | vendor_cli_clean | 0 / 0 | 0.1 / 0.5 | yes |  | needs one plumbing call; subscription (route preference 1). Metered alternative: Zen at the api_price shown, untested; contributor mode forced off; residual ~7k input tokens still to be explained |
| 71 | meta | `muse-spark-1.3@cli` | cli:muse | vendor_cli_clean | 0 / 0 | 1.25 / 4.25 | yes |  | plumbing ok for muse-spark-1.3 2026-12-04; residual context checked on muse-wonder-1.0 (fifth pass): Muse now runs with a fresh HOME, ~6.4k tokens of its own built-in context remain; subscription (route preference 1). Metered alternative: Zen at the api_price shown, untested; contributor mode forced off; residual ~7k input tokens still to be explained |
| 72 | meta | `muse-spark-1.2@cli` | cli:muse | vendor_cli_clean | 0 / 0 | 1.25 / 4.25 | yes |  | needs one plumbing call; subscription only (no API); contributor mode must stay off; contributor mode forced off; residual ~7k input tokens still to be explained |
| 73 | alibaba | `qwen3.8-flash-next@local` | router rpp/local-qwen3.8-flash-next | api | 0 / 0 | n/a | unknown |  | optional; self-hosted quantized copy; needs a study route; self-hosted vLLM; route must be made single-deployment without fallback |
| 74 | nvidia | `nemotron-3-super@local` | router rpp/local-nemotron-3-super | api | 0 / 0 | n/a | unknown |  | optional; self-hosted quantized copy; needs a study route; self-hosted vLLM; same |
| 75 | alibaba | `qwen3-32b@local` | router rpp/local-qwen3-32b | api | 0 / 0 | n/a | unknown |  | optional; self-hosted quantized copy; needs a study route; self-hosted Ollama, quantized |
| 76 | nvidia | `nemotron-3-nano-30b@local` | router rpp/local-nemotron-3-nano-30b | api | 0 / 0 | n/a | unknown |  | optional; self-hosted quantized copy; needs a study route; self-hosted Ollama, quantized |
