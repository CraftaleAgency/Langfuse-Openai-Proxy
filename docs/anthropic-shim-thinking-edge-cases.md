# Plan — Anthropic `/v1/messages` shim: robust thinking / token-budget handling

**Status:** handoff plan for an executor agent (backend / FastAPI). Not yet implemented.
**Owner of this doc:** drafted 2026-07-04 after live fire revealed the shim's thinking controls are insufficient.
**Scope:** make the Anthropic shim handle thinking + max_tokens across **all** physical models without the runaway / empty / incoherent failure modes — data-driven, not per-model `if/else` whack-a-mole.

---

## 1. Why this plan exists (the live failures)

Real Claude Code traffic through this proxy (`CBDZ3SKjDgRFPO-GAHTSL`, container `langfuse-openai-proxy` → Ollama `ollama:11434`) has hit every quadrant of the thinking problem:

| Model (tier) | `think` | Symptom observed live |
|---|---|---|
| gemma composer fable5 (old opus) | `false` | `<\|channel\|>` leak + confabulation (wrong task, fabricated todos). Fixed by `think=true`. |
| gemma composer / gemma4-coder | `true` | **12-minute runaway** generation on a trivial turn — fills the whole `max_tokens=32000` budget with reasoning. |
| coder14b / Qwen3 (opus) | `true` | same runaway class (10–12 min). Fixed ad-hoc by forcing `think=false` (commit `656b9e1`). |
| gemma4-coder (sonnet) | `true` (current live, `656b9e1`) | **runaway — currently broken.** P0 to fix. |
| any thinking model | small `max_tokens` | thinking eats the whole budget → **empty content** (`gemma-think-empty-response`). |
| any | long gen | **Cloudflare 524** (>120 s) on the cloud domain. |

Root cause: `think` is a single **global boolean** (`ANTHROPIC_SHIM_THINK`) and `max_tokens` is passed through unbounded (Claude Code sends 32000). There is **no per-model thinking level** and **no generation cap**. So we keep flip-flopping: `think=false` → gemma incoherent; `think=true` → every thinking model runs away.

> **P0 (do first):** the current live deploy (`656b9e1`) leaves `think` unset for gemma → `/v1` path → full-power thinking → sonnet runs away. Apply the interim fix in §6 before anything else.

---

## 2. Research findings (the levers, with sources)

These are the mechanisms the plan builds on. Verified against current docs (July 2026).

### Lever A — Ollama `think` accepts **levels**, not just bool
Ollama `/api/chat` `think` field accepts `true`/`false` **or** `low`/`medium`/`high`/`max` (GPT-OSS takes `low`/`medium`/`high`).
Source: <https://docs.ollama.com/capabilities/thinking>, <https://ollama.com/blog/thinking>.
→ We never need raw `think=true` (= effectively `max`). Use `think="low"` or `"medium"` to cap thinking depth natively. **This is the primary lever for the gemma runaway.**

### Lever B — `options.num_predict` caps **total** generation (thinking + answer)
Thinking tokens count against `num_predict`. A cap bounds the runaway regardless of model cooperation.
Sources: r/LocalLLaMA ("thinking tokens eat into your num_predict budget"), OpenClaw Ollama provider ("caps output at 512 tokens"), situagent ("cap thinking tokens at 25% of the generation limit").
→ Set `options.num_predict` per tier (e.g. opus 8192, sonnet 4096, haiku 2048) as a hard ceiling. **Caveat:** too-small num_predict + thinking on → empty content (Lever E).

### Lever C — Gemma 4 thinking is controlled by the `<|think|>` system-prompt token
Gemma 4 enables thinking by including `<|think|>` at the start of the system prompt; remove it to disable. Ollama does NOT expose `max_thinking_tokens` for gemma (open request: ollama/ollama#10925). Workaround: an explicit system-prompt instruction ("Keep reasoning under ~N words.") since gemma 4 honors it.
Sources: <https://ollama.com/library/gemma4:12b>, dev.to Gemma 4 `<|think|>` guide, r/LocalLLaMA ("Gemma 4 will happily reason for 10+ minutes if you prompt it to do so").
→ For gemma, combine `think="low"` (Lever A) with a system-prompt reasoning budget (Lever D).

### Lever D — System-prompt reasoning budget (model-agnostic soft cap)
Inject a short instruction limiting reasoning length. Cheap, works for any model, especially gemma (no native budget).
Source: dev.to ("add an explicit instruction in your system prompt: '<|think|> Keep your reasoning under 300 words.'").

### Lever E — Anthropic side: `thinking.budget_tokens`, adaptive thinking, Claude Code env
Claude Code can send `thinking: {type: "enabled", budget_tokens: N}` (and 4.6+ uses adaptive thinking + `effort`). Constraint: `budget_tokens < max_tokens`. Claude Code env: `CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING=1` + `MAX_THINKING_TOKENS=N`, and `CLAUDE_CODE_MAX_OUTPUT_TOKENS=N`.
Sources: platform.claude.com extended-thinking + adaptive-thinking + effort; code.claude.com model-config.
→ The proxy can **read** `thinking.budget_tokens` from the incoming Anthropic request and **translate** it into Ollama `think` level + `num_predict`, so Claude Code's own budget flows through end-to-end (best) — and/or we cap on the proxy side regardless (defense in depth).

### Lever F — llama.cpp `--reasoning-budget` / vLLM `thinking_budget` (hard cap)
A true reasoning-token cap exists at the engine layer: llama.cpp `--reasoning-budget` (+ `--reasoning-budget-message`), vLLM `chat_template_kwargs.thinking_budget`. Ollama doesn't expose it yet, but if we ever move gemma/qwen behind a raw llama.cpp server it's the cleanest hard cap.
Sources: ggml-org/llama.cpp#21445, Qwen3 thinking_budget docs, vLLM Seed-OSS recipe.

### Lever G — generation timeout (524 / runaway guard)
Ollama `/api/chat` has no mid-stream timeout. The proxy should enforce one: abort generations exceeding N seconds (e.g. 90 s, under the 120 s Cloudflare 524) so a runaway can't hang the client for 12 min.
→ Add a wall-clock guard in `_ollama_native_stream` (and the OpenAI-compat stream) that yields a length-finish + `[DONE]` if elapsed > threshold.

---

## 3. Proposed design — data-driven per-model thinking profile

Replace the global boolean + `if "gemma" in name` heuristic with a **per-physical-model profile** looked up from config. One rule, many rows.

### Profile schema (new `Settings.thinking_profiles`)
```jsonc
// env: ANTHROPIC_THINKING_PROFILES (JSON), keyed by physical-model glob
{
  "*gemma*":          { "think": "low",  "num_predict": 6144, "reasoning_words": 250 },
  "*composer*fable5*":{ "think": "low",  "num_predict": 6144, "reasoning_words": 250 },  // explicit
  "coder14b:latest":  { "think": false,  "num_predict": 8192 },  // Qwen3: no thinking, just answers
  "qwythos:9b":       { "think": false,  "num_predict": 4096 },
  "qwen-haiku:4b":    { "think": false,  "num_predict": 2048 },
  "*":                { "think": false,  "num_predict": 4096 }    // default: safe/concise
}
```
Fields:
- `think` — `false | "low" | "medium" | "high"` (Ollama level). **Never raw `true`.**
- `num_predict` — hard total-generation cap (Lever B).
- `reasoning_words` — optional soft system-prompt budget (Lever D), gemma especially.

### Resolution
`_resolve_thinking_profile(physical_model, settings) -> Profile` — glob match (reuse the model-map glob style), first match wins, else the `"*"` default.

### Where it plugs in
1. `anthropic_routes.py` (shim): after resolving `physical_model`, resolve the profile. Set `chat_request.extra_params["think"] = profile.think` (so `think` is ALWAYS set, never unset — removes the "unset → /v1 → full power" footgun). Apply `num_predict` into `extra_params["options"]`. Inject the reasoning-words instruction into the system message.
2. `services.py`: `_wants_ollama_native(extra_params)` already keys on `think` being present — keep it (any explicit `think`, even `"low"`, routes native, which honors levels). The native path already forwards `options` via `_build_ollama_native_body`.
3. Keep `ANTHROPIC_SHIM_THINK` as a **global kill-switch only** (`false` → force `think=false` everywhere, ignoring profiles). Day-to-day it stays `true` (profiles drive behavior).

### Claude Code `budget_tokens` passthrough (optional, higher fidelity)
If the incoming Anthropic request has `thinking.budget_tokens`, map it: `budget_tokens < 4096 → think="low"`, `< 12000 → "medium"`, else `"high"`, and set `num_predict = max(budget_tokens + answer_headroom, profile.num_predict)`. This makes Claude Code's reasoning-effort controls (ultrathink etc.) honored by the local model.

---

## 4. Edge-case matrix (what the agent must verify each profile against)

For every physical model in the lineup, the agent must confirm all of these hold:

| # | Scenario | Required behavior |
|---|---|---|
| E1 | Trivial prompt ("list 3 npm steps") | completes in < 30 s, no runaway |
| E2 | Tool-bearing single turn | correct `tool_use` with non-empty args (trace records it — af2f3b1) |
| E3 | Multi-turn (5+ msgs) | retains context (the agentic-v2 failure: "this conversation has no list") |
| E4 | `max_tokens=32000` from Claude Code | **bounded** by `num_predict`; never a 10-min generation |
| E5 | Small effective budget | non-empty content (thinking must not eat the entire `num_predict`) |
| E6 | Cloudflare path (cloud domain) | generation < 120 s (Lever G timeout) |
| E7 | Long ctx (≥ 32 k input) | no OOM (num_ctx set per `ollama-num-ctx-gotcha`) |
| E8 | Channel markers / scaffolding tags | still stripped (`proxy-strips-inline-thinking-tags`, ca43d25) |
| E9 | `think=false` models under tool load | reasoning still surfaced via `delta.reasoning` (`ollama-think-false-tools-reasoning`) |

---

## 5. Implementation steps

1. **Config** (`infrastructure/config.py`): add `thinking_profiles: dict` parsed from env `ANTHROPIC_THINKING_PROFILES` (JSON; default to the §3 table). Keep `anthropic_shim_think` as the kill-switch.
2. **Profile resolver** (`api/anthropic_routes.py`): `_resolve_thinking_profile(physical_model, settings)`. Replace `_wants_thinking` (the `"gemma" in name` heuristic) with profile lookup. Always set `think` explicitly.
3. **Apply in shim**: set `extra_params["think"]`, merge `options.num_predict`, prepend reasoning-words instruction to the system message (only if the request has a system message — else add one; preserve original).
4. **Native body builder** (`services.py` `_build_ollama_native_body`): confirm `options.num_predict` is forwarded into the Ollama `/api/chat` `options` (it should be already; verify).
5. **Generation timeout guard** (Lever G): in both stream paths, track `start_time`; if elapsed > `MAX_GENERATION_SECONDS` (default 90), stop iterating upstream, emit a `finish_reason="length"` chunk, `[DONE]`, and log a warning. Make it configurable.
6. **`MAX_TOKENS_FLOOR` interaction**: the shim passes `apply_max_tokens_floor=False`; ensure `num_predict` (output cap) is independent of the input-side floor and is always applied.
7. **Defaults shipped**: set the live env `ANTHROPIC_SHIM_THINK=true` + `ANTHROPIC_THINKING_PROFILES` to the §3 table via Dokploy `compose-saveEnvironment` (pull current env via `docker exec printenv` — the compose-one API truncates the secret, see `composer-think-false-was-coherence-killer`).
8. **Deploy** via manual `compose-deploy` (auto-deploy unreliable — `dokploy-autodeploy-not-firing`).

---

## 6. P0 interim fix (apply before the full plan, unblocks sonnet now)

Until the profile table lands, stop the live sonnet runaway with a minimal change:
- Set the gemma profile by hand: in the shim, for `*gemma*` physical models set `think = "low"` (not unset/true) and `options.num_predict = 6144`.
- One-line env alternative if you want to avoid a code deploy: there's no env for levels yet, so do the code change above (it's ~5 lines) and deploy.

This immediately caps gemma thinking (Lever A + B) so sonnet stops hanging for 12 min, while the full profile-table work proceeds.

---

## 7. Tests

- **Unit:** `_resolve_thinking_profile` glob matching (gemma glob, exact, default fallback, kill-switch override).
- **Unit:** `_apply` logic — `think` always set; `num_predict` merged; reasoning-words injected once, original system content preserved.
- **Integration (extend `tests/test_native_stream_trace_aclose.py`):** feed a fake stream that would run 32 k tokens; assert `num_predict` cap truncated it; assert the timeout guard emits `finish_reason=length`.
- **Integration:** incoming `thinking.budget_tokens` → mapped `think` level + `num_predict` (if passthrough implemented).
- Live probes for each model × E1–E9 (§4), recording into Langfuse; assert `output` non-empty, `usage.output_tokens ≤ num_predict`, latency < thresholds.

---

## 8. Verification (live)

```bash
# Per model, fire a trivial + a tool turn through the shim, then read Langfuse:
docker exec langfuse-clickhouse clickhouse-client -q "
  SELECT toString(start_time) t,
         round(dateDiff('ms',start_time,end_time)/1000.0,1) lat_s,
         provided_usage_details['output'] out_tok,
         substr(replaceRegexpAll(ifNull(toString(output),''),'[\r\n\t]+',' '),1,80) out
  FROM default.observations
  WHERE provided_model_name LIKE '%<model>%' AND type='GENERATION'
  ORDER BY start_time DESC LIMIT 5 FORMAT Vertical"
```
Pass criteria: every tier has `lat_s < 90`, `out_tok ≤ num_predict`, `out` non-empty for tool turns (contains `[tool_call:`).

---

## 9. Out of scope / explicitly deferred
- Moving to llama.cpp `--reasoning-budget` (Lever F) — only if Ollama's soft caps prove insufficient.
- vLLM migration for MoE offload (qwen3-coder:30b) — separate hardware decision (see `crafthost-llm-stack`).
- Changing the tier→model lineup (currently opus=coder14b, sonnet=gemma4-coder, haiku=qwythos). This plan makes whichever models are mapped behave; it does not pick models.

## 10. Related memories (read before starting)
`composer-think-false-was-coherence-killer`, `gemma-think-empty-response`, `ollama-think-false-tools-reasoning`, `cloudflare-524-prompt-eval-ceiling`, `ollama-num-ctx-gotcha`, `proxy-strips-inline-thinking-tags`, `crafthost-llm-stack`, `dokploy-autodeploy-not-firing`, `stream-trace-output-aclose`.
