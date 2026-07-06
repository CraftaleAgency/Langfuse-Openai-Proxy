# Crafthost — Available Models

Inventory of every AI model on the Crafthost local AI server (RTX 3060 12 GB), organized by
**use case** and **star-ranked** for the live stack: **Claude Code → Langfuse-OpenAI-Proxy → Ollama**.
Last updated: **2026-07-06**. **28 entries / 27 distinct models** (`qwythos:9b` is the same blob as the
`hf.co/empero-ai/Qwythos-9B-Claude-Mythos-5-1M` GGUF under a short alias), all served via **Ollama** (`:11434`).

> **Two star systems (don't confuse them):**
> - **Category stars** (in the per-category tables) = rating *within that category*. ★★★★★ = best in class.
> - **Global stars** (in the Global Leaderboard) = rating *across all 27*. ★★★★★ = top of the whole stack.
> - **Global #** column = where each model ranks overall (1 = best). Holistic pass: capability, VRAM fit,
>   latency, tool support, and whether the model fills an irreplaceable role.

---

## 🔌 Claude Code → proxy → Ollama mapping (LIVE)

This is the routing the proxy actually enforces today (verified via
`docker exec langfuse-openai-proxy printenv ANTHROPIC_MODEL_MAP`). Claude Code requests an Anthropic
model name; the proxy's Anthropic shim maps it (first-glob-wins) to a physical Ollama model.

| Claude Code tier | Anthropic model glob(s) | → Routes to | Thinking profile | Why this model |
|---|---|---|---|---|
| **Opus** (heavy coding) | `claude-opus-*`, `claude-3-opus-*` | **`qwen3coder30b:latest`** | `think=false`, `num_predict=4608` | Qwen3-Coder-30B-A3B flagship coder, MoE (3B active) → fast, fits 12 GB |
| **Sonnet** (daily driver) | `claude-sonnet-*`, `claude-3-sonnet-*`, `claude-3-5-sonnet-*`, `claude-3-7-sonnet-*` | **`gemma4-coder:latest`** | `think=low`, `num_predict=6144` (via `*gemma*`) | Gemma-4 11.9B Q4_K_M — fast, coherent, the workhorse tier |
| **Haiku** (fast/cheap) | `claude-haiku-*`, `claude-3-haiku-*`, `claude-3-5-haiku-*` | **`qwythos:9b`** | `think=false`, `num_predict=4096` | Qwen3.5-9B-Claude-Mythos Q5_K_M — Claude-tuned, cheap |
| **Default fallback** | (any unmapped glob) | **`qwythos:9b`** | `think=false`, `num_predict=4096` | `ANTHROPIC_DEFAULT_MODEL=qwythos:9b` catches everything else |

**Other live shim settings:** `ANTHROPIC_SHIM_THINK=true`, `MAX_GENERATION_SECONDS=90` (hard generation
guard), `STRIP_THINKING_TAGS=true`, `REASONING_AS_CONTENT=true`.

### What to use for Opus mode

**`qwen3coder30b:latest`** — already wired and verified end-to-end (`claude-opus-*` → 1.4 s warm turn,
correct Python + clean `get_weather` tool call). This is Qwen's flagship agentic coder
(Qwen3-Coder-30B-A3B-Instruct @ unsloth UD-Q2_K_XL, ~11 GB), the only model on the host that is
simultaneously **code-specialist + tool-supporting + MoE-fast + 12 GB-fitting**.

**Verified metrics (2026-07-06):**

| Metric | Value | Notes |
|---|---|---|
| Tool support | ✅ clean `tool_calls`, object args | proper Qwen3 tool template (unlike REAP distills) |
| Prompt-eval | **1309 tok/s** | 4517-tok prompt in 3.5 s — MoE-A3B only loads 3B/layer |
| Generation | **58 tok/s** | num_predict=4608 ≈ 79 s → clean stop before 90 s guard |
| VRAM | **10.86 / 12.3 GB** | 1.4 GB headroom, no CPU spill |
| End-to-end | **1.4 s** warm | through `/v1/messages` shim, code+tool turn |

**⚠️ `think=false` is mandatory** — the Q2 unsloth build has no think-template; any `think≠false` gets
`HTTP 400 "qwen3coder30b:latest does not support thinking"`. Qwen3-Coder emits code directly (no
`<think>` phase), which is the desired behavior for a coder anyway.

**Opus fallback chain** (one-line revert each — change `ANTHROPIC_MODEL_MAP` opus glob + redeploy):

1. **`qwen3coder30b:latest`** ← current. Code + fast.
2. `fablevibes:latest` — *speed* fallback (MoE-A3B, 86 tok/s gen, tools OK) if 30B OOMs. Not code-tuned.
3. `nouscoder:latest` — *quality* fallback (LiveCodeBench 67.87%) if you tolerate 2.5× slowness (dense 14B, 34 tok/s).
4. `gemma4-fast:latest` — deep fallback (fast, tools OK, not a code specialist).

### ❌ Disqualified for any Claude Code tier (do NOT route)

| Model | Reason |
|---|---|
| `deepseek-coder-v2:16b-lite-instruct-q4_K_M` | **No tool template** — `POST /api/chat` → `400 does not support tools`. Highest HumanEval (81) on host but unusable in the agent loop. Verified broken 2026-07-05. |
| `brunopio:latest` | **No tool template** — REAP-prune stripped it (GitHub #15857) despite a chat template being present. |
| `hf.co/yuxinlu1/gemma-4-12B-agentic-…-v2-3.5x-tau2-GGUF` | **Forgets multi-turn context** mid-conversation ("this conversation has no list…"). Fatal for Claude Code. Verified 2026-07-04. |
| `hf.co/Jackrong/Qwopus3.6-27B-…-GGUF:Q3_K_M` | **OOM-kills the box** — at 11.3 GB VRAM + spill it left <100 MiB headroom and crashed the Ollama runner (and any co-resident tier) mid-generation. Dropped 2026-07-04. |
| `coder14b:latest` (as opus) | Retired from opus 2026-07-04 — dense 14B, 71 % of turns hit the 90 s guard (`out_tok=0`), TaskCreate-spammed under 49-tool load. Fine for non-agentic use; too slow for Claude Code. |

> **Lesson reinforced across 3 failures:** always probe a model with a live `POST /api/chat` (with tools)
> **before** assigning it to a Claude Code tier. MODELS.md ranks coding ability and tool-template
> support separately — a model can be a top coder (deepseek-coder-v2, brunopio) and still be unusable
> in the agent loop.

---

## 🏆 Top picks for the live stack

| Role | Model | Why |
|---|---|---|
| **Opus / heavy coding** | `qwen3coder30b:latest` ⭐ | Code-specialist + tool-calling + MoE-fast + fits 12 GB — the unique all-four model |
| **Sonnet / daily driver** | `gemma4-coder:latest` | Fast, coherent, multimodal-capable family; proven under tool load |
| **Haiku / fast + cheap** | `qwythos:9b` ⭐ | Claude-tuned, strong tool defaults, usually loaded |
| **Embeddings / RAG** | `nomic-embed-text:latest` | Only viable embedder; foundational for retrieval |
| **Deep reasoning (offline)** | `thinker14b:latest` | Best 14B-class reasoning (Qwen3-14B) |
| **Vision** | `gemma4-vision:latest` | Only image-capable model (screenshots/OCR/UI) |

---

## 🌐 Global Leaderboard (all 27, regardless of category)

| # | Stars | Model | Category | Size | Why |
|---|---|---|---|---|---|
| 1 | ★★★★★ | `qwen3coder30b:latest` | Coding | 11 GB | Opus-tier crown jewel: code-specialist + tools + MoE-fast (1309/58 tok/s) + fits |
| 2 | ★★★★★ | `nomic-embed-text:latest` | Embeddings | 274 MB | Irreplaceable — only viable embedder, ~0 VRAM, unlocks RAG |
| 3 | ★★★★★ | `gemma4-coder:latest` | Coding | 7.6 GB | Sonnet daily driver — fast, coherent, proven under tool load |
| 4 | ★★★★½ | `qwythos:9b` | Chat | 7.6 GB | Haiku tier — Claude-tuned + strong tool defaults, plays nicest with Claude Code prompts |
| 5 | ★★★★½ | `gemma4-fast:latest` | Fast | 7.6 GB | MTP drafters, agentic-tuned, LiveCodeBench 80%; deep opus fallback |
| 6 | ★★★★½ | `gemma4-vision:latest` | Vision | 7.6 GB | Essential-unique: only image-capable model |
| 7 | ★★★★ | `fablevibes:latest` | Coding | 8.5 GB | MoE-A3B speed-king (86 tok/s gen, tools OK); opus speed fallback. Not code-tuned. |
| 8 | ★★★★ | `thinker14b:latest` | Reasoning | 9.3 GB | Genuine multi-step planning depth the fast models lack |
| 9 | ★★★★ | `qwen3:14b` | Base | 9.3 GB | Most balanced 14B generalist; reliable default |
| 10 | ★★★★ | `qwen-haiku:4b` | Fast | 3.4 GB | Tiny + fast enough to co-reside; instant routing/sub-agent role |
| 11 | ★★★½ | `nouscoder:latest` | Coding | 9.0 GB | RL-tuned Qwen3-14B dense, LiveCodeBench 67.87%; opus quality fallback (slow: 34 tok/s) |
| 12 | ★★★½ | `fast-nt:latest` | Fast | 9.3 GB | 14B quality at no-think speed; good middle gear |
| 13 | ★★★ | `coder14b:latest` | Coding | 9.3 GB | Strong coder, but dense-14B slow + guard hits → retired from opus; non-agentic only |
| 14 | ★★★ | `gemma4:12b` | Base | 7.6 GB | Solid 12B generalist at efficient footprint |
| 15 | ★★★ | `fast14b:latest` | Fast | 9.3 GB | Outpaced by `fast-nt` / `gemma4-fast` |
| 16 | ★★★ | `coder-nt:latest` | Coding | 9.3 GB | No-think cuts latency; `fast-nt` is the better no-think choice |
| 17 | ★★★ | `hf.co/empero-ai/Qwythos-9B-Claude-Mythos-5-1M-GGUF:Q5_K_M` | Chat | 7.6 GB | 1M-ctx Claude-tuned; long-context choice (= `qwythos:9b` blob under hf.co path) |
| 18 | ★★½ | `hf.co/yuxinlu1/gemma-4-12B-coder-fable5-composer2.5-v1-GGUF:Q4_K_M` | Coding | 7.4 GB | Competent composer FT; currently inert/unrouted |
| 19 | ★★½ | `ravenx:12b` | Coding | 7.4 GB | Coder-agent framing; specialists above cover this |
| 20 | ★★½ | `hf.co/empero-ai/Qwable-9B-Claude-Fable-5-GGUF:Q5_K_M` | Chat | 7.4 GB | Useful Claude-tuned 9B but redundant beside `qwythos:9b` |
| 21 | ★★½ | `gemma4-thinker:latest` | Reasoning | 7.6 GB | Reasonable 12B reasoner, outclassed by `thinker14b` |
| 22 | ★★½ | `coder14b:8k` | Coding | 9.3 GB | VRAM-safe shrunken ctx; niche — default to full-ctx build |
| 23 | ★★ | `hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M` | Fast | 3.4 GB | Same weights as `qwen-haiku:4b`; GGUF integration lags the Ollama build |
| 24 | ★½ | `hf.co/mradermacher/Huihui-…-abliterated-GGUF:Q4_K_M` | Coding | 7.5 GB | Abliteration degrades tool-calling — risky; inert |
| 25 | ★½ | `sentence-transformers/all-MiniLM-L6-v2` | Embeddings | 88 MB | 384-dim, 256-tok cap — strictly dominated by nomic |
| 26 | ★ | `deepseek-coder-v2:16b-lite-instruct-q4_K_M` | Coding | 10 GB | ❌ **No tools** — best raw HumanEval (81) but unusable in agent loop |
| 27 | ★ | `hf.co/Jackrong/Qwopus3.6-27B-…-GGUF:Q3_K_M` | Coding | 14 GB | ❌ **OOM-kills the box** — doesn't fit the card |

**Tiers:** **S** = #1–6 (irreplaceable / best-in-role / live tier) · **A** = #7–12 (strong, fit cleanly, active fallbacks) · **B** = #13–22 (good but redundant/niche/retired-from-opus) · **C** = #23–27 (dominated/risky/too-big/disqualified).

---

## How to call them

```bash
ollama list
ollama run qwen3coder30b:latest
curl http://localhost:11434/api/generate -d '{"model":"qwen3coder30b:latest","prompt":"Hello","stream":false}'
```
OpenAI-compatible endpoint: `http://localhost:11434/v1` (model name = the tag above).
Through the proxy (Claude Code / Anthropic SDK): `https://openai.craftshost.com` — use Anthropic model
names (`claude-opus-4-5`, `claude-sonnet-4-5`, `claude-haiku-4-5`); the shim maps them per the table above.

---

## 💻 Coding

| # | Global # | Stars | Model | Size | Why |
|---|---|---|---|---|---|
| 1 | 1 | ★★★★★ | `qwen3coder30b:latest` ⭐ | 11 GB | Qwen3-Coder-30B-A3B flagship coder, MoE-fast, tools verified, fits 12 GB |
| 2 | 3 | ★★★★★ | `gemma4-coder:latest` | 7.6 GB | Sonnet daily driver — fast, coherent, decent function calling |
| 3 | 7 | ★★★★ | `fablevibes:latest` | 8.5 GB | MoE-A3B (14B/3B active), 86 tok/s, tools OK — opus speed fallback |
| 4 | 11 | ★★★½ | `nouscoder:latest` | 9.0 GB | RL-tuned Qwen3-14B **dense**, LiveCodeBench 67.87% — quality fallback (34 tok/s) |
| 5 | 12 | ★★★½ | `fast-nt:latest` | 9.3 GB | 14B quality at no-think speed |
| 6 | 13 | ★★★ | `coder14b:latest` | 9.3 GB | Strong dense coder; retired from opus (slow/guard hits), non-agentic only |
| 7 | 16 | ★★★ | `coder-nt:latest` | 9.3 GB | No-think cuts latency; loses depth |
| 8 | 18 | ★★½ | `hf.co/yuxinlu1/gemma-4-12B-coder-fable5-composer2.5-v1-GGUF:Q4_K_M` | 7.4 GB | Composer FT; competent but inert/unrouted |
| 9 | 19 | ★★½ | `ravenx:12b` | 7.4 GB | Gemma-4-12B coder-agent, roomy fit |
| 10 | 22 | ★★½ | `coder14b:8k` | 9.3 GB | Shrunk ctx → safest way to run the dense base |
| 11 | 24 | ★½ | `hf.co/mradermacher/Huihui-…-abliterated-GGUF:Q4_K_M` | 7.5 GB | Abliteration degrades tool-calling — risky |
| 12 | 26 | ★ | `deepseek-coder-v2:16b-lite-instruct-q4_K_M` | 10 GB | ❌ **No tools** — 81 HumanEval but can't serve a tier |
| 13 | 27 | ★ | `hf.co/Jackrong/Qwopus3.6-27B-…-GGUF:Q3_K_M` | 14 GB | ❌ **OOM-kills the box** — doesn't fit |

**Top pick:** `qwen3coder30b:latest` (opus). **Daily driver:** `gemma4-coder:latest` (sonnet).
**Speed fallback:** `fablevibes:latest`. **Quality fallback (slow):** `nouscoder:latest`.

## 💬 Chat & Assistant (Claude-tuned)

| # | Global # | Stars | Model | Size | Why |
|---|---|---|---|---|---|
| 1 | 4 | ★★★★½ | `qwythos:9b` ⭐ | 7.6 GB | Haiku tier — Claude-tuned, strong tool defaults, usually loaded |
| 2 | 17 | ★★★ | `hf.co/empero-ai/Qwythos-9B-Claude-Mythos-5-1M-GGUF:Q5_K_M` | 7.6 GB | 1M context — long agent traces (= `qwythos:9b` blob) |
| 3 | 20 | ★★½ | `hf.co/empero-ai/Qwable-9B-Claude-Fable-5-GGUF:Q5_K_M` | 7.4 GB | Useful Claude-tuned 9B but redundant beside `qwythos:9b` |

**Top pick:** `qwythos:9b`.

## 🧠 Reasoning / Thinker

| # | Global # | Stars | Model | Size | Why |
|---|---|---|---|---|---|
| 1 | 8 | ★★★★ | `thinker14b:latest` | 9.3 GB | Qwen3-14B beats Gemma-3-12B on all 15 benchmarks |
| 2 | 21 | ★★½ | `gemma4-thinker:latest` | 7.6 GB | Weaker base reasoning; 1.7 GB saving = more context |

**Top pick:** `thinker14b`. *(None of these are routed to a Claude Code tier — they lack the tool-template
reliability the agent loop needs. Use directly via `ollama run` for offline reasoning.)*

## ⚡ Fast / Lightweight

| # | Global # | Stars | Model | Size | Why |
|---|---|---|---|---|---|
| 1 | 5 | ★★★★½ | `gemma4-fast:latest` | 7.6 GB | MTP drafters, agentic-tuned, LiveCodeBench 80%; deep opus fallback |
| 2 | 10 | ★★★★ | `qwen-haiku:4b` | 3.4 GB | Punches above weight, ~2× tok/s of 14B |
| 3 | 12 | ★★★½ | `fast-nt:latest` | 9.3 GB | Lowest output latency of 14B class (no-think) |
| 4 | 15 | ★★★ | `fast14b:latest` | 9.3 GB | Same capability but emits CoT → more wall-time |
| 5 | 23 | ★★ | `hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M` | 3.4 GB | Same weights as `qwen-haiku:4b`; raw GGUF, less tuned |

**Balanced:** `gemma4-fast`. **Pure speed:** `qwen-haiku:4b`.

## 📚 General-purpose Base

| # | Global # | Stars | Model | Size | Why |
|---|---|---|---|---|---|
| 1 | 9 | ★★★★ | `qwen3:14b` | 9.3 GB | Stronger coding/reasoning + tool-calling training |
| 2 | 14 | ★★★ | `gemma4:12b` | 7.6 GB | Leaves real context headroom; trails Qwen3 on coding |

**Top pick:** `qwen3:14b`.

## 👁️ Multimodal / Vision

| # | Global # | Stars | Model | Size | Why |
|---|---|---|---|---|---|
| 1 | 6 | ★★★★½ | `gemma4-vision:latest` | 7.6 GB | Only image-capable model on the host |

## 🔎 Embeddings

| # | Global # | Stars | Model | Size | Why |
|---|---|---|---|---|---|
| 1 | 2 | ★★★★★ | `nomic-embed-text:latest` | 274 MB | 768-dim, 8K ctx, ~62 MTEB, native Ollama `/v1/embeddings` |
| 2 | 25 | ★½ | `sentence-transformers/all-MiniLM-L6-v2` | 88 MB | 384-dim, 256-tok cap; strictly dominated by nomic |

**Top pick:** `nomic-embed-text`.

---

## 🧮 Currently loaded in VRAM

- **`qwen3coder30b:latest`** — 10.86 GB VRAM (Q2_K_XL weights + 16K KV cache), ctx 16384
- VRAM: **10859 / 12288 MiB used** (~1.4 GB headroom) — no room for a second 7B+ model alongside
- `OLLAMA_KEEP_ALIVE=24h` — model stays warm across turns
- Snapshot: 2026-07-06

**⚠️ Opus/sonnet coexistence caveat:** `qwen3coder30b` (10.86 GB) + `gemma4-coder` sonnet (7.6 GB) =
18.5 GB > 12 GB. They **cannot** both stay warm. A sharp opus↔sonnet switch *may* OOM-kill the runner
(the 27B incident pattern) instead of evicting gracefully. Watch for "opus stopped" / "sonnet stopped"
mid-turn on mixed-tier sessions. Mitigation if it occurs: lower `OLLAMA_KEEP_ALIVE` on the ollama
compose so tiers unload between turns (trades ~10–15 s cold-load for stability).

---

## Storage & capacity notes

- Ollama blobs: `/usr/share/ollama/.ollama/models/` (~84 GB, deduplicated — 14B variants share one base blob).
- HF cache: `~/.cache/huggingface/hub/` — `ravenx:12b` source GGUF (6.9 GB, same weights as the Ollama build) + MiniLM.
- Native `ollama.service` **intentionally disabled** — inference runs only in the Dokploy `ollama` container (VRAM ceiling rule).
- **No other runtimes:** no LM Studio, vLLM, TGI, llama.cpp, sglang, xinference, or localai.
- `langfuse-openai-proxy` (port 8000, domain `openai.craftshost.com`) is the Anthropic-shim adapter in
  front of Ollama — not a model server. Env lives in
  `/etc/dokploy/compose/langfuse-openai-proxy-8redcj/code/.env`; edit via Dokploy
  `compose-saveEnvironment` + `compose-deploy` (compose id `CBDZ3SKjDgRFPO-GAHTSL`), never direct file edit.

### Hardware ceiling

64–96K context is realistic at ≥8 tok/s on this box. The MoE-A3B models (`qwen3coder30b`, `fablevibes`,
`brunopio`) are the structural speed fix: only 3B params active per token → ~1300 tok/s prompt-eval and
~58–86 tok/s gen despite 14–30B total weights, where a dense 14B manages ~349 / ~34. The cost is VRAM
for the full expert set, so 30B needs Q2_K_XL to fit and can't co-reside with another tier.
