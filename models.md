# Model Fleet — crafthost Ollama (served via this proxy)

**Updated**: 2026-08-22 · Source of truth: `docker exec ollama ollama list` (regenerate after any pull/rm)
**Endpoint**: `https://openai.craftshost.com/v1` (this proxy) → host Ollama (RTX 3060, `OLLAMA_CONCURRENCY=1`)

## Hardware law (why this list is what it is)

RTX 3060 **12 GB VRAM** + host with **15 GB total RAM (~3 GB free)**.
A model is usable only if it fits **GPU-resident**: weights ≲9.5 GB (Q4-class) plus KV/compute headroom.
Anything larger spills to CPU/RAM and crawls at unusable prompt-eval speed — bench-verified twice
(30B-A3B @ Q2: 0.75 tok/s prompt eval; 16B-lite dense: >100 s to first token → Cloudflare 524).

**One model resident at a time.** Switching families costs a 10–30 s unload/load.

## 🟢 Agent-ready (Odysseus tool-calling + thinking suppression work correctly)

| Model | Size | Arch / params | Context | Lane |
|---|---|---|---|---|
| `qwen3-fast14b:latest` | 9.3 GB | qwen3 14.8B Q4_K_M | 40k | Daily workhorse (proven) |
| `qwen3-fast-nt:latest` | 9.3 GB | qwen3 14.8B Q4_K_M | 40k | Fastest replies (non-thinking) |
| `qwen3:14b` | 9.3 GB | qwen3 14.8B Q4_K_M | 40k | All-rounder (reasons when needed) |
| `thinker14b:latest` | 9.3 GB | qwen3 14.8B Q4_K_M | 40k | Deep reasoning (slowest, strongest) |
| `qwen3-coder14b:latest` | 9.3 GB | qwen3 14.8B Q4_K_M | 40k | Code sessions |
| `qwen3-coder-nt:latest` | 9.3 GB | qwen3 14.8B Q4_K_M | 40k | Code, fast lane |
| `gemma4:12b` | 7.6 GB | gemma4 11.9B Q4 | 262k | Documents, best Italian prose |
| `gemma4-fast:latest` | 7.6 GB | gemma4 11.9B Q4 | 262k | Quicker gemma lane |
| `gemma4-thinker:latest` | 7.6 GB | gemma4 11.9B Q4 | 262k | Reasoning, gemma family |
| `gemma4-coder:latest` | 7.6 GB | gemma4 11.9B Q4 | 262k | Code, gemma family |
| `gemma4-vision:latest` | 7.6 GB | gemma4 11.9B Q4 | 262k | Image chats |
| `mistral-nemo:12b` | 7.1 GB | nemo 12B Q4 | 128k | Different family, tool pedigree (added 2026-08-22) |
| `qwen3.5:9b` | 6.6 GB | qwen35 9B | 128k | Newest gen: tools + thinking + vision (added 2026-08-22). Full-ctx loads take ~8.4 GB VRAM — see the context note below |

## 🟡 Light lane (fine for simple chat; `qwen2.5:7b` also handles tools acceptably)

| Model | Size | Notes |
|---|---|---|
| `qwen2.5:7b-instruct` | 4.7 GB | Tools work, decent general use |
| `qwen-haiku:4b` | 3.4 GB | Drafts / toys |
| `hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M` | 3.4 GB | Drafts / toys |
| `qwen-json:latest` | 4.7 GB | JSON-tuned output |

## 🔴 Chat-only (tools unreliable — do not use for Odysseus agent work)

`brunopio:latest` (qwen35moe 13.8B, 8.7 GB) · `fablevibes:latest` (qwen35moe 13.8B, 8.5 GB —
emits its training sentinel `[[WAIT_FOR_NEXT_SYSTEM_MESSAGE]]` after tool calls) ·
`qwythos:9b` (qwen35 9B Q5, 7.6 GB) · `nouscoder:latest` (qwen3 14.8B brain but **tag lacks the
family name** — same failure class as the deprecated aliases below) · `ravenx:12b` (7.4 GB) ·
`hf.co/empero-ai/Qwable-9B-*` and `Qwythos-9B-*` (Q5, 7.4–7.6 GB) · the three
`hf.co/*gemma-4-12B-*` finetunes (7.4–7.5 GB).

## ⚠️ Deprecated aliases (superseded 2026-08-22)

`fast14b:latest`, `fast-nt:latest`, `coder14b:latest`, `coder-nt:latest` — identical blobs to the
`qwen3-*` tags, kept only so old sessions resolve. **Use the `qwen3-*` names** — see the rule
below. `coder14b:8k` is a leftover duplicate tag of the same base (8k-ctx Modelfile) — safe to
delete on the next cleanup.

## Context windows on 12 GB (2026-08-23 policy)

User decision: FULL model contexts (up to 128k) are wanted — no derived -32k tags (all deleted).
Base tags load their Modelfile default (e.g. qwen3.5:9b = 131072 → ~8.4 GB VRAM incl. KV).
That fits the 3060 alone, but two rules keep it healthy:
1. ONE model resident at a time (concurrent big-model requests can exceed VRAM; OLLAMA_MAX_LOADED_MODELS=2 exists for gemma4+nomic-embed pairs only — don't request two 8 GB+ models together).
2. OLLAMA_KEEP_ALIVE=10m (set 2026-08-23) releases VRAM + mmap'd RAM quickly after idle.
Residual: a 128k load + host RAM exhaustion is what wedged the queue on 2026-08-22 (0.5 tok/s class) — if that smell returns, restart ollama and check free -h. Real fix = 32 GB RAM.
Note: Ollama /v1 ignores options.num_ctx (Modelfile wins); the native /api/chat path honors it. OLLAMA_CONTEXT_LENGTH=16384 (set 2026-08-22) is only a floor for requests that carry no num_ctx AND models whose Modelfile doesn't pin one.

## The family-name rule (important)

Odysseus gates **tool support** and **thinking suppression** (`think:false` on tool rounds) on
substring matching of the model *tag* against family names (`qwen3`, `qwen2.5`, `gemma`,
`mistral`, `thinker`, …). Custom tags without a family substring get demoted to Chat mode and/or
leak reasoning-only responses ("no substantive output" → 502). Always name local models
`<family>-<custom>` (e.g. `qwen3-fast14b`). `ollama cp <old> <family-new>` re-tags without a
re-download.

## Removed (2026-08-22 cleanup — cannot run on this GPU, 34 GB freed)

- `qwen3coder30b:latest` (11 GB) — bench: 0.75 tok/s prompt eval
- `deepseek-coder-v2:16b-lite-instruct-q4_K_M` (10 GB) — >100 s to first token, HTTP 524s
- `hf.co/Jackrong/Qwopus3.6-27B-Coder-Compat-MTP-GGUF:Q3_K_M` (14 GB) — 27B, cannot fit

## Not a chat model

`nomic-embed-text:latest` (274 MB) — embeddings; keep.

## Registry notes (verified 2026-08-22)

Nothing that fits 12 GB currently beats `qwen3:14b` for agent work. Verified non-existent as 14B:
qwen3.5:14b, Hermes-14B, yi-14B, glm-4-14B, command-r-14B. `phi4:14b` fits (9.1 GB) but ships no
tools template — chat/reasoning only. `hermes3:8b` (4.7 GB, tools-capable) is the candidate if a
light tool lane is ever wanted.
