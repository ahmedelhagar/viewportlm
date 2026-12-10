# ViewPort-LM v2.0 — Quickstart & Usage Guide (Plug, Choose & Play)

No flag soup. No Python environment. No PyTorch. One native binary on **Windows (NVIDIA CUDA)**, **macOS (Apple Silicon M1–M5 Metal 4)**, and **Linux (NVIDIA CUDA)**.

---

## 1. Weight Folder Setup (Zero Config!)

Download pre-packed weights from [huggingface.co/ahmedelhaggar/viewportlm](https://huggingface.co/ahmedelhaggar/viewportlm) (`base/` + `z3-16gb/` and/or `h6-awq/`) and place them in **any** of these automatic locations:

```text
./models/viewportlm/base/
./models/viewportlm/z3-16gb/
./models/viewportlm/h6-awq/
```
Or point to any custom folder once with `VIEWPORT_MODELS_DIR=/path/to/viewportlm` (or pass `--base-dir` / `--weight-dir`).

---

## 2. Plug, Choose & Play (Zero Flags!)

Run with **no arguments at all**:

```bash
# macOS (Apple Silicon M1–M5 — Metal 4 standalone binary)
./bin/viewport-lm-macos-arm64

# Windows (NVIDIA CUDA)
.\bin\viewport-lm.exe

# Linux (after `cargo build --release`)
./target/release/viewport-lm
```

ViewPort-LM automatically:
1. Detects every **Apple Silicon GPU** (unified memory) or **NVIDIA GPU** (exact total/free VRAM).
2. Inspects which weight packs are downloaded and recommends the fastest fitting profile (e.g. `qwen4-35b-a3b-viewport-16gb-turbo` on 16 GB+ GPUs & 24 GB+ Macs, or `2gb`–`12gb` on smaller GPUs).
3. Enables **Lossless `RENDER-SPEC` (`Suffix-128 + B=128` Graph Verify, `0.000%` loss)** automatically (and `HYBRID-AUTO` if an optional packed `Qwen3.5` drafter is placed in `models/`).
4. Lets you pick:
   - **`[1]` Interactive Chat**
   - **`[2]` OpenAI-Compatible API Server** (`http://127.0.0.1:8080/v1`)
   - **`[3]` Quick Speed Benchmark**
   - **`[4]` SpeedLab Lossless BIT-EXACT Audit**
   - **`[5]` 1M Context Multi-Needle Stress Test**

---

## 3. Fast One-Line Terminal Commands (Windows / macOS / Linux)

Use short profile aliases (`2gb`, `2gb-z3`, `3gb`, `4gb`, `5gb`, `6gb`, `8gb`, `10gb`, `12gb`, `16gb`, `16gb-turbo`, `32gb`) or omit `--profile` to use the auto-recommended profile:

```bash
# List detected GPUs & all profiles (marks [RECOMMENDED])
viewport-lm list

# Interactive Chat (auto-picks best profile + built-in lossless RENDER-SPEC!)
viewport-lm chat
viewport-lm chat --profile 16gb-turbo --reasoning none
viewport-lm chat --profile 6gb        --reasoning medium

# Start OpenAI-Compatible API Server (for Cursor / Open WebUI / SDKs)
viewport-lm serve --profile 16gb-turbo --port 8080 --reasoning medium

# Lossless SpeedLab Audit (B=1 vs RENDER-SPEC vs HYBRID-AUTO)
viewport-lm speedlab --profile 16gb-turbo --max-tokens 128

# Strict Zero-OS-Cache Hardware Proof (Win32 FILE_FLAG_NO_BUFFERING / macOS F_NOCACHE / Linux O_DIRECT)
viewport-lm bench --profile 2gb --no-os-cache

# 1M-Token Out-of-Core KV Storage & Multi-Needle Retrieval Stress Test
viewport-lm stress-1m --profile 16gb-turbo --contexts 4096,32768,131072,1048576
```

Inside **Interactive Chat**, switch thinking depth live anytime with:
- `/think none` — instant direct answers (zero `<think>` overhead)
- `/think low` — concise reasoning (up to 384 thinking tokens)
- `/think medium` — balanced reasoning (up to 1,536 thinking tokens)
- `/think high` — deep reasoning (up to 16,384 thinking tokens)
- `/clear` — reset context | `/exit` — quit

---

## 4. Optional `Qwen3.5` (`0.8B / 2B / 4B`) Lossless Super-Drafter

Built-in `RENDER-SPEC` (`Suffix-128 + B=128`) requires **zero extra downloads**. If you also want **`HYBRID-AUTO`** neural drafting (e.g. `138.8 tok/s` on Structured JSON, `273.8 tok/s` on Code Refactor — 100% BIT-EXACT):

```bash
# Pack any Hugging Face Qwen3.5 (0.8B, 2B, or 4B) folder in ~1–4 seconds with pure Rust (zero PyTorch!):
viewport-lm pack-draft --src ./models/Qwen3.5-0.8B --out ./models/Qwen3.5-0.8B/qwen35_08b_int8.safetensors

# Place it in ./models/Qwen3.5-0.8B/ for automatic discovery, or pass explicitly:
viewport-lm chat --profile 16gb-turbo --draft08 ./models/Qwen3.5-0.8B/qwen35_08b_int8.safetensors

# Disable auto-discovered drafter anytime:
viewport-lm chat --profile 16gb-turbo --no-draft
```

---

## 5. OpenAI-Compatible API Server (`Cursor`, `Open WebUI`, Python SDK)

Launch once:
```bash
viewport-lm serve --profile 16gb-turbo --port 8080
```

### Endpoints
| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Live engine status, VRAM alloc GB, RAM GB, BIM & KV hit-rates |
| `GET` | `/v1/models` | Lists active & available `qwen4-35b-a3b-viewport-*` model IDs |
| `POST` | `/v1/chat/completions` | Full OpenAI Chat Completions (`stream: true/false`, `reasoning_effort`, `temperature`, `top_p`, `max_tokens`, `stop`) |

### Supported `reasoning_effort` Levels
| `reasoning_effort` | Thinking Budget | Best For |
|---|---|---|
| `"none"` | `0` tokens (`<think></think>` skipped) | Autocomplete, fast Q&A, low latency |
| `"low"` | up to `384` thinking tokens | Quick code edits & daily chat |
| `"medium"` | up to `1,536` thinking tokens | Debugging, architecture, multi-step tasks |
| `"high"` | up to `16,384` thinking tokens | Hard math, complex refactoring, deep audits |

### Python `openai` SDK Example
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="viewport-local")

stream = client.chat.completions.create(
    model="qwen4-35b-a3b-viewport-16gb-turbo",
    messages=[{"role": "user", "content": "Prove why sqrt(2) is irrational in 3 steps."}],
    reasoning_effort="low",   # "none" | "low" | "medium" | "high"
    temperature=0.0,
    max_tokens=512,
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta
    if getattr(delta, "reasoning_content", None):
        print(delta.reasoning_content, end="", flush=True)
    if delta.content:
        print(delta.content, end="", flush=True)
```

---

## 6. Building from Source (macOS / Windows / Linux)

`build.rs` automatically selects the right backend and GPU architecture:

```bash
# macOS (Apple Silicon M1–M5, Metal 4 — requires Xcode Command Line Tools + Rust)
cargo build --release
./target/release/viewport-lm

# Linux (NVIDIA CUDA 12.x — auto-detects GPU sm_XX via nvidia-smi)
cargo build --release
./target/release/viewport-lm
```

```powershell
# Windows (inside Visual Studio Developer Prompt with CUDA 12.x — auto-detects CUDA_PATH & sm_XX)
cargo build --release
copy target\release\viewport-lm.exe bin\viewport-lm.exe
.\bin\viewport-lm.exe
```
*(Override target CUDA architecture anytime with `Q4GEO_CUDA_ARCH=sm_89` or `sm_90` or `sm_120`.)*
