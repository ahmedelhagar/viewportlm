# ViewPort-LM — Quickstart & Usage Guide (Plug, Choose & Play)

No flag soup. No Python environment. No PyTorch. One native binary: **`bin\viewport-lm.exe`**.

---

## 1. Plug, Choose & Play (Zero Flags!)

Just run `viewport-lm.exe` with **no arguments at all**:

```powershell
.\bin\viewport-lm.exe
```

ViewPort-LM automatically:
1. Detects every NVIDIA GPU and its exact total/free VRAM.
2. Recommends the optimal `qwen4-35b-a3b-viewport-*` profile for your hardware.
3. Lets you pick:
   - **`[1]` Interactive Chat**
   - **`[2]` OpenAI-Compatible API Server** (`http://127.0.0.1:8080/v1`)
   - **`[3]` Quick Speed Benchmark**
   - **`[4]` 1M Context Multi-Needle Stress Test**
4. Lets you select **Reasoning / Thinking Effort** (`none`, `low`, `medium`, `high`).

---

## 2. Fast One-Line Terminal Commands

Use short profile aliases (`2gb`, `3gb`, `4gb`, `5gb`, `6gb`, `8gb`, `10gb`, `12gb`, `16gb`, `16gb-turbo`, `32gb`) or the full model ID (`qwen4-35b-a3b-viewport-6gb-vram`):

```powershell
# List detected GPUs & all 11 profiles
.\bin\viewport-lm.exe list

# Interactive Chat on a 6 GB VRAM profile (Profile-Exact H6-AWQ!) with medium thinking
.\bin\viewport-lm.exe chat --profile 6gb --reasoning medium

# Instant-response Chat (no thinking tokens) on a 3 GB VRAM GPU
.\bin\viewport-lm.exe chat --profile 3gb --reasoning none

# Single-16GB GPU 123 tok/s Turbo mode
.\bin\viewport-lm.exe chat --profile 16gb-turbo

# Dual-GPU 32GB Full-VRAM Profile-Exact mode (130 tok/s)
.\bin\viewport-lm.exe chat --profile 32gb

# Start OpenAI-Compatible API Server (for Cursor / Open WebUI / SDKs)
.\bin\viewport-lm.exe serve --profile 8gb --port 8080 --reasoning medium

# Strict Zero-OS-Cache Hardware Proof (Win32 FILE_FLAG_NO_BUFFERING = 0 bytes OS Page Cache)
.\bin\viewport-lm.exe bench --profile 2gb --no-os-cache

# Run 1M-Token Out-of-Core KV Storage & Multi-Needle Retrieval Stress Test
.\bin\viewport-lm.exe stress-1m --profile 6gb --contexts 4096,32768,131072,1048576
```

Inside **Interactive Chat**, switch thinking depth live anytime with:
- `/think none` — instant direct answers (zero `<think>` overhead)
- `/think low` — concise reasoning (up to 384 thinking tokens)
- `/think medium` — balanced reasoning (up to 1,536 thinking tokens)
- `/think high` — deep reasoning (up to 16,384 thinking tokens)
- `/clear` — reset context | `/exit` — quit

---

## 3. OpenAI-Compatible API Server (`Cursor`, `Open WebUI`, Python SDK)

Launch the server once:

```powershell
.\bin\viewport-lm.exe serve --profile 16gb-turbo --port 8080
```

### Endpoints
| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Live engine status, CUDA alloc GB, RAM GB, BIM & KV hit-rates |
| `GET` | `/v1/models` | Lists active & available `qwen4-35b-a3b-viewport-*` model IDs |
| `POST` | `/v1/chat/completions` | Full OpenAI Chat Completions (`stream: true/false`, `reasoning_effort`, `temperature`, `top_p`, `max_tokens`, `stop`) |

### Supported `reasoning_effort` Levels (Standard OpenAI Parameter)
| `reasoning_effort` | Thinking Budget | Best For |
|---|---|---|
| `"none"` | `0` tokens (`<think></think>` skipped) | Autocomplete, fast Q&A, low latency |
| `"low"` | up to `384` thinking tokens | Quick code edits & daily chat |
| `"medium"` | up to `1,536` thinking tokens | Debugging, architecture, multi-step tasks |
| `"high"` | up to `16,384` thinking tokens | Hard math, complex refactoring, deep audits |

Both streaming (`delta.reasoning_content` + `delta.content`) and non-streaming (`message.reasoning_content` + `message.content`) follow the standard reasoning-model JSON schema so **Cursor** and **Open WebUI** display collapsible thinking blocks natively!

### Setup in Cursor IDE
1. Open **Settings → Models → OpenAI API Key**.
2. Toggle **Override OpenAI Base URL** → `http://127.0.0.1:8080/v1`
3. API Key → `viewport-local`
4. Add custom model ID → e.g. `qwen4-35b-a3b-viewport-8gb-vram` (or `qwen4-35b-a3b-viewport-16gb-turbo`).

### Setup in Open WebUI
1. Go to **Admin Panel → Settings → Connections → OpenAI API**.
2. URL: `http://127.0.0.1:8080/v1` | Key: `viewport-local`.
3. Select any `qwen4-35b-a3b-viewport-*` model and adjust **Reasoning Effort** in the chat parameters!

### Python `openai` SDK Example
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="viewport-local")

stream = client.chat.completions.create(
    model="qwen4-35b-a3b-viewport-8gb-vram",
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

## 4. Building from Source (Windows / Linux)

```powershell
# Windows (inside VS 2022 Developer Prompt with CUDA 12.x installed)
cargo build --release
copy target\release\viewport-lm.exe bin\viewport-lm.exe
```
