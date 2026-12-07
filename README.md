# ViewPort-LM — Geometric Virtual-Texture MoE & 3-Level Spherical BVH Inference Engine

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24957956.svg)](https://doi.org/10.5281/zenodo.24957956)
[![Hugging Face Weights](https://img.shields.io/badge/🤗%20Hugging%20Face-ahmedelhaggar%2Fviewportlm-yellow)](https://huggingface.co/ahmedelhaggar/viewportlm)

> **Run FP16-class `Qwen4-35B-A3B` across EVERY critical GPU VRAM tier (`2 GB → 32 GB`) with 1,048,576 (`1M`) out-of-core KV retrieval, Plug-Choose-Play launcher, and full OpenAI-Compatible API (`reasoning_effort: none | low | medium | high`).**
>
> - **Technical Preprint (Official CERN / Zenodo DOI):** [10.5281/zenodo.24957956](https://doi.org/10.5281/zenodo.24957956) ([Zenodo Record](https://zenodo.org/records/24957956))
> - **Pre-Packed Weights on Hugging Face (Apache 2.0):** [huggingface.co/ahmedelhaggar/viewportlm](https://huggingface.co/ahmedelhaggar/viewportlm) (`base/` + `h6-awq/` + `z3-16gb/`)

![ViewPort-LM True Linear Memory Victory](docs/charts/04_linear_memory_victory_vs_all.png)

---

## Highlights

- **FP16-Class Quality Across `2 GB → 32 GB` VRAM:** One pristine **`H6-AWQ`** weight pack (`6.25 bpw` + Zero-Cost Diagonal-Hessian Hadamard folding) powers **every VRAM profile** from `2 GB` to `32 GB` via lightweight JSON profiles (`profiles/qwen4-35b-a3b-viewport-*.json`).
- **Strictly Dominates Simulated `GGUF` K-Quants in Identical H200 Harness:**
  - **`ViewPort-LM H6-AWQ`** (`38.43 GB` total incl. 4-bit Engram — **`10.5 GB` smaller than `GGUF Q6_K`**):
    - **`KLD vs BF16` (`51,100` WT2 tokens):** **`0.04375`** *(beats simulated `48.9 GB GGUF Q6_K`'s `0.04794`!)*
    - **`Full HumanEval 164/164`:** **`146/164 (89.02%)`** *(beats `BF16`'s `144/164` & simulated `GGUF Q4_K_M+imatrix`'s `144/164`!)*
    - **`Full ARC-Challenge 1,168/1,168`:** **`1,110/1,168 (95.03%)`** *(beats `BF16`'s `94.86%`, simulated `GGUF Q6_K`'s `94.43%`, and `GGUF Q4_K_M+imatrix`'s `94.43%`!)*
  - **`ViewPort-LM Z3-16GB`** (`26.31 GB` total / `14.07 GiB` live VRAM — fits 100% resident on **ONE 16 GB GPU** at **`123.1 tok/s`**!):
    - **`KLD vs BF16`:** **`0.11255`** *(beats simulated `37.31 GB GGUF Q4_K_M`'s `0.13057` by `-13.8%` at `-11.0 GB` smaller, while naive uniform `28.5 GB GGUF Q3_K_M` degrades to `KLD = 1.512`)*
    - **`Full ARC-Challenge 1,168/1,168`:** **`1,104/1,168 (94.52%)`** *(beats simulated `GGUF Q6_K` & `GGUF Q4_K_M+imatrix`!)*
  - *(Note: GGUF baselines are evaluated via block-exact PyTorch quant/dequant simulation on the identical BF16 reference harness, not `llama.cpp` binary `.gguf` files.)*
- **Strict Zero-OS-Cache Hardware Verification (`--no-os-cache`):** Native Win32 `FILE_FLAG_NO_BUFFERING` / Linux `O_DIRECT` on exact `4,096`-byte aligned expert tiers — **0 bytes** hidden OS Page Cache!
- **1,048,576 (`1M`) Token Out-of-Core KV Storage & Retrieval via 3-Level Spherical Angular BVH + NVMe `.q4blk` Sidecar:** Prunes **`96.86%`** of KV cones at `1M` tokens with bounded RAM (`< 1.3 GB` on 16 GB GPU, `< 1.0 GB` on 8 GB GPU, `0.35 GB` on 3 GB GPU) and `20/20 (100%)` 3-needle recall.
- **Zero-Flag Plug, Choose & Play + OpenAI-Compatible API (`Cursor`, `Open WebUI`, Python SDK):** Supports SSE streaming, `GET /v1/models`, `POST /v1/chat/completions`, and standard OpenAI `reasoning_effort` (`none`, `low`, `medium`, `high`) with separate `reasoning_content` & `content`.

---

## Quickstart (Plug, Choose & Play)

### Option 1 — Zero Flags (Interactive GPU Auto-Detector)
```powershell
.\bin\viewport-lm.exe
```
Automatically detects your NVIDIA GPU VRAM, recommends the best profile, and lets you choose **Chat**, **OpenAI API Server**, **Benchmark**, or **1M Context Stress Test**.

### Option 2 — Fast Terminal Commands
```powershell
.\bin\viewport-lm.exe list
.\bin\viewport-lm.exe chat  --profile 6gb        --reasoning medium
.\bin\viewport-lm.exe chat  --profile 16gb-turbo --reasoning none
.\bin\viewport-lm.exe serve --profile 8gb        --port 8080
.\bin\viewport-lm.exe stress-1m --profile 16gb --contexts 4096,32768,131072,1048576
```

---

## Documentation & Scientific Proof

| Document | Contents |
|---|---|
| [paper/ViewPort_LM_Preprint.pdf](paper/ViewPort_LM_Preprint.pdf) | Full 8-page Technical Preprint PDF (+ [LaTeX](paper/ViewPort_LM_Preprint.tex) & [SHA-256 Proof](paper/SHA256_PROOF.txt)) |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Complete measured tables: H200 Full-N (`HumanEval 164`, `ARC-Challenge 1,168`, `MMLU 1,425`, `WT2 51.1K`) + All 11 Live VRAM Profiles (`2 GB → 32 GB`) + `4K → 1M` Out-of-Core KV Retrieval Matrix |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Deep technical design: AWQ-Hadamard Zero-Cost Folding, H6/Z3 Binary Layout, Belady-Proof Two-Zone Virtual-Texture Pool, 3-Level Spherical Angular BVH, Custom CUDA Kernels |
| [docs/USAGE.md](docs/USAGE.md) | Plug-Choose-Play guide, CLI shortcuts, OpenAI API reference, Cursor IDE & Open WebUI setup, `reasoning_effort` control |
| [docs/charts/](docs/charts/) | High-DPI comparison charts (**Green** = ViewPort-LM, **Orange** = Qwen4 FP16 & GGUFs, **Red** = Claude Opus 4.8) |

---

## Repository Structure (GitHub-Ready)

```text
ViewPort-LM/
├── bin/viewport-lm.exe          # Pre-built native release binary (Windows CUDA)
├── src/                         # Native Rust engine (launcher, profiles, OpenAI API, BIM pool, 3-Level BVH)
├── cuda/q4geo_kernels.cu        # Custom Zero-cuBLAS CUDA kernels (H6/H4/S16/Z3, DeltaNet, FlashDecode, BVH)
├── profiles/                    # 11 lightweight JSON VRAM profiles (2gb..32gb)
├── benchmarks/                  # Reproducible benchmark scripts & raw measured JSON logs
└── docs/                        # Architecture, Usage, Benchmarks & Publication-Grade Charts
```
*(Large model weight files `*.safetensors` / `*.bin` and runtime NVMe sidecars `*.q4blk` are excluded via `.gitignore` so the repository stays lightweight and GitHub-ready.)*

---

## Citation

If you use **ViewPort-LM**, its geometric quantization (`AWQ-Hadamard`, `Z3`), or its 3-Level Spherical Angular BVH in your work, please cite our Zenodo preprint:

```bibtex
@misc{elhaggar2026viewportlm,
  author       = {Elhaggar, Ahmed Abdelmoneem Mosleh Yousef},
  title        = {{ViewPort-LM: Geometric Virtual-Texture MoE Streaming, Zero-Cost Diagonal-Hessian Hadamard Quantization, and Hierarchical Spherical BVH for 1M-Token Out-of-Core KV Retrieval Across 2 GB--32 GB GPUs}},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {1.0},
  doi          = {10.5281/zenodo.24957956},
  url          = {https://doi.org/10.5281/zenodo.24957956}
}
```
