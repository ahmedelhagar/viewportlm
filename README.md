# ViewPort-LM — Geometric Virtual-Texture MoE & 3-Level Spherical BVH Inference Engine

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24957956.svg)](https://doi.org/10.5281/zenodo.24957956)
[![Hugging Face Weights](https://img.shields.io/badge/🤗%20Hugging%20Face-ahmedelhaggar%2Fviewportlm-yellow)](https://huggingface.co/ahmedelhaggar/viewportlm)
[![Platforms](https://img.shields.io/badge/Platforms-Windows%20CUDA%20%7C%20macOS%20Apple%20Silicon%20Metal%204%20%7C%20Linux%20CUDA-10b981)](#quickstart-plug-choose--play)

> **Run FP16-class `Qwen4-35B-A3B` across Windows (NVIDIA CUDA), macOS (Apple Silicon M1–M5 Metal 4), and Linux (NVIDIA CUDA) across EVERY GPU VRAM tier (`2 GB → 32 GB`) with 1,048,576 (`1M`) out-of-core KV retrieval, Lossless `RENDER-SPEC` acceleration (up to `591 tok/s` BIT-EXACT), Plug-Choose-Play launcher, and full OpenAI-Compatible API (`reasoning_effort: none | low | medium | high`).**
>
> - **Technical Preprint (Official CERN / Zenodo DOI):** [10.5281/zenodo.24957956](https://doi.org/10.5281/zenodo.24957956) ([Zenodo Record](https://zenodo.org/records/24957956))
> - **Pre-Packed Weights on Hugging Face (Apache 2.0):** [huggingface.co/ahmedelhaggar/viewportlm](https://huggingface.co/ahmedelhaggar/viewportlm) (`base/` + `h6-awq/` + `z3-16gb/`)

![ViewPort-LM True Linear Memory Victory](docs/charts/04_linear_memory_victory_vs_all.png)

---

## Highlights (v2.0 Cross-Platform)

- **Native Cross-Platform Engine (Zero Python, Zero PyTorch):**
  - **Apple Silicon (`M1–M5` Metal 4):** Standalone native ObjC++/Metal 4 binary (`bin/viewport-lm-macos-arm64`, embedded shaders — **2.0 MB**, zero external dependencies!). Measured live on **Apple M5 Max**: `88–103 tok/s` `B=1`, **`274 tok/s`** Code Edit, **`508–681 tok/s`** Long-File Fast-Apply (`BIT-EXACT 100%`), **`1,259 tok/s`** batch kernel (`B=128`), and **`40.1 tok/s` at `1,048,576` (`1M`) tokens with `3/3 (100%)` multi-needle recall**!
  - **Windows (`NVIDIA CUDA 12.x`):** Pre-built native binary (`bin/viewport-lm.exe`) + automatic `CUDA_PATH` and GPU `sm_XX` detection in `build.rs`.
  - **Linux (`NVIDIA CUDA 12.x`):** Automatic `CUDA_HOME` & `nvidia-smi` `sm_XX` detection + native `O_DIRECT` zero-OS-cache streaming. Measured live on **NVIDIA H100**: `110–118 tok/s` `B=1`, **`265 tok/s`** Code Edit, **`591 tok/s`** Long-File Fast-Apply (`BIT-EXACT 100%`), **`1,359 tok/s`** batch kernel (`B=128`), and **`3/3 (100%)` recall at `1M` tokens**!
- **Automatic Lossless `RENDER-SPEC` + Optional `Qwen3.5` (`0.8B / 2B / 4B`) `HYBRID-AUTO` (`0.000%` Quality Loss):**
  - Built-in **`RENDER-SPEC` (`Suffix-128 + B=128` 1-Launch Graph Verify)** runs out-of-the-box in `chat` and `serve` with **zero extra weights** and **0% quality loss** (`2.4× – 6.25×` speedup on code editing, refactoring, and fast-apply!).
  - Drop an optional packed `Qwen3.5` INT8 drafter (`0.8B / 2B / 4B`, packed in ~1s via `viewport-lm pack-draft`) into `models/` and ViewPort-LM auto-enables **`HYBRID-AUTO`** (`138.8 tok/s` on Structured JSON, `273.8 tok/s` on Code Refactor, `508–681 tok/s` on Long-File Apply — 100% BIT-EXACT!).
- **FP16-Class Quality Across `2 GB → 32 GB` VRAM:** One pristine **`H6-AWQ`** weight pack (`6.25 bpw` + Zero-Cost Diagonal-Hessian Hadamard folding) powers **every VRAM profile** from `2 GB` to `32 GB` via lightweight JSON profiles (`profiles/qwen4-35b-a3b-viewport-*.json`).
- **Strictly Dominates Simulated `GGUF` K-Quants in Identical H200 Harness:**
  - **`ViewPort-LM H6-AWQ`** (`38.43 GB` total incl. 4-bit Engram — **`10.5 GB` smaller than `GGUF Q6_K`**):
    - **`KLD vs BF16` (`51,100` WT2 tokens):** **`0.04375`** *(beats simulated `48.9 GB GGUF Q6_K`'s `0.04794`!)*
    - **`Full HumanEval 164/164`:** **`146/164 (89.02%)`** *(beats `BF16`'s `144/164` & simulated `GGUF Q4_K_M+imatrix`'s `144/164`!)*
    - **`Full ARC-Challenge 1,168/1,168`:** **`1,110/1,168 (95.03%)`** *(beats `BF16`'s `94.86%`, simulated `GGUF Q6_K`'s `94.43%`, and `GGUF Q4_K_M+imatrix`'s `94.43%`!)*
  - **`ViewPort-LM Z3-16GB`** (`26.31 GB` total / `15.42 GB` live VRAM — fits 100% resident on **ONE 16 GB GPU or 24 GB+ Apple Silicon Mac** at **`88–123 tok/s`**!):
    - **`KLD vs BF16`:** **`0.11255`** *(beats simulated `37.31 GB GGUF Q4_K_M`'s `0.13057` by `-13.8%` at `-11.0 GB` smaller, while naive uniform `28.5 GB GGUF Q3_K_M` degrades to `KLD = 1.512`)*
    - **`Full ARC-Challenge 1,168/1,168`:** **`1,104/1,168 (94.52%)`** *(beats simulated `GGUF Q6_K` & `GGUF Q4_K_M+imatrix`!)*
- **Strict Zero-OS-Cache Hardware Verification (`--no-os-cache`):** Native Win32 `FILE_FLAG_NO_BUFFERING`, macOS `F_NOCACHE`, and Linux `O_DIRECT` on exact `4,096`-byte aligned expert tiers — **0 bytes** hidden OS Page Cache!
- **1,048,576 (`1M`) Token Out-of-Core KV Storage & Retrieval via 3-Level Spherical Angular BVH + NVMe `.q4blk` Sidecar:** Prunes **`96.86%`** of KV cones at `1M` tokens with **`3/3 (100%)`** multi-needle recall verified live on **Windows CUDA, Linux H100 CUDA, and Apple M5 Max Metal 4**!

![ViewPort-LM v2.0 Cross-Platform SpeedLab & Batch Scaling](docs/charts/05_cross_platform_speedlab_m5_cuda.png)

---

## Quickstart (Plug, Choose & Play)

### Step 1 — Download Pre-Packed Weights Once
Download `base/` + `z3-16gb/` (for 16 GB+ GPUs & 24 GB+ Macs) or `base/` + `h6-awq/` (for 2 GB–32 GB GPUs) from [huggingface.co/ahmedelhaggar/viewportlm](https://huggingface.co/ahmedelhaggar/viewportlm) into `./models/viewportlm/` (or set `VIEWPORT_MODELS_DIR`).

### Step 2 — Run With ZERO Flags!
```bash
# macOS (Apple Silicon M1–M5, Metal 4 — pre-built standalone binary!)
./bin/viewport-lm-macos-arm64

# Windows (NVIDIA CUDA)
.\bin\viewport-lm.exe

# Linux / Build from source on ANY OS (Windows / macOS / Linux)
cargo build --release
./target/release/viewport-lm
```
ViewPort-LM automatically detects your **Apple Silicon GPU** or **NVIDIA GPU(s)**, checks which weights are present, recommends the optimal profile, and lets you pick **Chat**, **OpenAI API Server**, **Benchmark**, **SpeedLab**, or **1M Context Stress Test**.

### Fast One-Line Commands (All Platforms)
```bash
viewport-lm list                                         # Auto-detect GPU & profiles
viewport-lm chat      --profile 16gb-turbo               # Interactive Chat + Lossless RENDER-SPEC
viewport-lm serve     --profile 16gb-turbo --port 8080   # OpenAI API (Cursor / Open WebUI)
viewport-lm speedlab  --profile 16gb-turbo               # Lossless BIT-EXACT SpeedLab audit
viewport-lm stress-1m --profile 16gb-turbo --contexts 4096,32768,131072,1048576
```

---

## Documentation & Scientific Proof

| Document | Contents |
|---|---|
| [paper/ViewPort_LM_Preprint.pdf](paper/ViewPort_LM_Preprint.pdf) | Full 8-page Technical Preprint PDF (+ [LaTeX](paper/ViewPort_LM_Preprint.tex) & [SHA-256 Proof](paper/SHA256_PROOF.txt)) |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Complete measured tables: H200 Full-N (`HumanEval 164`, `ARC-Challenge 1,168`, `MMLU 1,425`, `WT2 51.1K`) + All 11 VRAM Profiles (`2 GB → 32 GB`) + `4K → 1M` Matrix + **Apple M5 Max Metal 4 vs NVIDIA H100 SpeedLab** |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Deep technical design: AWQ-Hadamard Zero-Cost Folding, H6/Z3 Binary Layout, Virtual-Texture Pool, 3-Level Spherical Angular BVH, Custom CUDA & Metal 4 Kernels |
| [docs/USAGE.md](docs/USAGE.md) | Plug-Choose-Play guide for **Windows, macOS M1–M5 & Linux**, OpenAI API reference, Cursor IDE & Open WebUI setup, `pack-draft` for `Qwen3.5` drafters |
| [docs/charts/](docs/charts/) | High-DPI comparison charts (**Green** = ViewPort-LM, **Orange** = Qwen4 FP16 & GGUFs, **Red** = Claude Opus 4.8) |

---

## Repository Structure (GitHub-Ready)

```text
ViewPort-LM/
├── bin/
│   ├── viewport-lm-macos-arm64  # Pre-built standalone release binary (macOS Apple Silicon M1–M5 Metal 4)
│   └── viewport-lm.exe          # Pre-built release binary (Windows CUDA)
├── src/                         # Native Rust engine (launcher, profiles, OpenAI API, BIM pool, 3-Level BVH, RENDER-SPEC, Qwen3.5 drafter)
├── metal/                       # Native Apple Silicon Metal 4 kernels & ObjC++ runtime (embedded at compile time)
├── cuda/q4geo_kernels.cu        # Custom Zero-cuBLAS CUDA kernels (H6/H4/S16/Z3, DeltaNet, FlashDecode, BVH, Tree-16)
├── profiles/                    # Lightweight JSON VRAM profiles (2gb..32gb + 16gb-turbo + 2gb-z3)
├── benchmarks/                  # Reproducible benchmark scripts, portable chart generator & raw measured JSON logs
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
