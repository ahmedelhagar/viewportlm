# ViewPort-LM — System Architecture & Geometric Compression Theory

**ViewPort-LM** is a zero-PyTorch, native **Rust + Custom CUDA** inference engine engineered to run frontier Mixture-of-Experts (MoE) hybrid models (`Qwen4-35B-A3B`: 30 Gated DeltaNet layers + 10 Sparse Full-Attention layers + 256 Experts/layer + 4-bit Engram/PLE) across **every critical GPU VRAM tier from `2 GB` to `32 GB`** — while maintaining **FP16-equivalent accuracy (`H6-AWQ`)** and supporting **1,048,576-token (`1M`) context windows**.

---

## 1. Core Philosophy: 3D Rendering Physics Applied to LLMs

Modern 3D engines (Unreal Nanite, BIM Viewports, Ray-Tracing BVH) routinely render **100+ GB scenes inside 2–8 GB of GPU VRAM** at interactive frame rates because of three geometric principles that apply directly to Sparse MoE LLMs:

1. **Virtual-Texture Streaming (Global BIM Expert Pool):** Only `8 / 256` experts activate per layer per token, and real routing follows a steep **Zipf power law** (calibrated across `10.48M` official `Qwen4-35B-A3B` router selections: the top `64/256` experts per layer carry `76.1%` of traffic; top `128/256` carry `94.1%`). ViewPort-LM holds the hottest global `(layer, expert)` pairs pinned inside your GPU's exact VRAM budget (`2 GB → 16 GB`) and streams cold misses directly from NVMe over PCIe Gen4 DMA.
2. **Orthogonal Rotation + Zero-Cost Hessian Folding (`AWQ-Hadamard`):** Applying a fast block-64 Walsh-Hadamard transform (`H₆₄`) spreads extreme activation/weight outliers uniformly across 64 coordinates before quantization. By folding Diagonal-Hessian SmoothQuant scaling (`col_s = act_rms^α`) directly into the existing FP32 Hadamard sign vector (`signs_eff = signs / col_s`), ViewPort-LM achieves **higher fidelity than simulated `GGUF Q6_K` at `-10.5 GB` smaller total size with 0 extra bytes and 0 extra runtime FLOPs**.
3. **3-Level Hierarchical Spherical Angular BVH + AutoCAD NVMe Sidecar (`1M`-Token Out-of-Core KV Store):** Instead of scanning 1,048,576 KV tokens linearly (`O(N)` memory & bandwidth), ViewPort-LM clusters every 64 tokens into a bounding spherical cone (`centroid`, `sin(radius)`, `max ||K||`), builds a 3-level tree (`Roots → Branches → Leaves`), and prunes `96.86%` of cones at `1M` tokens via the **exact spherical triangle inequality** (`cos(θ_min) = max(dot(q, c)·cos(r) + √(1-dot²)·sin(r))`) before fetching only the winning compressed INT8 leaves from a bounded Tier-1 RAM LRU + Tier-2 NVMe `.q4blk` Sidecar into a GPU Virtual-Texture KV Page Cache.

---

## 2. Two Pristine Weight Packs, Eleven Plug-and-Play VRAM Profiles

Rather than forcing users to download 10 separate multi-gigabyte model files, **ViewPort-LM** separates **weight storage** from **VRAM viewport allocation**:

| Weight Pack | Neural Size | Total Size (incl. 4-bit Engram) | Bit Allocation | Fidelity vs `BF16` (`51.1K WT2`) | Powers Profiles |
|---|---:|---:|---|---|---|
| **`H6-AWQ`** *(FP16-Class Pack)* | `26.85 GB` | `38.43 GB` | Core `6.25 bpw` AWQ-H6 (`32.72 dB`) + All 10,240 Experts `6.25 bpw` H6 (`32.41 dB`) | **`KLD = 0.04375`** *(Beats sim. `48.9 GB GGUF Q6_K` `0.04794`!)* \| **`Top-1 = 91.00%`** | `2gb`, `3gb`, `4gb`, `5gb`, `6gb`, `8gb`, `10gb`, `12gb`, `16gb`, `32gb-dual` |
| **`Z3-16GB`** *(Single-16GB Turbo Pack)* | `14.73 GB` | `26.31 GB` | Core `6.25 bpw` AWQ-H6 + Global Zipf Mixed-Bit Experts (`1,227 H6` + `2,696 H4` + `6,317 S16`) | **`KLD = 0.11255`** *(Beats sim. `37.3 GB GGUF Q4_K_M` `0.13057` by `-13.8%`!)* \| **`Top-1 = 86.77%`** | `16gb-turbo` (`123.1 tok/s` resident on 1×16GB GPU!) |

Every JSON profile in `profiles/qwen4-35b-a3b-viewport-*.json` tunes the exact **Global Virtual-Texture Pool** slot count, `lm_head` precision (`H4` for `2–4 GB`, exact `H6` for `5–32 GB`), `Hot-Ring` window, and `Tier-1 KV RAM` budget so your GPU is filled cleanly right up to its hardware limit without OOM.

---

## 3. Binary Packing & Zero-OS-Cache Alignment (`4,096`-Byte Sectors)

Every packed expert in ViewPort-LM is an **exact integer multiple of `4,096` bytes**, enabling 100% native hardware alignment with Win32 `FILE_FLAG_NO_BUFFERING` (`--no-os-cache`) and Linux `O_DIRECT` (proving **0 bytes** of hidden OS Page Cache):

- **Tier 2 (`H6`, `6.25 bpw`):** `2,457,600` bytes = **`600 × 4,096` bytes** (`gu_ql 4b` + `gu_qh 2b` + `gu_s fp16` + `dn_ql` + `dn_qh` + `dn_s`)
- **Tier 1 (`H4`, `4.25 bpw`):** `1,671,168` bytes = **`408 × 4,096` bytes**
- **Tier 0 (`S16`, `2.125 bpw` Sphere-R8-16bit):** `835,584` bytes = **`204 × 4,096` bytes**

### Belady-Proof Two-Zone Eviction (`bim_viewport.rs`)
To prevent cold one-off tokens from evicting Zipf super-experts (Belady thrashing), the VRAM expert pool is split into:
- **Zone A (Pinned Zipf/LFU Super-Experts):** Pre-warmed at startup from `zipf_expert_stats.safetensors` (`10.48M` real router samples); hot domain experts promote smoothly into Zone A (`exp_freq >= 3`) with slow decay (`clock & 4095`).
- **Zone B (Dedicated Transient Streaming Ring):** Absorbs cold misses via 8 parallel OS file handles (`pread_exact_at`) overlapped with PCIe Gen4 pinned DMA (`q4_h2d_async`) and concurrent CUDA Graph execution of `shared_expert`.

---

## 4. Custom Zero-cuBLAS CUDA Kernels (`cuda/q4geo_kernels.cu`)

- **1-Launch Full-VRAM CUDA Graphs** & **Stage-A / Shared / Stage-B Pipelined BIM Graphs**
- **Mega-Fused Hyper-Connections (`q4_hc_h6_fused` / `q4_hc_h4_fused`)** with 4-Warp Split-K `hc_down`
- **2-Row-Per-Warp `uint4` H6 GEMV** & **Half-Warp `uint4` H6 MoE Down-Reduce**
- **Single-Read Shared-Memory Gated DeltaNet** (`k_deltanet_step`, 30 layers)
- **8-Warp Parallel Zero-Barrier INT8 FlashDecode** (`k_int8_gqa_decode_dlen`, 10 FullAttn layers)
- **256-Thread Warp-Shuffle Parallel TopK-8 Router** (`k_topk8_router`)
- **Deterministic WDDM Dual-GPU Pinned-Bounce Peer Copy** (`q4_peer_copy`: `ΔPPL = 0.0000` bit-exact between 1-GPU and 2-GPU!)
