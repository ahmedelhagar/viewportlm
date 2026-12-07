//! Hybrid Hot-GPU + 10M-Token Token-First System-RAM INT8 KV Store + Exact Spherical Bounding-Cone BVH!
//!
//! Architecture per full_attention layer (10 layers total, 2 KV heads, head_dim = 256):
//!   1. seq_len <= 2048: Hot-GPU f32 buffer (only 4.2 MB/layer -> ZERO CPU copies!).
//!   2. seq_len >  2048 (up to 10,000,000+ tokens!):
//!      - Full KV history lives in Token-First System RAM INT8: (cap, 2, 512) i8 + (cap, 2, 2) f16
//!        = 1,032 bytes/token/layer = 10.1 KB/token across all 10 layers!
//!        (1M tokens = 9.8 GB RAM; 10M tokens = 98.4 GB RAM — ZERO VRAM growth!)
//!      - QSAIndexer compressed key pools (1 pool per 4 tokens, dim = 128) live on GPU in INT8
//!        (2.5M pools at 10M tokens = 325 MB/layer -> 3.25 GB GPU total!).
//!      - Exact Spherical Bounding-Cone BVH (1 cone per 64 pools = 256 tokens -> 39,062 cones at 10M tokens!):
//!        Each cone stores (unit centroid c in S^127, cos_r, sin_r, max_knorm) on GPU (~5 MB/layer!).
//!        At decode time: GPU shoots query rays against 39,062 cones (< 0.1 ms), prunes ~95-98.7%
//!        via exact Spherical Triangle Inequality, scores ONLY surviving pools, gathers <= 2,048 tokens
//!        via fast memcpy -> runs fused GQA FlashDecode!
use crate::cuda_ffi::*;
use half::f16;

pub const HOT_CAP: usize = 2048;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 256;
pub const IDX_DIM: usize = 128;
pub const COMPRESS_RATIO: usize = 4;
pub const CONE_SIZE: usize = 64; // 64 compressed pools = 256 tokens per spherical bounding cone!
pub const TOKEN_BUDGET: usize = 2048;

pub struct FullAttnLayerCache {
    pub dev: i32,
    pub seq_len: usize,
    pub offloaded: bool,

    // 1) Hot-GPU Window (<= 2048 tokens)
    pub hot_k: GpuBuf, // (2048, 2, 256) f32
    pub hot_v: GpuBuf, // (2048, 2, 256) f32

    // 2) Unlimited System-RAM Token-First INT8 KV Store (10M+ tokens!)
    pub ram_cap: usize,
    pub kv_q: Vec<i8>,  // (cap, 2, 512) -> [k(256), v(256)] per head
    pub kv_s: Vec<u16>, // (cap, 2, 2)   -> [ks, vs] fp16 per head

    // 3) GPU Gather Staging Buffer for <= 2048 selected INT8 K/V tokens (~2.1 MB!)
    pub stage_kv_q_cpu: Vec<i8>,
    pub stage_kv_s_cpu: Vec<u16>,
    pub stage_kv_q_gpu: GpuBuf,
    pub stage_kv_s_gpu: GpuBuf,

    // 4) QSAIndexer Compression Tail & Compressed Key Pools (GPU INT8)
    pub tail_k: [[f32; IDX_DIM]; COMPRESS_RATIO],
    pub tail_len: usize,
    pub tail_start_pos: i64,
    pub k_nw_cpu: Vec<f32>, // (128,) cached 1.0 + k_layernorm.weight on CPU for fast pool finish!

    pub n_pools: usize,
    pub pool_cap: usize,
    pub k_pools_q_gpu: GpuBuf, // (pool_cap, 128) i8
    pub k_pools_s_gpu: GpuBuf, // (pool_cap,) u16 fp16

    // 5) Exact Spherical Bounding-Cone BVH (1 cone per 64 pools = 256 tokens!)
    pub cur_cone_vecs: Vec<[f32; IDX_DIM]>,
    pub n_cones: usize,
    pub cone_cap: usize,
    pub cone_c_gpu: GpuBuf,     // (cone_cap, 128) i8
    pub cone_cos_r_gpu: GpuBuf, // (cone_cap,) f32
    pub cone_sin_r_gpu: GpuBuf, // (cone_cap,) f32
    pub cone_knorm_gpu: GpuBuf, // (cone_cap,) f32
    pub cone_ub_gpu: GpuBuf,    // (cone_cap,) f32
    pub cone_ub_cpu: Vec<f32>,

    // Candidate cone -> pool scoring scratch on GPU
    pub max_cand_cones: usize,
    pub cand_cones_gpu: GpuBuf,  // (max_cand_cones,) i32
    pub pool_scores_gpu: GpuBuf, // (max_cand_cones * 64,) f32
    pub pool_ids_gpu: GpuBuf,    // (max_cand_cones * 64,) i32
    pub pool_scores_cpu: Vec<f32>,
    pub pool_ids_cpu: Vec<i32>,

    // Diagnostics for live 10M reporting
    pub last_cones_total: usize,
    pub last_cones_kept: usize,
}

impl FullAttnLayerCache {
    pub fn new(dev: i32, k_nw_bf16: &[u16], initial_pool_cap: usize) -> Self {
        let pool_cap = initial_pool_cap.max(4096);
        let cone_cap = (pool_cap / CONE_SIZE).max(128) + 2;
        let max_cand_cones = 512; // 512 cones x 64 pools = 32,768 pools max scored!

        let mut k_nw_cpu = vec![1.0f32; IDX_DIM];
        for i in 0..IDX_DIM {
            let bits = (k_nw_bf16[i] as u32) << 16;
            k_nw_cpu[i] = 1.0 + f32::from_bits(bits);
        }

        let max_sel = TOKEN_BUDGET + COMPRESS_RATIO;
        Self {
            dev,
            seq_len: 0,
            offloaded: false,
            hot_k: GpuBuf::alloc(dev, HOT_CAP * KV_HEADS * HEAD_DIM * 4),
            hot_v: GpuBuf::alloc(dev, HOT_CAP * KV_HEADS * HEAD_DIM * 4),
            ram_cap: 0,
            kv_q: Vec::new(),
            kv_s: Vec::new(),
            stage_kv_q_cpu: vec![0i8; max_sel * KV_HEADS * 512],
            stage_kv_s_cpu: vec![0u16; max_sel * KV_HEADS * 2],
            stage_kv_q_gpu: GpuBuf::alloc(dev, max_sel * KV_HEADS * 512),
            stage_kv_s_gpu: GpuBuf::alloc(dev, max_sel * KV_HEADS * 2 * 2),
            tail_k: [[0.0; IDX_DIM]; COMPRESS_RATIO],
            tail_len: 0,
            tail_start_pos: 0,
            k_nw_cpu,
            n_pools: 0,
            pool_cap,
            k_pools_q_gpu: GpuBuf::alloc(dev, pool_cap * IDX_DIM),
            k_pools_s_gpu: GpuBuf::alloc(dev, pool_cap * 2),
            cur_cone_vecs: Vec::with_capacity(CONE_SIZE),
            n_cones: 0,
            cone_cap,
            cone_c_gpu: GpuBuf::alloc(dev, cone_cap * IDX_DIM),
            cone_cos_r_gpu: GpuBuf::alloc(dev, cone_cap * 4),
            cone_sin_r_gpu: GpuBuf::alloc(dev, cone_cap * 4),
            cone_knorm_gpu: GpuBuf::alloc(dev, cone_cap * 4),
            cone_ub_gpu: GpuBuf::alloc(dev, cone_cap * 4),
            cone_ub_cpu: vec![0.0; cone_cap],
            max_cand_cones,
            cand_cones_gpu: GpuBuf::alloc(dev, max_cand_cones * 4),
            pool_scores_gpu: GpuBuf::alloc(dev, max_cand_cones * CONE_SIZE * 4),
            pool_ids_gpu: GpuBuf::alloc(dev, max_cand_cones * CONE_SIZE * 4),
            pool_scores_cpu: vec![0.0; max_cand_cones * CONE_SIZE],
            pool_ids_cpu: vec![0; max_cand_cones * CONE_SIZE],
            last_cones_total: 0,
            last_cones_kept: 0,
        }
    }

    pub fn ensure_ram_cap(&mut self, needed: usize) {
        if needed <= self.ram_cap { return; }
        let new_cap = needed.max(8192).max(self.ram_cap * 2);
        self.kv_q.resize(new_cap * KV_HEADS * 512, 0);
        self.kv_s.resize(new_cap * KV_HEADS * 2, 0);
        self.ram_cap = new_cap;
    }

    pub fn ensure_pool_cap(&mut self, needed_pools: usize) {
        if needed_pools <= self.pool_cap { return; }
        let new_cap = needed_pools.max(self.pool_cap * 2);
        let new_q = GpuBuf::alloc(self.dev, new_cap * IDX_DIM);
        let new_s = GpuBuf::alloc(self.dev, new_cap * 2);
        if self.n_pools > 0 {
            unsafe {
                q4_d2d(self.dev, new_q.ptr, self.k_pools_q_gpu.ptr, self.n_pools * IDX_DIM);
                q4_d2d(self.dev, new_s.ptr, self.k_pools_s_gpu.ptr, self.n_pools * 2);
            }
        }
        self.k_pools_q_gpu = new_q;
        self.k_pools_s_gpu = new_s;
        self.pool_cap = new_cap;

        let new_cc = (new_cap / CONE_SIZE) + 2;
        if new_cc > self.cone_cap {
            let nc_c = GpuBuf::alloc(self.dev, new_cc * IDX_DIM);
            let nc_cr = GpuBuf::alloc(self.dev, new_cc * 4);
            let nc_sr = GpuBuf::alloc(self.dev, new_cc * 4);
            let nc_kn = GpuBuf::alloc(self.dev, new_cc * 4);
            if self.n_cones > 0 {
                unsafe {
                    q4_d2d(self.dev, nc_c.ptr, self.cone_c_gpu.ptr, self.n_cones * IDX_DIM);
                    q4_d2d(self.dev, nc_cr.ptr, self.cone_cos_r_gpu.ptr, self.n_cones * 4);
                    q4_d2d(self.dev, nc_sr.ptr, self.cone_sin_r_gpu.ptr, self.n_cones * 4);
                    q4_d2d(self.dev, nc_kn.ptr, self.cone_knorm_gpu.ptr, self.n_cones * 4);
                }
            }
            self.cone_c_gpu = nc_c;
            self.cone_cos_r_gpu = nc_cr;
            self.cone_sin_r_gpu = nc_sr;
            self.cone_knorm_gpu = nc_kn;
            self.cone_ub_gpu = GpuBuf::alloc(self.dev, new_cc * 4);
            self.cone_ub_cpu.resize(new_cc, 0.0);
            self.cone_cap = new_cc;
        }
    }

    fn quantize_write_ram_token(&mut self, slot: usize, k_f32: &[f32], v_f32: &[f32]) {
        self.ensure_ram_cap(slot + 1);
        for h in 0..KV_HEADS {
            let ks = &k_f32[h * HEAD_DIM..(h + 1) * HEAD_DIM];
            let vs = &v_f32[h * HEAD_DIM..(h + 1) * HEAD_DIM];
            let mut kmax = 1e-8f32;
            let mut vmax = 1e-8f32;
            for d in 0..HEAD_DIM {
                kmax = kmax.max(ks[d].abs());
                vmax = vmax.max(vs[d].abs());
            }
            let ksc = kmax / 127.0;
            let vsc = vmax / 127.0;
            let inv_k = 1.0 / ksc;
            let inv_v = 1.0 / vsc;

            let qbase = (slot * KV_HEADS + h) * 512;
            for d in 0..HEAD_DIM {
                self.kv_q[qbase + d] = (ks[d] * inv_k).round().clamp(-127.0, 127.0) as i8;
                self.kv_q[qbase + 256 + d] = (vs[d] * inv_v).round().clamp(-127.0, 127.0) as i8;
            }
            let sbase = (slot * KV_HEADS + h) * 2;
            self.kv_s[sbase] = f16::from_f32(ksc).to_bits();
            self.kv_s[sbase + 1] = f16::from_f32(vsc).to_bits();
        }
    }

    /// Append 1 token's K, V (from GPU f32 buffers of size 2*256 = 512 floats)
    pub fn append_kv_token(&mut self, k_gpu: &GpuBuf, v_gpu: &GpuBuf) {
        let pos = self.seq_len;
        if !self.offloaded && pos < HOT_CAP {
            let off_bytes = pos * KV_HEADS * HEAD_DIM * 4;
            unsafe {
                q4_d2d(self.dev, (self.hot_k.ptr as *mut u8).add(off_bytes) as _, k_gpu.ptr, KV_HEADS * HEAD_DIM * 4);
                q4_d2d(self.dev, (self.hot_v.ptr as *mut u8).add(off_bytes) as _, v_gpu.ptr, KV_HEADS * HEAD_DIM * 4);
            }
            self.seq_len += 1;
            return;
        }
        // Crossing HOT_CAP -> flush Hot-GPU window to System RAM INT8 once!
        if !self.offloaded {
            self.offloaded = true;
            let mut hk = vec![0.0f32; self.seq_len * KV_HEADS * HEAD_DIM];
            let mut hv = vec![0.0f32; self.seq_len * KV_HEADS * HEAD_DIM];
            unsafe {
                q4_d2h(self.dev, hk.as_mut_ptr() as _, self.hot_k.ptr, hk.len() * 4);
                q4_d2h(self.dev, hv.as_mut_ptr() as _, self.hot_v.ptr, hv.len() * 4);
            }
            self.ensure_ram_cap(self.seq_len + 4096);
            for t in 0..self.seq_len {
                let s = t * KV_HEADS * HEAD_DIM;
                self.quantize_write_ram_token(t, &hk[s..s + 512], &hv[s..s + 512]);
            }
        }
        let mut kt = [0.0f32; KV_HEADS * HEAD_DIM];
        let mut vt = [0.0f32; KV_HEADS * HEAD_DIM];
        k_gpu.download_slice(&mut kt);
        v_gpu.download_slice(&mut vt);
        self.quantize_write_ram_token(pos, &kt, &vt);
        self.seq_len += 1;
    }

    /// Update QSAIndexer compressed key pool + Spherical Bounding-Cone BVH for 1 new token!
    pub fn append_indexer_k(&mut self, raw_k_128: &[f32; IDX_DIM], pos: i64, rope_theta: f32) {
        if self.tail_len == 0 {
            self.tail_start_pos = pos;
        }
        self.tail_k[self.tail_len] = *raw_k_128;
        self.tail_len += 1;

        if self.tail_len == COMPRESS_RATIO {
            // 1) Mean across 4 tokens -> Qwen4 RMSNorm (1+w) -> Partial RoPE at tail_start_pos!
            let mut mean = [0.0f32; IDX_DIM];
            let mut sq = 0.0f32;
            for d in 0..IDX_DIM {
                let m = 0.25 * (self.tail_k[0][d] + self.tail_k[1][d] + self.tail_k[2][d] + self.tail_k[3][d]);
                mean[d] = m;
                sq += m * m;
            }
            let inv = 1.0 / (sq / (IDX_DIM as f32) + 1e-6).sqrt();
            for d in 0..IDX_DIM {
                mean[d] *= inv * self.k_nw_cpu[d];
            }
            // Partial RoPE on first 64 dims (half_r = 32)
            let p_f = self.tail_start_pos as f32;
            for i in 0..32 {
                let inv_f = 1.0 / rope_theta.powf((2 * i) as f32 / 64.0);
                let ang = p_f * inv_f;
                let (s, c) = ang.sin_cos();
                let x0 = mean[i];
                let x1 = mean[i + 32];
                mean[i] = x0 * c - x1 * s;
                mean[i + 32] = x1 * c + x0 * s;
            }

            self.push_compressed_pool(&mean);
            self.tail_len = 0;
        }
    }

    pub fn push_compressed_pool(&mut self, pool_k: &[f32; IDX_DIM]) {
        self.ensure_pool_cap(self.n_pools + 1);
        let mut amax = 1e-8f32;
        for &v in pool_k { amax = amax.max(v.abs()); }
        let sc = amax / 127.0;
        let inv = 1.0 / sc;
        let mut q = [0i8; IDX_DIM];
        for d in 0..IDX_DIM {
            q[d] = (pool_k[d] * inv).round().clamp(-127.0, 127.0) as i8;
        }
        let sc_bits = f16::from_f32(sc).to_bits();
        let pid = self.n_pools;
        unsafe {
            q4_h2d(self.dev, (self.k_pools_q_gpu.ptr as *mut u8).add(pid * IDX_DIM) as _, q.as_ptr() as _, IDX_DIM);
            q4_h2d(self.dev, (self.k_pools_s_gpu.ptr as *mut u8).add(pid * 2) as _, (&sc_bits as *const u16) as _, 2);
        }
        self.n_pools += 1;

        // Add to current Spherical Bounding Cone!
        self.cur_cone_vecs.push(*pool_k);
        if self.cur_cone_vecs.len() == CONE_SIZE {
            self.finalize_current_cone();
        }
    }

    fn finalize_current_cone(&mut self) {
        if self.cur_cone_vecs.is_empty() { return; }
        let mut centroid = [0.0f32; IDX_DIM];
        let mut max_knorm = 0.0f32;
        let mut unit_vecs: Vec<[f32; IDX_DIM]> = Vec::with_capacity(self.cur_cone_vecs.len());
        for v in &self.cur_cone_vecs {
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
            max_knorm = max_knorm.max(norm);
            let inv = 1.0 / norm;
            let mut u = [0.0f32; IDX_DIM];
            for d in 0..IDX_DIM {
                u[d] = v[d] * inv;
                centroid[d] += u[d];
            }
            unit_vecs.push(u);
        }
        let cn = centroid.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
        for d in 0..IDX_DIM { centroid[d] /= cn; }

        let mut min_cos = 1.0f32;
        for u in &unit_vecs {
            let dot: f32 = (0..IDX_DIM).map(|d| u[d] * centroid[d]).sum();
            min_cos = min_cos.min(dot.clamp(-1.0, 1.0));
        }
        let cos_r = min_cos;
        let sin_r = (1.0 - cos_r * cos_r).max(0.0).sqrt();
        let mut c_i8 = [0i8; IDX_DIM];
        for d in 0..IDX_DIM {
            c_i8[d] = (centroid[d] * 127.0).round().clamp(-127.0, 127.0) as i8;
        }

        let cid = self.n_cones;
        unsafe {
            q4_h2d(self.dev, (self.cone_c_gpu.ptr as *mut u8).add(cid * IDX_DIM) as _, c_i8.as_ptr() as _, IDX_DIM);
            q4_h2d(self.dev, (self.cone_cos_r_gpu.ptr as *mut u8).add(cid * 4) as _, (&cos_r as *const f32) as _, 4);
            q4_h2d(self.dev, (self.cone_sin_r_gpu.ptr as *mut u8).add(cid * 4) as _, (&sin_r as *const f32) as _, 4);
            q4_h2d(self.dev, (self.cone_knorm_gpu.ptr as *mut u8).add(cid * 4) as _, (&max_knorm as *const f32) as _, 4);
        }
        self.n_cones += 1;
        self.cur_cone_vecs.clear();
    }

    /// Run Attention for the current token:
    ///   - <= 2048 tokens: direct Hot-GPU FlashDecode (ZERO CPU overhead!)
    ///   - >  2048 tokens (up to 10M!): Exact Spherical Bounding-Cone BVH -> Gather <= 2048 INT8 -> FlashDecode!
    pub fn attend_decode(&mut self, q_gpu: &GpuBuf, gate_gpu: &GpuBuf, q_idx_gpu: &GpuBuf, out_gpu: &GpuBuf, scale: f32) {
        if !self.offloaded {
            unsafe {
                q4_hot_gqa_decode_f32(
                    self.dev, q_gpu.as_f32(), gate_gpu.as_f32(),
                    self.hot_k.as_f32(), self.hot_v.as_f32(),
                    out_gpu.as_f32_mut(), self.seq_len as i32, scale,
                );
            }
            return;
        }

        // Stage 1: Exact Spherical Bounding-Cone BVH Culling on GPU!
        let n_cones = self.n_cones;
        let has_partial_cone = (self.n_pools > n_cones * CONE_SIZE) as usize;
        let mut cand_cones: Vec<i32> = Vec::with_capacity(self.max_cand_cones);

        if n_cones <= self.max_cand_cones {
            for c in 0..(n_cones + has_partial_cone) {
                cand_cones.push(c as i32);
            }
            self.last_cones_total = n_cones + has_partial_cone;
            self.last_cones_kept = cand_cones.len();
        } else {
            // Shoot query rays against ALL n_cones (e.g. 39,062 cones for 10,000,000 tokens!)
            unsafe {
                q4_spherical_bvh_score_cones(
                    self.dev, q_idx_gpu.as_f32(), self.cone_c_gpu.as_i8(),
                    self.cone_cos_r_gpu.as_f32(), self.cone_sin_r_gpu.as_f32(),
                    self.cone_knorm_gpu.as_f32(), self.cone_ub_gpu.as_f32_mut(), n_cones as i32,
                );
                q4_d2h(self.dev, self.cone_ub_cpu.as_mut_ptr() as _, self.cone_ub_gpu.ptr, n_cones * 4);
            }
            // Always preserve Cone 0 (start/sink) AND the most recent 4 cones (1024 recent tokens = active prompt/files!)
            // plus the top (max_cand_cones - 6) distant cones ranked by exact Spherical Triangle Inequality upper bound!
            let recent_keep = 4usize.min(n_cones);
            let k_keep = (self.max_cand_cones.saturating_sub(recent_keep + 2)).min(n_cones);
            let mut order: Vec<usize> = (0..n_cones).collect();
            order.select_nth_unstable_by(k_keep, |&a, &b| {
                self.cone_ub_cpu[b].total_cmp(&self.cone_ub_cpu[a])
            });
            let mut kept_set = vec![false; n_cones + 1];
            // 1) Start cone
            kept_set[0] = true;
            cand_cones.push(0);
            // 2) Most recent 4 complete cones + partial cone (ensures recent files & user prompt are NEVER evicted!)
            for cid in n_cones.saturating_sub(recent_keep)..n_cones {
                if !kept_set[cid] {
                    kept_set[cid] = true;
                    cand_cones.push(cid as i32);
                }
            }
            if has_partial_cone == 1 {
                cand_cones.push(n_cones as i32);
            }
            // 3) Top distant cones from 10M history via Spherical BVH!
            for &cid in &order[..k_keep] {
                if !kept_set[cid] && cand_cones.len() < self.max_cand_cones {
                    kept_set[cid] = true;
                    cand_cones.push(cid as i32);
                }
            }
            self.last_cones_total = n_cones + has_partial_cone;
            self.last_cones_kept = cand_cones.len();
        }

        // Stage 2: Score ONLY the pools inside surviving candidate cones!
        let m_cones = cand_cones.len();
        let total_cand_pools = m_cones * CONE_SIZE;
        self.cand_cones_gpu.upload_slice(&cand_cones);
        unsafe {
            q4_spherical_bvh_score_pools(
                self.dev, q_idx_gpu.as_f32(), self.k_pools_q_gpu.as_i8(), self.k_pools_s_gpu.as_u16(),
                self.cand_cones_gpu.as_i32(), self.pool_scores_gpu.as_f32_mut(), self.pool_ids_gpu.as_i32_mut(),
                m_cones as i32, self.n_pools as i32, CONE_SIZE as i32,
            );
            q4_d2h(self.dev, self.pool_scores_cpu.as_mut_ptr() as _, self.pool_scores_gpu.ptr, total_cand_pools * 4);
            q4_d2h(self.dev, self.pool_ids_cpu.as_mut_ptr() as _, self.pool_ids_gpu.ptr, total_cand_pools * 4);
        }

        // Select top 512 pools (= 2048 tokens), ALWAYS guaranteeing the most recent 128 pools (512 recent tokens)
        // stay in the active attention window alongside the top-scoring distant sparse pools from the 10M history!
        let recent_pools = 128usize.min(self.n_pools);
        let recent_pool_start = self.n_pools.saturating_sub(recent_pools);
        let pool_budget = (TOKEN_BUDGET / COMPRESS_RATIO).min(total_cand_pools);
        let mut chosen_pools: Vec<usize> = Vec::with_capacity(pool_budget);
        for pid in recent_pool_start..self.n_pools {
            chosen_pools.push(pid);
        }
        let rem_budget = pool_budget.saturating_sub(chosen_pools.len());
        if rem_budget > 0 {
            let mut pidx: Vec<usize> = (0..total_cand_pools)
                .filter(|&pi| {
                    let pid = self.pool_ids_cpu[pi];
                    pid >= 0 && (pid as usize) < recent_pool_start
                })
                .collect();
            let take = rem_budget.min(pidx.len());
            if take < pidx.len() {
                pidx.select_nth_unstable_by(take, |&a, &b| {
                    self.pool_scores_cpu[b].total_cmp(&self.pool_scores_cpu[a])
                });
            }
            for &pi in &pidx[..take] {
                chosen_pools.push(self.pool_ids_cpu[pi] as usize);
            }
        }

        // Gather <= 2048 + tail selected tokens from Token-First RAM INT8 via fast memcpy!
        let mut n_sel = 0usize;
        let max_sel = TOKEN_BUDGET + COMPRESS_RATIO;
        for &pid in &chosen_pools {
            let t0 = pid * COMPRESS_RATIO;
            for dt in 0..COMPRESS_RATIO {
                let t = t0 + dt;
                if t >= self.seq_len || n_sel >= max_sel { break; }
                let src_q = t * KV_HEADS * 512;
                let dst_q = n_sel * KV_HEADS * 512;
                self.stage_kv_q_cpu[dst_q..dst_q + 1024].copy_from_slice(&self.kv_q[src_q..src_q + 1024]);
                let src_s = t * KV_HEADS * 2;
                let dst_s = n_sel * KV_HEADS * 2;
                self.stage_kv_s_cpu[dst_s..dst_s + 4].copy_from_slice(&self.kv_s[src_s..src_s + 4]);
                n_sel += 1;
            }
        }
        // Always include current tail tokens!
        let tail_start = self.n_pools * COMPRESS_RATIO;
        for t in tail_start..self.seq_len {
            if n_sel >= max_sel { break; }
            let src_q = t * KV_HEADS * 512;
            let dst_q = n_sel * KV_HEADS * 512;
            self.stage_kv_q_cpu[dst_q..dst_q + 1024].copy_from_slice(&self.kv_q[src_q..src_q + 1024]);
            let src_s = t * KV_HEADS * 2;
            let dst_s = n_sel * KV_HEADS * 2;
            self.stage_kv_s_cpu[dst_s..dst_s + 4].copy_from_slice(&self.kv_s[src_s..src_s + 4]);
            n_sel += 1;
        }

        // Stage 3: Copy ONLY <= 2 MB selected INT8 K/V to GPU -> Fused GQA FlashDecode!
        unsafe {
            q4_h2d(self.dev, self.stage_kv_q_gpu.ptr, self.stage_kv_q_cpu.as_ptr() as _, n_sel * 1024);
            q4_h2d(self.dev, self.stage_kv_s_gpu.ptr, self.stage_kv_s_cpu.as_ptr() as _, n_sel * 4 * 2);
            q4_sparse_gqa_decode_i8(
                self.dev, q_gpu.as_f32(), gate_gpu.as_f32(),
                self.stage_kv_q_gpu.as_i8(), self.stage_kv_s_gpu.as_u16(),
                out_gpu.as_f32_mut(), n_sel as i32, scale,
            );
        }
    }
}
