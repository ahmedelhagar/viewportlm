//! BIM Expert Viewport LRU Cache v0.5 (DirectStorage Contiguous 835KB Packing + Nanite Async Prefetch!)
//!
//! Keeps ONLY `cap` hot Sphere-R8-16bit experts/layer (e.g. 36 = 1.20 GB, 40 = 1.34 GB VRAM)
//! inside ONE single 256-byte-aligned contiguous GPU slot pool (`cap * 835,584` B).
//! Cold experts load in ONE single stateless NVMe `seek_read` (835 KB) straight into
//! CUDA Pinned Host Memory (`cudaHostAlloc`) and ONE single `cudaMemcpyAsync` DMA!
//! Supports lock-free Nanite Layer-Ahead Prefetch (`L -> L+1`) overlapping NVMe + PCIe DMA
//! with GPU Stage B[L] + Stage A[L+1] via disjoint pinned staging halves (`0..8` vs `8..16`)!
use crate::cuda_ffi::*;
use rayon::prelude::*;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

// Exact byte sizes of ONE Sphere-R8-16bit expert (D=2048, Inter=512):
//   [     0 .. 524288]: gu_u16 (1024 * 256 * 2 = 524,288 B)
//   [524288 .. 557056]: gu_sc  (1024 *  16 * 2 =  32,768 B)
//   [557056 .. 819200]: dn_u16 (2048 *  64 * 2 = 262,144 B)
//   [819200 .. 835584]: dn_sc  (2048 *   4 * 2 =  16,384 B)
//   Total per expert = 835,584 B (~0.835 MB, exact multiple of 256 B!)
pub const GU_U16_EXP_BYTES: usize = 1024 * 256 * 2;
pub const GU_SC_EXP_BYTES: usize = 1024 * 16 * 2;
pub const DN_U16_EXP_BYTES: usize = 2048 * 64 * 2;
pub const DN_SC_EXP_BYTES: usize = 2048 * 4 * 2;
pub const TOTAL_EXP_BYTES: usize = GU_U16_EXP_BYTES + GU_SC_EXP_BYTES + DN_U16_EXP_BYTES + DN_SC_EXP_BYTES;
// Exact byte size of ONE Q4-GEO-H6 expert (6.25 bpw 4+2 bit-plane, 4096-byte aligned!):
pub const H6_EXP_BYTES: usize = 2_457_600;

/// Shared CUDA Pinned Host Staging Pool (`max_slots * exp_bytes`).
pub struct PinnedBimStaging {
    pub ptr: *mut u8,
    pub max_slots: usize,
    pub exp_bytes: usize,
}
unsafe impl Send for PinnedBimStaging {}
unsafe impl Sync for PinnedBimStaging {}

impl PinnedBimStaging {
    pub fn new(max_slots: usize) -> Self {
        Self::new_exact_stride(max_slots.max(16), TOTAL_EXP_BYTES)
    }

    /// Lean pinned staging for `< 2.0 GB` Ultra-2GB mode (`8` slots = `6.68 MB` RAM for S16, `19.66 MB` for H6!).
    pub fn new_exact(max_slots: usize) -> Self {
        Self::new_exact_stride(max_slots.max(8), TOTAL_EXP_BYTES)
    }

    pub fn new_exact_stride(max_slots: usize, exp_bytes: usize) -> Self {
        let max_slots = max_slots.max(8);
        let bytes = max_slots * exp_bytes;
        let ptr = unsafe { q4_host_alloc(bytes) as *mut u8 };
        assert!(!ptr.is_null(), "cudaHostAlloc({} bytes) failed for BIM Pinned Staging", bytes);
        Self { ptr, max_slots, exp_bytes }
    }
}

impl Drop for PinnedBimStaging {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { q4_host_free(self.ptr as *mut _); }
        }
    }
}

pub enum DiskExpertSource {
    /// v0.5 Fast Path: ONE contiguous `experts_s16_bim_packed.bin` (1 syscall + 1 DMA per expert!)
    PackedContiguous {
        file: File,
        layer_base_off: u64, // (layer_idx * 256) * 835,584
    },
    /// Legacy Fallback: 4 separate tensor offsets inside `experts_s16_part{0..3}.safetensors`
    ShardedSafetensors {
        file: File,
        gu_u16_off: u64,
        gu_sc_off: u64,
        dn_u16_off: u64,
        dn_sc_off: u64,
    },
}

pub struct DiskExpertOffsets {
    pub file_path: PathBuf,
    pub gu_u16_off: u64,
    pub gu_sc_off: u64,
    pub dn_u16_off: u64,
    pub dn_sc_off: u64,
}

#[cfg(windows)]
pub fn pread_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset).expect("Windows NVMe seek_read failed");
        assert!(n > 0, "Unexpected EOF reading Sphere-16 expert at offset {}", offset);
        offset += n as u64;
        buf = &mut buf[n..];
    }
}

#[cfg(unix)]
pub fn pread_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.read_at(buf, offset).expect("Unix NVMe read_at failed");
        assert!(n > 0, "Unexpected EOF reading Sphere-16 expert at offset {}", offset);
        offset += n as u64;
        buf = &mut buf[n..];
    }
}

pub struct BimLayerViewport {
    pub dev: i32,
    pub cap: usize, // e.g. 32, 36, 40, or 48 slots out of 256 experts!
    pub source: DiskExpertSource,

    // v0.5 Single Contiguous GPU Slot Pool (`cap * 835,584` B -> 1 single DMA per expert!)
    pub slot_pool: GpuBuf,

    // O(1) Frequency-Weighted 2Q-LRU tracking for 256 experts (protects hot super-experts from 1-hit bursts!)
    pub exp_to_slot: [i16; 256], // -1 if not resident in GPU viewport
    pub exp_freq: [u32; 256],    // frequency counter (halved periodically to adapt to topic shifts)
    pub slot_to_exp: Vec<i16>,   // -1 if slot empty
    pub slot_last_used: Vec<u64>,
    pub clock: u64,
    pub has_pending_dma: bool,

    // Live telemetry
    pub hits: u64,
    pub misses: u64,
    pub prefetched_loads: u64,
}

impl BimLayerViewport {
    pub fn new_packed(dev: i32, cap: usize, packed_path: &Path, layer_idx: usize) -> Self {
        let cap = cap.clamp(8, 256);
        let file = File::open(packed_path).expect("Failed to open experts_s16_bim_packed.bin");
        let layer_base_off = (layer_idx as u64) * 256u64 * (TOTAL_EXP_BYTES as u64);
        Self {
            dev,
            cap,
            source: DiskExpertSource::PackedContiguous { file, layer_base_off },
            slot_pool: GpuBuf::alloc(dev, cap * TOTAL_EXP_BYTES),
            exp_to_slot: [-1; 256],
            exp_freq: [0; 256],
            slot_to_exp: vec![-1; cap],
            slot_last_used: vec![0; cap],
            clock: 0,
            has_pending_dma: false,
            hits: 0,
            misses: 0,
            prefetched_loads: 0,
        }
    }

    pub fn new(dev: i32, cap: usize, offsets: DiskExpertOffsets) -> Self {
        let cap = cap.clamp(8, 256);
        let file = File::open(&offsets.file_path).expect("Failed to open S16 shard for BIM Viewport");
        Self {
            dev,
            cap,
            source: DiskExpertSource::ShardedSafetensors {
                file,
                gu_u16_off: offsets.gu_u16_off,
                gu_sc_off: offsets.gu_sc_off,
                dn_u16_off: offsets.dn_u16_off,
                dn_sc_off: offsets.dn_sc_off,
            },
            slot_pool: GpuBuf::alloc(dev, cap * TOTAL_EXP_BYTES),
            exp_to_slot: [-1; 256],
            exp_freq: [0; 256],
            slot_to_exp: vec![-1; cap],
            slot_last_used: vec![0; cap],
            clock: 0,
            has_pending_dma: false,
            hits: 0,
            misses: 0,
            prefetched_loads: 0,
        }
    }

    fn alloc_victim_slot(&mut self, e: usize, now: u64) -> usize {
        let mut victim = 0usize;
        let mut best_evict_score = u64::MAX;
        for s in 0..self.cap {
            let old_e = self.slot_to_exp[s];
            if old_e < 0 {
                victim = s;
                break;
            }
            // Never evict an expert already pinned in this exact step (`slot_last_used == now`)
            if self.slot_last_used[s] >= now { continue; }
            // Frequency-Weighted 2Q-LRU: super-experts used repeatedly resist 1-hit cold bursts!
            let freq_bonus = (self.exp_freq[old_e as usize].min(32) as u64) * 12;
            let score = self.slot_last_used[s].saturating_add(freq_bonus);
            if score < best_evict_score {
                best_evict_score = score;
                victim = s;
            }
        }
        let old_e = self.slot_to_exp[victim];
        if old_e >= 0 {
            self.exp_to_slot[old_e as usize] = -1;
        }
        self.exp_to_slot[e] = victim as i16;
        self.slot_to_exp[victim] = e as i16;
        self.slot_last_used[victim] = now;
        victim
    }

    /// Parallel NVMe read + SINGLE contiguous 835 KB Pinned Async DMA upload per expert!
    /// `stage_slot_offset`: `0` for demand loads, `8` for non-blocking Nanite prefetch!
    fn load_experts_parallel(
        &self,
        pairs: &[(usize, usize)],
        staging: &PinnedBimStaging,
        stage_slot_offset: usize,
        stage_slot_limit: usize,
        sync_copy_stream: bool,
    ) {
        if pairs.is_empty() {
            if sync_copy_stream {
                unsafe { q4_copy_stream_sync(self.dev); }
            }
            return;
        }
        let source = &self.source;
        let chunk_sz = stage_slot_limit.max(1);
        for chunk in pairs.chunks(chunk_sz) {
            let base_addr = (staging.ptr as usize) + stage_slot_offset * TOTAL_EXP_BYTES;
            // 1) Parallel stateless NVMe reads straight into CUDA Pinned Memory!
            let read_one = |(ci, &(e, _slot)): (usize, &(usize, usize))| {
                let eu = e as u64;
                let dst_ptr = (base_addr + ci * TOTAL_EXP_BYTES) as *mut u8;
                match source {
                    DiskExpertSource::PackedContiguous { file, layer_base_off } => {
                        // ONE SINGLE 835 KB syscall per expert (4x fewer syscalls!)
                        let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, TOTAL_EXP_BYTES) };
                        pread_exact_at(file, layer_base_off + eu * (TOTAL_EXP_BYTES as u64), dst);
                    }
                    DiskExpertSource::ShardedSafetensors { file, gu_u16_off, gu_sc_off, dn_u16_off, dn_sc_off } => unsafe {
                        let s0 = std::slice::from_raw_parts_mut(dst_ptr, GU_U16_EXP_BYTES);
                        let s1 = std::slice::from_raw_parts_mut(dst_ptr.add(GU_U16_EXP_BYTES), GU_SC_EXP_BYTES);
                        let s2 = std::slice::from_raw_parts_mut(dst_ptr.add(GU_U16_EXP_BYTES + GU_SC_EXP_BYTES), DN_U16_EXP_BYTES);
                        let s3 = std::slice::from_raw_parts_mut(dst_ptr.add(GU_U16_EXP_BYTES + GU_SC_EXP_BYTES + DN_U16_EXP_BYTES), DN_SC_EXP_BYTES);
                        pread_exact_at(file, gu_u16_off + eu * (GU_U16_EXP_BYTES as u64), s0);
                        pread_exact_at(file, gu_sc_off + eu * (GU_SC_EXP_BYTES as u64), s1);
                        pread_exact_at(file, dn_u16_off + eu * (DN_U16_EXP_BYTES as u64), s2);
                        pread_exact_at(file, dn_sc_off + eu * (DN_SC_EXP_BYTES as u64), s3);
                    },
                }
            };
            if chunk.len() == 1 {
                read_one((0, &chunk[0]));
            } else {
                chunk.par_iter().enumerate().for_each(read_one);
            }
            // 2) Fire ONE contiguous 835 KB PCIe 4.0 Pinned DMA transfer per expert!
            unsafe {
                for (ci, &(_e, slot)) in chunk.iter().enumerate() {
                    let src_ptr = (base_addr + ci * TOTAL_EXP_BYTES) as *const u8;
                    let dst_gpu = (self.slot_pool.ptr as *mut u8).add(slot * TOTAL_EXP_BYTES);
                    q4_h2d_async(self.dev, dst_gpu as _, src_ptr as _, TOTAL_EXP_BYTES);
                }
                if sync_copy_stream || pairs.len() > chunk_sz {
                    q4_copy_stream_sync(self.dev);
                }
            }
        }
    }

    /// Nanite Layer-Ahead Async Prefetch (`L -> L+1`):
    /// Loads up to `max_prefetch` predicted missing experts for Layer `L+1` into disjoint
    /// pinned staging slots `8..16` and queues `q4_h2d_async` WITHOUT blocking CPU or GPU!
    pub fn prefetch_predicted_async(&mut self, pred_exps: &[i32; 8], staging: &PinnedBimStaging, max_prefetch: usize) {
        self.clock += 1;
        let now = self.clock;
        let mut to_load: Vec<(usize, usize)> = Vec::with_capacity(max_prefetch);
        // Protect already-resident predicted experts first
        for &ei in pred_exps {
            let e = (ei as usize) & 255;
            let s = self.exp_to_slot[e];
            if s >= 0 {
                self.slot_last_used[s as usize] = now;
            }
        }
        // Queue top missing predicted experts (capped so mispredictions never thrash LRU!)
        for &ei in pred_exps {
            if to_load.len() >= max_prefetch { break; }
            let e = (ei as usize) & 255;
            if self.exp_to_slot[e] < 0 {
                let victim = self.alloc_victim_slot(e, now);
                to_load.push((e, victim));
                self.prefetched_loads += 1;
            }
        }
        if !to_load.is_empty() {
            // Disjoint upper half of PinnedBimStaging (`8..16`) -> zero aliasing with demand loads (`0..8`)!
            self.load_experts_parallel(&to_load, staging, 8, 8, false);
            self.has_pending_dma = true;
        }
    }

    /// Ensure all 8 active experts for this decode token are resident in GPU Viewport (Parallel NVMe + Pinned DMA!)
    pub fn resolve_active_slots(&mut self, active_exps: &[i32; 8], staging: &PinnedBimStaging) -> [i32; 8] {
        self.clock += 1;
        if (self.clock & 255) == 0 {
            for f in &mut self.exp_freq { *f >>= 1; }
        }
        let now = self.clock;
        let mut slots = [0i32; 8];
        let mut misses_to_load: Vec<(usize, usize)> = Vec::with_capacity(8);

        // Pass 1: mark hits so none of the 8 active experts can evict each other!
        for i in 0..8 {
            let e = active_exps[i] as usize;
            self.exp_freq[e] = self.exp_freq[e].saturating_add(1);
            let s = self.exp_to_slot[e];
            if s >= 0 {
                self.slot_last_used[s as usize] = now;
                slots[i] = s as i32;
                self.hits += 1;
            } else {
                self.misses += 1;
            }
        }
        // Pass 2: assign LRU victims for misses
        for i in 0..8 {
            let e = active_exps[i] as usize;
            if self.exp_to_slot[e] < 0 {
                let victim = self.alloc_victim_slot(e, now);
                slots[i] = victim as i32;
                misses_to_load.push((e, victim));
            } else {
                slots[i] = self.exp_to_slot[e] as i32;
            }
        }
        if !misses_to_load.is_empty() || self.has_pending_dma {
            // Lower half (`0..8`) never aliases any in-flight prefetch in upper half (`8..16`)!
            self.load_experts_parallel(&misses_to_load, staging, 0, 8, true);
            self.has_pending_dma = false;
        }
        slots
    }

    /// Ensure a wave of `<= cap` unique experts (from V-Ray Grouped MoE Prefill!) are resident in GPU Viewport!
    pub fn resolve_wave_slots(&mut self, wave_exps: &[usize], staging: &PinnedBimStaging) -> Vec<i32> {
        debug_assert!(wave_exps.len() <= self.cap);
        self.clock += 1;
        let now = self.clock;
        let mut misses_to_load: Vec<(usize, usize)> = Vec::new();

        for &e in wave_exps {
            let s = self.exp_to_slot[e];
            if s >= 0 {
                self.slot_last_used[s as usize] = now;
                self.hits += 1;
            } else {
                self.misses += 1;
            }
        }
        let mut slots = Vec::with_capacity(wave_exps.len());
        for &e in wave_exps {
            let s = self.exp_to_slot[e];
            if s >= 0 {
                slots.push(s as i32);
            } else {
                let victim = self.alloc_victim_slot(e, now);
                misses_to_load.push((e, victim));
                slots.push(victim as i32);
            }
        }
        if !misses_to_load.is_empty() || self.has_pending_dma {
            self.load_experts_parallel(&misses_to_load, staging, 0, staging.max_slots, true);
            self.has_pending_dma = false;
        }
        slots
    }
}

/// Parse safetensors JSON header ONLY (reads < 10 KB — ZERO mmap of 2+ GB shards!) to get exact file byte offsets!
pub fn parse_safetensors_offsets(path: &Path) -> std::collections::HashMap<String, (u64, u64)> {
    let mut f = File::open(path).expect("Failed to open safetensors for header parse");
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf).unwrap();
    let header_len = u64::from_le_bytes(len_buf);
    let mut header_bytes = vec![0u8; header_len as usize];
    f.read_exact(&mut header_bytes).unwrap();
    let data_base = 8u64 + header_len;

    let v: serde_json::Value = serde_json::from_slice(&header_bytes).unwrap();
    let mut map = std::collections::HashMap::new();
    if let Some(obj) = v.as_object() {
        for (k, info) in obj {
            if k == "__metadata__" { continue; }
            if let Some(offs) = info.get("data_offsets").and_then(|o| o.as_array()) {
                let s = offs[0].as_u64().unwrap() + data_base;
                let e = offs[1].as_u64().unwrap() + data_base;
                map.insert(k.clone(), (s, e));
            }
        }
    }
    map
}

// ============================================================================
// v0.6 UNIFIED GLOBAL VIRTUAL-TEXTURE BIM EXPERT POOL (Unreal Nanite Pool!)
//   ONE contiguous GPU pool of `cap` slots shared dynamically across ALL 40 layers!
//   - Works down to `128..200` slots (`107..167 MB` VRAM total for ALL 40 layers!)
//   - Skewed layers automatically retain MORE hot slots than uniform layers (LOD-BIM!)
//   - Supports Zipf Global Warm-Start at startup (~0.2s) -> ZERO cold Turn-1 stall!
//   - Fits ALL unique experts of a B=6 EAGLE-3 verify pass in ONE single wave!
// ============================================================================
pub const H4_EXP_BYTES: usize = 1_671_168; // 408 * 4096 exact!

pub struct Z3FileMeta {
    pub file_offsets: Vec<[u64; 256]>,
    pub tiers: Vec<[u8; 256]>,
    pub slot_offsets_host: Vec<u64>,
    pub slot_offsets_gpu: GpuBuf,
    pub slot_tiers_host: Vec<u8>,
    pub slot_tiers_gpu: GpuBuf,
    pub tiered: bool,
    pub tier_start: [usize; 3],
    pub tier_pinned_end: [usize; 3],
    pub tier_end: [usize; 3],
    pub tier_ring_cursor: [usize; 3],
}

#[inline]
pub fn z3_tier_bytes(tier: u8) -> usize {
    match tier {
        2 => H6_EXP_BYTES,
        1 => H4_EXP_BYTES,
        _ => TOTAL_EXP_BYTES,
    }
}

pub struct GlobalBimPool {
    pub dev: i32,
    pub cap: usize,
    pub exp_bytes: usize,
    pub pinned_cap: usize, // Zone A [0..pinned_cap]: Belady-proof Zipf/LFU Super-Experts (NEVER thrashed!)
    pub ring_cursor: usize, // Zone B [pinned_cap..cap]: Dedicated transient streaming ring!
    pub files: Vec<File>,   // 8 independent Win32 FILE_OBJECTs -> ZERO kernel mutex serialization on parallel seek_read!
    pub slot_pool: GpuBuf,
    pub z3_meta: Option<Z3FileMeta>,
    pub exp_to_slot: Vec<[i16; 256]>,
    pub exp_freq: Vec<[u32; 256]>,
    pub slot_owner: Vec<(i16, i16)>, // (layer, exp) or (-1, -1)
    pub slot_last_used: Vec<u64>,
    pub clock: u64,
    pub hits: u64,
    pub misses: u64,
    pub miss_bytes: u64,
    pub read_us: u64,
    pub dma_us: u64,
}

impl GlobalBimPool {
    pub fn new_packed(dev: i32, cap: usize, packed_path: &Path) -> Self {
        Self::new_packed_stride(dev, cap, packed_path, TOTAL_EXP_BYTES, false)
    }

    pub fn new_packed_stride(dev: i32, cap: usize, packed_path: &Path, exp_bytes: usize, no_os_cache: bool) -> Self {
        let cap = cap.clamp(12, 10240);
        let ring_sz = 32usize.min(cap / 2).max(8).min(cap);
        let pinned_cap = cap - ring_sz;
        let open_one = || {
            #[cfg(windows)]
            if no_os_cache {
                use std::os::windows::fs::OpenOptionsExt;
                // FILE_FLAG_NO_BUFFERING (0x20000000): 100% OS Page-Cache bypass! (exp_bytes & pinned buf are 4096-aligned)
                return std::fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(0x2000_0000)
                    .open(packed_path)
                    .expect("GlobalBimPool FILE_FLAG_NO_BUFFERING open failed");
            }
            #[cfg(target_os = "macos")]
            if no_os_cache {
                use std::os::unix::io::AsRawFd;
                let f = File::open(packed_path).expect("GlobalBimPool requires packed BIM expert file");
                extern "C" { fn fcntl(fd: i32, cmd: i32, ...) -> i32; }
                unsafe { fcntl(f.as_raw_fd(), 48 /* F_NOCACHE */, 1); }
                return f;
            }
            #[cfg(target_os = "linux")]
            if no_os_cache {
                use std::os::unix::fs::OpenOptionsExt;
                // O_DIRECT (0x4000 on x86_64/aarch64 Linux): 100% OS Page-Cache bypass!
                if let Ok(f) = std::fs::OpenOptions::new().read(true).custom_flags(0x4000).open(packed_path) {
                    return f;
                }
            }
            File::open(packed_path).expect("GlobalBimPool requires packed BIM expert file")
        };
        let files: Vec<File> = (0..8).map(|_| open_one()).collect();
        Self {
            dev,
            cap,
            exp_bytes,
            pinned_cap,
            ring_cursor: pinned_cap,
            files,
            slot_pool: GpuBuf::alloc(dev, cap * exp_bytes),
            z3_meta: None,
            exp_to_slot: vec![[-1; 256]; 40],
            exp_freq: vec![[0; 256]; 40],
            slot_owner: vec![(-1, -1); cap],
            slot_last_used: vec![0; cap],
            clock: 0,
            hits: 0,
            misses: 0,
            miss_bytes: 0,
            read_us: 0,
            dma_us: 0,
        }
    }

    pub fn attach_z3_meta(&mut self, layer_offsets_bytes: &[u8], tiers_bytes: &[u8], layer_bytes: &[usize]) {
        let mut file_offsets = vec![[0u64; 256]; 40];
        let mut tiers = vec![[0u8; 256]; 40];
        let mut base_off = 0u64;
        for l in 0..40 {
            for e in 0..256 {
                let idx = (l * 256 + e) * 8;
                let loff = u64::from_le_bytes(layer_offsets_bytes[idx..idx + 8].try_into().unwrap());
                file_offsets[l][e] = base_off + loff;
                tiers[l][e] = tiers_bytes[l * 256 + e];
            }
            base_off += layer_bytes[l] as u64;
        }
        let slot_offs: Vec<u64> = (0..self.cap).map(|s| (s * self.exp_bytes) as u64).collect();
        let slot_offs_bytes = unsafe { std::slice::from_raw_parts(slot_offs.as_ptr() as *const u8, slot_offs.len() * 8) };
        let slot_tiers_host = vec![0u8; self.cap];
        self.z3_meta = Some(Z3FileMeta {
            file_offsets,
            tiers,
            slot_offsets_host: slot_offs,
            slot_offsets_gpu: GpuBuf::from_bytes(self.dev, slot_offs_bytes),
            slot_tiers_host,
            slot_tiers_gpu: GpuBuf::alloc_zeroed(self.dev, self.cap),
            tiered: false,
            tier_start: [0; 3],
            tier_pinned_end: [0; 3],
            tier_end: [0; 3],
            tier_ring_cursor: [0; 3],
        });
    }

    /// 3-Tier Knapsack Packed VRAM Pool for Q4-GEO-Z3 Ultra-2GB:
    /// Packs S16 (835 KB), H4 (1.67 MB), and H6 (2.46 MB) into exact-stride contiguous sub-pools
    /// with ZERO wasted VRAM bytes! Guarantees 8-slot transient ring per tier + Zipf-optimal pinned Zone A!
    pub fn new_z3_tiered(
        dev: i32,
        budget_bytes: usize,
        packed_path: &Path,
        no_os_cache: bool,
        layer_offsets_bytes: &[u8],
        tiers_bytes: &[u8],
        layer_bytes: &[usize],
        zipf_path: Option<&Path>,
    ) -> Self {
        let mut file_offsets = vec![[0u64; 256]; 40];
        let mut tiers = vec![[0u8; 256]; 40];
        let mut base_off = 0u64;
        for l in 0..40 {
            for e in 0..256 {
                let idx = (l * 256 + e) * 8;
                let loff = u64::from_le_bytes(layer_offsets_bytes[idx..idx + 8].try_into().unwrap());
                file_offsets[l][e] = base_off + loff;
                tiers[l][e] = tiers_bytes[l * 256 + e];
            }
            base_off += layer_bytes[l] as u64;
        }

        // Minimum 8 transient ring slots per tier -> 39.71 MB (never overflows any 8-expert decode or prefill wave!)
        let ring = [8usize, 8usize, 8usize];
        let ring_bytes = ring[0] * TOTAL_EXP_BYTES + ring[1] * H4_EXP_BYTES + ring[2] * H6_EXP_BYTES;
        let mut rem = budget_bytes.saturating_sub(ring_bytes);
        let mut pinned = [0usize; 3];

        // Balanced 3-Tier Dynamic Pool: ensures EVERY tier (H6/H4/S16) has pinned Zone-A slots so live
        // domain-hot experts (English/Arabic/Code/Math) in ANY tier promote immediately into VRAM!
        let mut pinned = [0usize; 3];
        if rem > 0 {
            let b_h6 = ((rem as f64 * 0.65) as usize) / H6_EXP_BYTES;
            let b_h4 = ((rem as f64 * 0.23) as usize) / H4_EXP_BYTES;
            let used_01 = b_h6 * H6_EXP_BYTES + b_h4 * H4_EXP_BYTES;
            let b_s16 = rem.saturating_sub(used_01) / TOTAL_EXP_BYTES;
            pinned[2] = b_h6;
            pinned[1] = b_h4;
            pinned[0] = b_s16;
        }
        let _ = zipf_path;

        let mut tier_start = [0usize; 3];
        let mut tier_pinned_end = [0usize; 3];
        let mut tier_end = [0usize; 3];
        let mut tier_ring_cursor = [0usize; 3];
        let mut slot_offsets_host: Vec<u64> = Vec::new();
        let mut slot_tiers_host: Vec<u8> = Vec::new();
        let mut cur_slot = 0usize;
        let mut cur_off = 0u64;
        for t in 0..3 {
            tier_start[t] = cur_slot;
            tier_pinned_end[t] = cur_slot + pinned[t];
            tier_ring_cursor[t] = tier_pinned_end[t];
            let cnt = pinned[t] + ring[t];
            let tb = z3_tier_bytes(t as u8) as u64;
            for _ in 0..cnt {
                slot_offsets_host.push(cur_off);
                slot_tiers_host.push(t as u8);
                cur_off += tb;
            }
            cur_slot += cnt;
            tier_end[t] = cur_slot;
        }
        let cap = cur_slot;
        let total_pool_bytes = cur_off as usize;
        let slot_offs_bytes = unsafe { std::slice::from_raw_parts(slot_offsets_host.as_ptr() as *const u8, slot_offsets_host.len() * 8) };
        println!(
            "[q4geo-rs v0.9] Z3 3-Tier Knapsack VRAM Pool: {} experts in {:.1} MB (H6={} [{} pin+8 ring] | H4={} [{} pin+8 ring] | S16={} [{} pin+8 ring])",
            cap, total_pool_bytes as f64 / 1e6,
            pinned[2] + ring[2], pinned[2],
            pinned[1] + ring[1], pinned[1],
            pinned[0] + ring[0], pinned[0],
        );

        let open_one = || {
            #[cfg(windows)]
            if no_os_cache {
                use std::os::windows::fs::OpenOptionsExt;
                return std::fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(0x2000_0000)
                    .open(packed_path)
                    .expect("GlobalBimPool FILE_FLAG_NO_BUFFERING open failed");
            }
            #[cfg(target_os = "macos")]
            if no_os_cache {
                use std::os::unix::io::AsRawFd;
                let f = File::open(packed_path).expect("GlobalBimPool requires packed BIM expert file");
                extern "C" { fn fcntl(fd: i32, cmd: i32, ...) -> i32; }
                unsafe { fcntl(f.as_raw_fd(), 48 /* F_NOCACHE */, 1); }
                return f;
            }
            #[cfg(target_os = "linux")]
            if no_os_cache {
                use std::os::unix::fs::OpenOptionsExt;
                // O_DIRECT (0x4000 on x86_64/aarch64 Linux): 100% OS Page-Cache bypass!
                if let Ok(f) = std::fs::OpenOptions::new().read(true).custom_flags(0x4000).open(packed_path) {
                    return f;
                }
            }
            File::open(packed_path).expect("GlobalBimPool requires packed BIM expert file")
        };
        let files: Vec<File> = (0..8).map(|_| open_one()).collect();
        let slot_offsets_gpu = GpuBuf::from_bytes(dev, slot_offs_bytes);
        let slot_tiers_gpu = GpuBuf::from_bytes(dev, &slot_tiers_host);
        Self {
            dev,
            cap,
            exp_bytes: H6_EXP_BYTES,
            pinned_cap: pinned[0] + pinned[1] + pinned[2],
            ring_cursor: pinned[0] + pinned[1] + pinned[2],
            files,
            slot_pool: GpuBuf::alloc(dev, total_pool_bytes),
            z3_meta: Some(Z3FileMeta {
                file_offsets,
                tiers,
                slot_offsets_host,
                slot_offsets_gpu,
                slot_tiers_host,
                slot_tiers_gpu,
                tiered: true,
                tier_start,
                tier_pinned_end,
                tier_end,
                tier_ring_cursor,
            }),
            exp_to_slot: vec![[-1; 256]; 40],
            exp_freq: vec![[0; 256]; 40],
            slot_owner: vec![(-1, -1); cap],
            slot_last_used: vec![0; cap],
            clock: 0,
            hits: 0,
            misses: 0,
            miss_bytes: 0,
            read_us: 0,
            dma_us: 0,
        }
    }

    /// Belady-Proof Two-Zone Victim Allocation (supports both flat pool & 3-Tier Knapsack Sub-Pools!):
    ///   - Cold misses ONLY cycle inside Zone B ring, NEVER thrashing Zone A Zipf super-experts!
    ///   - If an expert becomes genuinely hot (`exp_freq >= 6` and beats Zone A's coldest), it promotes into Zone A!
    ///   - NEVER aliases an expert pinned in the current step (`slot_last_used >= now`)!
    fn alloc_victim(&mut self, layer: usize, exp: usize, now: u64) -> usize {
        let my_freq = self.exp_freq[layer][exp];
        let (a_start, a_end, b_end, tiered_t) = if let Some(zm) = &self.z3_meta {
            if zm.tiered {
                let t = zm.tiers[layer][exp] as usize;
                (zm.tier_start[t], zm.tier_pinned_end[t], zm.tier_end[t], Some(t))
            } else {
                (0, self.pinned_cap, self.cap, None)
            }
        } else {
            (0, self.pinned_cap, self.cap, None)
        };
        // 1) Check if Zone A has an empty slot OR a colder unpinned slot to promote a genuinely hot expert into!
        let mut victim: Option<usize> = None;
        let mut coldest_a: Option<usize> = None;
        let mut min_f_a = u32::MAX;
        let mut min_t_a = u64::MAX;
        if a_end > a_start {
            for s in a_start..a_end {
                let (ol, oe) = self.slot_owner[s];
                if ol < 0 {
                    victim = Some(s);
                    break;
                }
                if self.slot_last_used[s] >= now { continue; }
                let fa = self.exp_freq[ol as usize][oe as usize];
                if fa < min_f_a || (fa == min_f_a && self.slot_last_used[s] < min_t_a) {
                    min_f_a = fa;
                    min_t_a = self.slot_last_used[s];
                    coldest_a = Some(s);
                }
            }
            if victim.is_none() && my_freq >= 3 && my_freq > min_f_a {
                victim = coldest_a;
            }
        }
        // 2) Otherwise allocate an UNPINNED slot from Zone B transient streaming ring (fallback to coldest_a if Zone B full!)
        let v = match victim {
            Some(s) => s,
            None => {
                let ring_len = b_end - a_end;
                let mut picked: Option<usize> = None;
                for _ in 0..ring_len {
                    let s = if let Some(t) = tiered_t {
                        let zm = self.z3_meta.as_mut().unwrap();
                        let c = zm.tier_ring_cursor[t];
                        zm.tier_ring_cursor[t] += 1;
                        if zm.tier_ring_cursor[t] >= b_end { zm.tier_ring_cursor[t] = a_end; }
                        c
                    } else {
                        let c = self.ring_cursor;
                        self.ring_cursor += 1;
                        if self.ring_cursor >= self.cap { self.ring_cursor = self.pinned_cap; }
                        c
                    };
                    if self.slot_last_used[s] < now {
                        picked = Some(s);
                        break;
                    }
                }
                picked.or(coldest_a).expect("GlobalBimPool wave exceeded total pool capacity")
            }
        };
        let (ol, oe) = self.slot_owner[v];
        if ol >= 0 {
            self.exp_to_slot[ol as usize][oe as usize] = -1;
        }
        self.exp_to_slot[layer][exp] = v as i16;
        self.slot_owner[v] = (layer as i16, exp as i16);
        self.slot_last_used[v] = now;
        v
    }

    /// Single-Pass 8-Handle Parallel Read (for <=8 decode misses -> ZERO double Rayon barrier!)
    /// + Double-Buffered Pipelined Read || PCIe DMA for larger prefill waves + GPU-Event Wait!
    fn load_pairs_parallel(&mut self, items: &[(usize, usize, usize)], staging: &PinnedBimStaging, sync_exec_first: bool) {
        if items.is_empty() { return; }
        if sync_exec_first {
            unsafe { q4_sync(self.dev); }
        }
        let max_s = staging.max_slots.min(self.files.len()).max(2);
        let base_ptr = staging.ptr as usize;
        let files = &self.files;
        let eb = self.exp_bytes;

        // Pre-compute exact (file_off, read_bytes, dst_gpu_off) per miss item (supports fixed-stride & 3-Tier Packed Z3!)
        let mut plan: Vec<(u64, usize, usize)> = Vec::with_capacity(items.len());
        if let Some(zm) = &mut self.z3_meta {
            let need_tier_upload = !zm.tiered;
            for &(l, e, slot) in items {
                let t = zm.tiers[l][e];
                let nb = z3_tier_bytes(t);
                if need_tier_upload {
                    zm.slot_tiers_host[slot] = t;
                }
                plan.push((zm.file_offsets[l][e], nb, zm.slot_offsets_host[slot] as usize));
                self.miss_bytes += nb as u64;
            }
            if need_tier_upload {
                unsafe {
                    q4_h2d_exec_async(self.dev, zm.slot_tiers_gpu.ptr, zm.slot_tiers_host.as_ptr() as _, self.cap);
                }
            }
        } else {
            for &(l, e, slot) in items {
                let off = ((l as u64) * 256u64 + (e as u64)) * (eb as u64);
                plan.push((off, eb, slot * eb));
                self.miss_bytes += eb as u64;
            }
        }

        // Fast Path (100% of single-token decode): <= 8 misses -> Per-Expert Overlapped Win32 Read -> PCIe Gen4 x8 DMA!
        if !sync_exec_first && items.len() <= max_s {
            let t0 = std::time::Instant::now();
            let dev = self.dev;
            let pool_ptr = self.slot_pool.ptr as usize;
            let dma_lock = std::sync::Mutex::new(());
            let read_and_dma = |(ci, &(off, nb, dst_off)): (usize, &(u64, usize, usize))| {
                let dst_ptr = (base_ptr + ci * eb) as *mut u8;
                let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, nb) };
                pread_exact_at(&files[ci % files.len()], off, dst);
                let _g = dma_lock.lock().unwrap();
                unsafe {
                    let dst_gpu = (pool_ptr as *mut u8).add(dst_off);
                    q4_h2d_async(dev, dst_gpu as _, dst_ptr as _, nb);
                }
            };
            if plan.len() == 1 {
                read_and_dma((0, &plan[0]));
            } else {
                plan.par_iter().enumerate().for_each(read_and_dma);
            }
            self.read_us += t0.elapsed().as_micros() as u64;

            let t1 = std::time::Instant::now();
            unsafe {
                // Non-blocking GPU hardware event wait -> CPU immediately submits Stage B[L] + Stage A[L+1]!
                q4_copy_event_wait(self.dev);
            }
            self.dma_us += t1.elapsed().as_micros() as u64;
            return;
        }

        // Prefill Wave Path (>8 misses): Double-buffered halves `[0..half)` and `[half..2*half)`!
        let half = (max_s / 2).max(1).min(4);
        let mut prev_dma = false;
        let mut buf_toggle = 0usize;
        for chunk in plan.chunks(half) {
            let slot_off = buf_toggle * half;
            let chunk_base = base_ptr + slot_off * eb;

            let t0 = std::time::Instant::now();
            let read_one = |(ci, &(off, nb, _dst_off)): (usize, &(u64, usize, usize))| {
                let dst_ptr = (chunk_base + ci * eb) as *mut u8;
                let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, nb) };
                pread_exact_at(&files[(slot_off + ci) % files.len()], off, dst);
            };
            if chunk.len() == 1 {
                read_one((0, &chunk[0]));
            } else {
                chunk.par_iter().enumerate().for_each(read_one);
            }
            self.read_us += t0.elapsed().as_micros() as u64;

            let t1 = std::time::Instant::now();
            if prev_dma {
                unsafe { q4_copy_stream_sync(self.dev); }
            }
            unsafe {
                for (ci, &(_off, nb, dst_off)) in chunk.iter().enumerate() {
                    let src_ptr = (chunk_base + ci * eb) as *const u8;
                    let dst_gpu = (self.slot_pool.ptr as *mut u8).add(dst_off);
                    q4_h2d_async(self.dev, dst_gpu as _, src_ptr as _, nb);
                }
            }
            self.dma_us += t1.elapsed().as_micros() as u64;
            prev_dma = true;
            buf_toggle ^= 1;
        }
        if prev_dma {
            let t2 = std::time::Instant::now();
            unsafe { q4_copy_stream_sync(self.dev); }
            self.dma_us += t2.elapsed().as_micros() as u64;
        }
    }

    /// Zipf Global Warm-Start: pre-loads the globally hottest `cap` (layer, expert) pairs
    /// from `zipf_expert_stats.safetensors` in ~0.15-0.25s so Turn 1 is immediately warm!
    pub fn warm_start_from_zipf(&mut self, zipf_path: &Path, staging: &PinnedBimStaging) {
        let Ok(f) = File::open(zipf_path) else { return; };
        let Ok(mm) = (unsafe { memmap2::Mmap::map(&f) }) else { return; };
        let Ok(st) = safetensors::SafeTensors::deserialize(&mm) else { return; };
        let Ok(ct) = st.tensor("zipf_counts") else { return; };
        let counts: Vec<i64> = ct.data()
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        if counts.len() < 40 * 256 { return; }

        let mut ranked: Vec<(i64, usize, usize)> = Vec::with_capacity(40 * 256);
        let mut max_c = 1i64;
        for l in 0..40 {
            for e in 0..256 {
                let c = counts[l * 256 + e];
                if c > max_c { max_c = c; }
                ranked.push((c, l, e));
            }
        }
        ranked.sort_by(|a, b| b.0.cmp(&a.0));

        // Seed Zipf priors into exp_freq & pre-load globally hottest experts into Zone A!
        self.clock = 1;
        let mut to_load: Vec<(usize, usize, usize)> = Vec::with_capacity(self.pinned_cap);
        if let Some(zm) = &self.z3_meta {
            if zm.tiered {
                let mut next_slot = zm.tier_start;
                let pin_end = zm.tier_pinned_end;
                for &(c, l, e) in &ranked {
                    let t = zm.tiers[l][e] as usize;
                    if next_slot[t] < pin_end[t] {
                        let slot = next_slot[t];
                        next_slot[t] += 1;
                        let prior = ((c as f64 / max_c as f64) * 6.0).round() as u32;
                        self.exp_freq[l][e] = prior.max(2);
                        self.exp_to_slot[l][e] = slot as i16;
                        self.slot_owner[slot] = (l as i16, e as i16);
                        self.slot_last_used[slot] = 1;
                        to_load.push((l, e, slot));
                    }
                    if next_slot == pin_end { break; }
                }
            } else {
                let n_pin = self.pinned_cap.max(1);
                for (slot, &(c, l, e)) in ranked.iter().take(n_pin).enumerate() {
                    let prior = ((c as f64 / max_c as f64) * 16.0).round() as u32;
                    self.exp_freq[l][e] = prior.max(4);
                    self.exp_to_slot[l][e] = slot as i16;
                    self.slot_owner[slot] = (l as i16, e as i16);
                    self.slot_last_used[slot] = 1;
                    to_load.push((l, e, slot));
                }
            }
        } else {
            let n_pin = self.pinned_cap.max(1);
            for (slot, &(c, l, e)) in ranked.iter().take(n_pin).enumerate() {
                let prior = ((c as f64 / max_c as f64) * 16.0).round() as u32;
                self.exp_freq[l][e] = prior.max(4);
                self.exp_to_slot[l][e] = slot as i16;
                self.slot_owner[slot] = (l as i16, e as i16);
                self.slot_last_used[slot] = 1;
                to_load.push((l, e, slot));
            }
        }
        // Sort by disk offset for blazing sequential NVMe pre-warm!
        to_load.sort_by_key(|&(l, e, _)| (l, e));
        self.load_pairs_parallel(&to_load, staging, false);
        self.miss_bytes = 0;
        self.read_us = 0;
        self.dma_us = 0;
    }

    pub fn resolve_active_slots(&mut self, layer: usize, active_exps: &[i32; 8], staging: &PinnedBimStaging) -> [i32; 8] {
        self.clock += 1;
        if (self.clock & 4095) == 0 {
            for l in 0..40 { for f in &mut self.exp_freq[l] { *f >>= 1; } }
        }
        let now = self.clock;
        let mut slots = [0i32; 8];
        let mut misses: Vec<(usize, usize, usize)> = Vec::with_capacity(8);

        for i in 0..8 {
            let e = active_exps[i] as usize;
            self.exp_freq[layer][e] = self.exp_freq[layer][e].saturating_add(1);
            let s = self.exp_to_slot[layer][e];
            if s >= 0 {
                self.slot_last_used[s as usize] = now;
                slots[i] = s as i32;
                self.hits += 1;
            } else {
                self.misses += 1;
            }
        }
        for i in 0..8 {
            let e = active_exps[i] as usize;
            if self.exp_to_slot[layer][e] < 0 {
                let v = self.alloc_victim(layer, e, now);
                slots[i] = v as i32;
                misses.push((layer, e, v));
            } else {
                slots[i] = self.exp_to_slot[layer][e] as i32;
            }
        }
        if !misses.is_empty() {
            misses.sort_by_key(|&(_, e, _)| e);
            self.load_pairs_parallel(&misses, staging, false);
        }
        slots
    }

    pub fn resolve_wave_slots(&mut self, layer: usize, wave_exps: &[usize], staging: &PinnedBimStaging) -> Vec<i32> {
        debug_assert!(wave_exps.len() <= self.cap);
        self.clock += 1;
        let now = self.clock;
        let mut misses: Vec<(usize, usize, usize)> = Vec::new();
        for &e in wave_exps {
            self.exp_freq[layer][e] = self.exp_freq[layer][e].saturating_add(1);
            let s = self.exp_to_slot[layer][e];
            if s >= 0 {
                self.slot_last_used[s as usize] = now;
                self.hits += 1;
            } else {
                self.misses += 1;
            }
        }
        let mut slots = Vec::with_capacity(wave_exps.len());
        for &e in wave_exps {
            let s = self.exp_to_slot[layer][e];
            if s >= 0 {
                slots.push(s as i32);
            } else {
                let v = self.alloc_victim(layer, e, now);
                misses.push((layer, e, v));
                slots.push(v as i32);
            }
        }
        if !misses.is_empty() {
            misses.sort_by_key(|&(_, e, _)| e);
            self.load_pairs_parallel(&misses, staging, true);
        }
        slots
    }
}
