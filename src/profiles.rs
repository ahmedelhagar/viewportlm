//! ViewPort-LM Profiles & Automatic GPU VRAM Discovery (Plug, Choose & Play across Windows, macOS M1-M5, and Linux!)
use crate::cuda_ffi::{q4_device_count, q4_device_vram_info};
use crate::model::Q4GeoConfig;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewPortProfile {
    pub id: String,
    pub display_name: String,
    pub target_vram_gb: f64,
    pub weight_pack: String, // "h6-awq" (FP16-class) or "z3" (Single-16GB Turbo)
    pub quality_tier: String,
    pub description: String,
    pub base_model_dir: String,
    pub weight_dir: String,
    pub ultra_2gb_core: bool,
    pub bim_pool_slots: Option<usize>,
    pub single_gpu: bool,
    pub kv_ram_mb: usize,
    pub no_os_cache_default: bool,
}

#[derive(Debug, Clone)]
pub struct DetectedGpu {
    pub id: i32,
    pub name: String,
    pub total_gb: f64,
    pub free_gb: f64,
}

pub fn detect_gpus() -> Vec<DetectedGpu> {
    let n = unsafe { q4_device_count() };
    let mut out = Vec::new();
    for dev in 0..n {
        let mut buf = [0u8; 256];
        let mut total: usize = 0;
        let mut free: usize = 0;
        let rc = unsafe { q4_device_vram_info(dev, buf.as_mut_ptr(), 256, &mut total, &mut free) };
        if rc == 0 {
            let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            let name = String::from_utf8_lossy(&buf[..end]).trim().to_string();
            out.push(DetectedGpu {
                id: dev,
                name,
                total_gb: total as f64 / (1024.0 * 1024.0 * 1024.0),
                free_gb: free as f64 / (1024.0 * 1024.0 * 1024.0),
            });
        }
    }
    out
}

pub fn find_profiles_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let c1 = dir.join("profiles");
            if c1.is_dir() { return c1; }
            if let Some(p) = dir.parent() {
                let c2 = p.join("profiles");
                if c2.is_dir() { return c2; }
                if let Some(pp) = p.parent() {
                    let c3 = pp.join("profiles");
                    if c3.is_dir() { return c3; }
                }
            }
        }
    }
    let cwd = PathBuf::from("profiles");
    if cwd.is_dir() { return cwd; }
    PathBuf::from(r"e:\ViewPort-LM\profiles")
}

pub fn load_all_profiles(dir: &Path) -> Vec<ViewPortProfile> {
    let mut list = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|s| s.to_str()) == Some("json") {
                if let Ok(txt) = std::fs::read_to_string(&p) {
                    if let Ok(prof) = serde_json::from_str::<ViewPortProfile>(&txt) {
                        list.push(prof);
                    }
                }
            }
        }
    }
    list.sort_by(|a, b| a.target_vram_gb.total_cmp(&b.target_vram_gb).then(a.id.cmp(&b.id)));
    list
}

pub fn resolve_profile(profiles: &[ViewPortProfile], query: &str) -> Option<ViewPortProfile> {
    let q = query.trim().to_lowercase();
    if let Some(p) = profiles.iter().find(|p| p.id.to_lowercase() == q) {
        return Some(p.clone());
    }
    let alias = if q == "32gb" || q == "dual" {
        "qwen4-35b-a3b-viewport-32gb-dual".to_string()
    } else if q == "16gb-turbo" || q == "z3" || q == "turbo" {
        "qwen4-35b-a3b-viewport-16gb-turbo".to_string()
    } else if q == "2gb-z3" {
        "qwen4-35b-a3b-viewport-2gb-z3".to_string()
    } else if q.ends_with("gb") {
        format!("qwen4-35b-a3b-viewport-{}-vram", q)
    } else {
        q.clone()
    };
    if let Some(p) = profiles.iter().find(|p| p.id.to_lowercase() == alias) {
        return Some(p.clone());
    }
    profiles.iter().find(|p| p.id.to_lowercase().contains(&q)).cloned()
}

fn user_home_dir() -> Option<PathBuf> {
    std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

pub fn resolve_portable_dir(raw: &str, subdir: &str) -> PathBuf {
    // 1) Explicit env override (`VIEWPORT_MODELS_DIR`)
    if let Ok(root) = std::env::var("VIEWPORT_MODELS_DIR") {
        let c = PathBuf::from(&root).join(subdir);
        if c.is_dir() { return c; }
    }
    // 2) Working-directory relative (Plug & Play next to repo or weights folder!)
    let rel_candidates = [
        PathBuf::from("models/viewportlm").join(subdir),
        PathBuf::from("models").join(subdir),
        PathBuf::from(subdir),
        PathBuf::from("../models/viewportlm").join(subdir),
        PathBuf::from("../models").join(subdir),
    ];
    for c in &rel_candidates {
        if c.is_dir() { return c.clone(); }
    }
    // 3) Executable-relative (works even when launched from Finder/Explorer or any cwd!)
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for base in [Some(dir), dir.parent(), dir.parent().and_then(|p| p.parent())] {
                if let Some(b) = base {
                    for sub in ["models/viewportlm", "models", ""] {
                        let c = if sub.is_empty() { b.join(subdir) } else { b.join(sub).join(subdir) };
                        if c.is_dir() { return c; }
                    }
                }
            }
        }
    }
    // 4) User home directory (`$HOME` on macOS/Linux, `%USERPROFILE%` on Windows)
    if let Some(home) = user_home_dir() {
        for rel in [
            "viewportlm/models",
            "models/viewportlm",
            "ViewPort-LM/models",
            "viewporttesting/models/viewportlm",
        ] {
            let c = home.join(rel).join(subdir);
            if c.is_dir() { return c; }
        }
    }
    // 5) Fallback to profile JSON's raw path (e.g. legacy Windows `e:\qwen4\models\...`)
    let p = PathBuf::from(raw);
    if p.is_dir() { return p; }
    PathBuf::from("models/viewportlm").join(subdir)
}

/// Optionally auto-discovers a packed Qwen3.5 INT8 drafter (`0.8B` preferred for monotonic speed!) if present on disk.
pub fn auto_find_draft_model() -> Option<PathBuf> {
    let filenames = [
        "Qwen3.5-0.8B/qwen35_08b_int8.safetensors",
        "Qwen3.5-0.8B/qwen35_0.8B_int8.safetensors",
        "draft/qwen35_08b_int8.safetensors",
        "qwen35_08b_int8.safetensors",
    ];
    let mut roots: Vec<PathBuf> = vec![
        PathBuf::from("models"),
        PathBuf::from("../models"),
    ];
    if let Ok(v) = std::env::var("VIEWPORT_MODELS_DIR") {
        let p = PathBuf::from(v);
        roots.push(p.clone());
        if let Some(parent) = p.parent() { roots.push(parent.to_path_buf()); }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            roots.push(dir.join("models"));
            if let Some(p) = dir.parent() { roots.push(p.join("models")); }
        }
    }
    if let Some(home) = user_home_dir() {
        roots.push(home.join("models"));
        roots.push(home.join("viewportlm/models"));
        roots.push(home.join("viewporttesting/models"));
    }
    for r in roots {
        for fnm in &filenames {
            let c = r.join(fnm);
            if c.is_file() { return Some(c); }
        }
    }
    None
}

fn profile_weights_present(p: &ViewPortProfile) -> bool {
    let sub = if p.weight_pack == "z3" { "z3-16gb" } else { "h6-awq" };
    let wdir = resolve_portable_dir(&p.weight_dir, sub);
    if p.weight_pack == "z3" {
        wdir.join("experts_z3_packed.bin").is_file()
    } else {
        wdir.join("experts_h6_packed.bin").is_file() || wdir.join("core_h6.safetensors").is_file()
    }
}

pub fn recommend_profile_index(profiles: &[ViewPortProfile], gpus: &[DetectedGpu]) -> usize {
    if profiles.is_empty() || gpus.is_empty() { return 0; }
    let total_vram: f64 = gpus.iter().map(|g| g.total_gb).sum();
    let max_single: f64 = gpus.iter().map(|g| g.total_gb).fold(0.0, f64::max);

    let has_z3 = profiles.iter().any(|p| p.weight_pack == "z3" && profile_weights_present(p));
    let has_h6 = profiles.iter().any(|p| p.weight_pack != "z3" && profile_weights_present(p));

    // 1) Dual-GPU >= 28 GiB with H6-AWQ weights -> 32GB Dual FP16-Exact (130 tok/s)!
    if gpus.len() >= 2 && total_vram >= 28.0 && (has_h6 || !has_z3) {
        if let Some(idx) = profiles.iter().position(|p| p.id.contains("32gb-dual")) {
            return idx;
        }
    }
    // 2) Single GPU >= 15.5 GiB (RTX 16GB+, H100, or Apple Silicon 24GB+ Unified) -> 16GB-Turbo Z3 (100-123+ tok/s 100% resident)!
    if max_single >= 15.5 && (has_z3 || !has_h6) {
        if let Some(idx) = profiles.iter().position(|p| p.id.contains("16gb-turbo")) {
            return idx;
        }
    }
    // 3) Otherwise pick highest single-GPU profile fitting available VRAM whose weights exist (or highest fitting overall)
    let mut best_present: Option<usize> = None;
    let mut best_any = 0usize;
    for (i, p) in profiles.iter().enumerate() {
        if p.single_gpu && p.target_vram_gb <= max_single + 0.5 {
            best_any = i;
            if profile_weights_present(p) {
                best_present = Some(i);
            }
        }
    }
    best_present.unwrap_or(best_any)
}

pub fn profile_to_config(p: &ViewPortProfile, gpu_id: i32, no_os_cache_override: Option<bool>) -> Q4GeoConfig {
    let mut cfg = Q4GeoConfig::default();
    cfg.model_dir = resolve_portable_dir(&p.base_model_dir, "base");
    cfg.gpu_id = gpu_id;
    cfg.single_gpu = p.single_gpu;
    cfg.ultra_2gb = p.ultra_2gb_core;
    cfg.global_bim_slots = p.bim_pool_slots;
    cfg.use_mt_kv = true;
    cfg.kv_ram_mb_total = p.kv_ram_mb;
    cfg.no_os_cache = no_os_cache_override.unwrap_or(p.no_os_cache_default);
    let win_root = PathBuf::from(r"e:\ViewPort-LM");
    cfg.sidecar_dir = if win_root.exists() {
        win_root.join(format!("kv_sidecar_{}", p.id))
    } else {
        std::env::temp_dir().join(format!("viewport_kv_sidecar_{}", p.id))
    };

    let pack_subdir = if p.weight_pack == "z3" { "z3-16gb" } else { "h6-awq" };
    let wdir = resolve_portable_dir(&p.weight_dir, pack_subdir);
    if p.weight_pack == "z3" {
        cfg.z3_dir = Some(wdir.clone());
    } else {
        cfg.h6_dir = Some(wdir.clone());
    }
    let zp = wdir.join("zipf_expert_stats.safetensors");
    if zp.exists() {
        cfg.zipf_path = Some(zp);
    }
    cfg
}
