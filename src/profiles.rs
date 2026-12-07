//! ViewPort-LM Profiles & Automatic GPU VRAM Discovery (Plug, Choose & Play!)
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
    // Exact id match
    if let Some(p) = profiles.iter().find(|p| p.id.to_lowercase() == q) {
        return Some(p.clone());
    }
    // Shorthand like "2gb", "3gb", "6gb", "8gb", "12gb", "16gb", "16gb-turbo", "32gb"
    let alias = if q == "32gb" || q == "dual" {
        "qwen4-35b-a3b-viewport-32gb-dual".to_string()
    } else if q == "16gb-turbo" || q == "z3" || q == "turbo" {
        "qwen4-35b-a3b-viewport-16gb-turbo".to_string()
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

pub fn recommend_profile_index(profiles: &[ViewPortProfile], gpus: &[DetectedGpu]) -> usize {
    if profiles.is_empty() || gpus.is_empty() { return 0; }
    let total_vram: f64 = gpus.iter().map(|g| g.total_gb).sum();
    let max_single: f64 = gpus.iter().map(|g| g.total_gb).fold(0.0, f64::max);
    // If >=2 GPUs with >=28 GiB total, recommend 32GB Dual FP16-Exact; else highest H6-AWQ profile fitting single GPU!
    if gpus.len() >= 2 && total_vram >= 28.0 {
        if let Some(idx) = profiles.iter().position(|p| p.id.contains("32gb-dual")) {
            return idx;
        }
    }
    let mut best = 0usize;
    for (i, p) in profiles.iter().enumerate() {
        if p.single_gpu && p.target_vram_gb <= max_single + 0.5 {
            best = i;
        }
    }
    best
}

pub fn profile_to_config(p: &ViewPortProfile, gpu_id: i32, no_os_cache_override: Option<bool>) -> Q4GeoConfig {
    let mut cfg = Q4GeoConfig::default();
    cfg.model_dir = PathBuf::from(&p.base_model_dir);
    cfg.gpu_id = gpu_id;
    cfg.single_gpu = p.single_gpu;
    cfg.ultra_2gb = p.ultra_2gb_core;
    cfg.global_bim_slots = p.bim_pool_slots;
    cfg.use_mt_kv = true;
    cfg.kv_ram_mb_total = p.kv_ram_mb;
    cfg.no_os_cache = no_os_cache_override.unwrap_or(p.no_os_cache_default);
    cfg.sidecar_dir = PathBuf::from(format!(r"e:\ViewPort-LM\kv_sidecar_{}", p.id));

    let wdir = PathBuf::from(&p.weight_dir);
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
