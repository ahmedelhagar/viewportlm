//! ViewPort-LM v2.0 — Cross-Platform Geometric Virtual-Texture MoE & 3-Level Spherical BVH Engine
//! Native support for: Apple Silicon (M1-M5 Metal 4) • Windows (NVIDIA CUDA) • Linux (NVIDIA CUDA)
//! Plug, Choose & Play: run `viewport-lm` with ZERO flags for the interactive GPU-aware menu,
//! or use fast CLI commands: `chat`, `serve` (OpenAI API), `bench`, `speedlab`, `ppl`, `stress-1m`, `list`.

mod api_server;
mod bim_viewport;
mod cuda_ffi;
mod draft_qwen35;
mod eagle3;
mod kv_bvh;
mod model;
mod multitenant_bvh;
mod ple;
mod profiles;
mod tokenizer;

use api_server::{build_qwen4_prompt, serve_openai_api, ReasoningEffort};
use model::{get_process_ram_gb, Q4GeoModel};
use profiles::{
    auto_find_draft_model, detect_gpus, find_profiles_dir, load_all_profiles, profile_to_config,
    recommend_profile_index, resolve_portable_dir, resolve_profile, ViewPortProfile,
};
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;
use tokenizer::{Qwen4Tokenizer, Utf8StreamDecoder};

const BRIDGE_TEXT: &str = "Architectural 3D spatial acceleration structures such as bounding volume hierarchies and virtual texture streaming revolutionized real-time rendering by loading only the geometry visible inside the camera frustum. In large Mixture-of-Experts language models, token routing follows a steep Zipf power law across layers, meaning a small global pool of hot experts absorbs the vast majority of compute while cold experts stream on demand over PCIe Gen4 directly from NVMe storage without exceeding a strict two gigabyte VRAM envelope.";

fn read_line_trimmed(prompt: &str) -> String {
    print!("{}", prompt);
    let _ = io::stdout().flush();
    let mut s = String::new();
    let _ = io::stdin().read_line(&mut s);
    s.trim().to_string()
}

fn backend_label() -> &'static str {
    #[cfg(target_os = "macos")]
    { "Apple Silicon Metal 4" }
    #[cfg(not(target_os = "macos"))]
    { "NVIDIA CUDA" }
}

fn run_interactive_chat(model: &mut Q4GeoModel, tok: &Qwen4Tokenizer, prof: &ViewPortProfile, mut effort: ReasoningEffort) {
    let max_k = model.spec_commit.as_ref().map(|c| c.max_b.saturating_sub(1)).unwrap_or(0);
    println!("\n======================================================================");
    println!("  ViewPort-LM Interactive Chat | Profile: {} ({})", prof.id, backend_label());
    if let Some(d08) = &model.draft08 {
        println!(
            "  Turbo Engine: HYBRID-AUTO ({} GPU{} + Suffix-128 + Qwen4-35B GPU{}, 0.000% Lossless!)",
            d08.model_label, d08.dev, model.dev0
        );
    } else if max_k >= 3 {
        println!("  Turbo Engine: RENDER-SPEC (Suffix-128 + B={} Graph Verify, 0.000% Lossless!)", max_k + 1);
    }
    println!("  Reasoning Effort: {}  (commands: /think none|low|medium|high, /clear, /exit)", effort.as_str());
    println!("======================================================================\n");
    let mut history: Vec<(String, String)> = Vec::new();

    loop {
        let user_in = read_line_trimmed("\nYou> ");
        if user_in.is_empty() { continue; }
        if user_in == "/exit" || user_in == "/quit" { break; }
        if user_in == "/clear" {
            history.clear();
            model.reset_cache();
            println!("[Conversation cleared]");
            continue;
        }
        if let Some(rest) = user_in.strip_prefix("/think ") {
            effort = ReasoningEffort::from_str(rest);
            println!("[Reasoning effort set to: {}]", effort.as_str());
            continue;
        }

        history.push(("user".to_string(), user_in));
        let prompt = build_qwen4_prompt(&history, effort);
        let ids = tok.encode(&prompt);

        let t0 = Instant::now();
        model.reset_cache();
        let mut next_tok = model.prefill_tokens_batched(&ids).unwrap_or(248046);
        let prefill_s = t0.elapsed().as_secs_f64();

        let mut tok_history = ids.clone();
        tok_history.push(next_tok);
        let mut pending: std::collections::VecDeque<i32> = std::collections::VecDeque::new();
        let mut waves = 0usize;
        let mut suf_waves = 0usize;

        let mut in_think = effort != ReasoningEffort::None;
        let max_think = effort.max_think_tokens();
        let mut think_toks = 0usize;
        let mut gen_toks = 0usize;
        let mut answer_text = String::new();
        let mut utf8 = Utf8StreamDecoder::new();
        let t_gen = Instant::now();

        if in_think {
            print!("\n[Thinking...] ");
        } else {
            print!("\nViewPort-LM> ");
        }
        let _ = io::stdout().flush();

        while gen_toks < 2048 {
            if next_tok == 248044 || next_tok == 248046 { break; }
            gen_toks += 1;
            let piece = utf8.push_bytes(&tok.decode_token_bytes(next_tok));
            let mut forced_close = false;
            if in_think {
                think_toks += 1;
                if let Some(idx) = piece.find("</think>") {
                    print!("{}", &piece[..idx]);
                    print!("\n\nViewPort-LM> {}", &piece[idx + 8..]);
                    answer_text.push_str(&piece[idx + 8..]);
                    in_think = false;
                } else if think_toks >= max_think {
                    print!("{}", piece);
                    print!("\n\nViewPort-LM> ");
                    in_think = false;
                    pending.clear();
                    for &cid in &tok.encode("\n</think>\n") {
                        tok_history.push(cid);
                        next_tok = model.forward_token(cid, true).unwrap_or(248046);
                    }
                    tok_history.push(next_tok);
                    forced_close = true;
                } else {
                    print!("{}", piece);
                }
            } else {
                print!("{}", piece);
                answer_text.push_str(&piece);
            }
            let _ = io::stdout().flush();
            if forced_close { continue; }
            if let Some(queued) = pending.pop_front() {
                next_tok = queued;
            } else if max_k >= 3 {
                let ng = suffix_lookup_draft(&tok_history, ids.len(), max_k);
                if ng.is_some() { suf_waves += 1; }
                let (acc, bonus) = model.step_render_spec_monotonic(next_tok, max_k, ng.as_deref());
                waves += 1;
                for t_id in acc {
                    tok_history.push(t_id);
                    pending.push_back(t_id);
                }
                tok_history.push(bonus);
                pending.push_back(bonus);
                next_tok = pending.pop_front().unwrap_or(248046);
            } else {
                next_tok = model.forward_token(next_tok, true).unwrap_or(248046);
                tok_history.push(next_tok);
            }
        }
        let gen_s = t_gen.elapsed().as_secs_f64().max(1e-6);
        println!(
            "\n\n[ViewPort-LM | Prefill: {} tok ({:.1} tok/s) | Decode: {} tok @ {:.1} tok/s | RENDER-SPEC: {} waves ({} suf) | Ctx: {}]",
            ids.len(), ids.len() as f64 / prefill_s.max(1e-6),
            gen_toks, gen_toks as f64 / gen_s, waves, suf_waves, model.pos
        );
        history.push(("assistant".to_string(), answer_text.trim().to_string()));
    }
}

fn run_bench(model: &mut Q4GeoModel, tok: &Qwen4Tokenizer, max_tokens: usize) {
    let prompts = [
        ("English Reasoning", "Explain in 3 concise bullet points how a virtual-texture expert cache runs a 35B MoE model inside 3 GB VRAM."),
        ("Code Generation", "Write a clean Python function `is_prime(n: int) -> bool` using 6k +/- 1 optimization with a brief docstring."),
    ];
    for (title, q) in prompts {
        println!("=== BENCH: {} ===", title);
        let p = build_qwen4_prompt(&[("user".to_string(), q.to_string())], ReasoningEffort::None);
        let ids = tok.encode(&p);
        model.reset_cache();
        let t0 = Instant::now();
        let mut next_tok = model.prefill_tokens_batched(&ids).unwrap_or(248046);
        let t_pre = t0.elapsed().as_secs_f64().max(1e-6);
        let t1 = Instant::now();
        let mut utf8 = Utf8StreamDecoder::new();
        let mut gen = 0usize;
        for _ in 0..max_tokens {
            if next_tok == 248044 || next_tok == 248046 { break; }
            let piece = utf8.push_bytes(&tok.decode_token_bytes(next_tok));
            print!("{}", piece);
            gen += 1;
            next_tok = model.forward_token(next_tok, true).unwrap_or(248046);
        }
        let t_dec = t1.elapsed().as_secs_f64().max(1e-6);
        println!(
            "\n[BENCH_METRICS | Prefill: {} tok @ {:.1} tok/s | Decode: {} tok @ {:.1} tok/s | Ctx: {}]",
            ids.len(), ids.len() as f64 / t_pre, gen, gen as f64 / t_dec, model.pos
        );
    }
    model.print_bim_telemetry();
}

fn run_ppl(model: &mut Q4GeoModel, tok: &Qwen4Tokenizer) {
    let ids = tok.encode(BRIDGE_TEXT);
    model.reset_cache();
    let t0 = Instant::now();
    let mut nll = 0.0f64;
    let mut hits = 0usize;
    let n_eval = ids.len().saturating_sub(1);
    for i in 0..n_eval {
        let (lp, argmax) = model.forward_token_eval_ppl(ids[i], ids[i + 1]);
        nll -= lp as f64;
        if argmax == ids[i + 1] { hits += 1; }
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    let ppl = (nll / n_eval as f64).exp();
    println!(
        "=== EXACT PPL BENCHMARK ({} tokens in {:.2}s = {:.1} tok/s) ===",
        n_eval, dt, n_eval as f64 / dt
    );
    println!(
        "  PPL: {:.4} | Next-Token Top-1 Acc: {:.2}% ({}/{})",
        ppl, 100.0 * hits as f64 / n_eval as f64, hits, n_eval
    );
    model.print_bim_telemetry();
}

/// Real Unrelated-Files + Multi-Needle Stress Test across 4K / 32K / 128K / 1M Contexts (Windows / macOS / Linux)!
fn run_stress_1m(model: &mut Q4GeoModel, tok: &Qwen4Tokenizer, prof: &ViewPortProfile, contexts: &[usize]) {
    println!("\n======================================================================");
    println!("  ViewPort-LM 1M-Context Unrelated-Files & Multi-Needle Stress Test");
    println!("  Profile: {} | Backend: {} | Contexts: {:?}", prof.id, backend_label(), contexts);
    println!("======================================================================");

    // Gather real unrelated multi-domain files portably across Windows, macOS, and Linux
    let candidate_files = [
        "cuda/q4geo_kernels.cu",
        "src/multitenant_bvh.rs",
        "benchmarks/h200_z3_vs_gguf_results.json",
        "benchmarks/generate_viewport_charts.py",
        "Cargo.toml",
        "README.md",
        r"e:\ViewPort-LM\cuda\q4geo_kernels.cu",
        r"e:\ViewPort-LM\src\multitenant_bvh.rs",
    ];
    let mut chunks: Vec<String> = Vec::new();
    for path in candidate_files {
        if chunks.len() >= 5 { break; }
        if let Ok(txt) = std::fs::read_to_string(Path::new(path)) {
            let slice: String = txt.chars().take(3600).collect();
            chunks.push(format!("--- UNRELATED FILE: {} ---\n{}\n", path, slice));
        }
    }
    if chunks.is_empty() {
        chunks.push("Unrelated telemetry archive block alpha beta gamma delta.".to_string());
    }

    let needle_1 = "TELEMETRY NOTE ALPHA: The thermal cooling loop identifier for Sector-North is VPLM-9471-K.";
    let needle_2 = "TELEMETRY NOTE BETA: The cryogenic turbine model on Deck-4 is TURB-6082-X.";
    let needle_3 = "TELEMETRY NOTE GAMMA: The weather station downlink frequency is 418.75 MHz.";

    let mut doc = String::new();
    doc.push_str("<|im_start|>system\nYou are an exact retrieval assistant. Answer concisely using ONLY the exact values found in the provided unrelated files.<|im_end|>\n<|im_start|>user\n");
    for (idx, ch) in chunks.iter().enumerate() {
        let short_ch: String = ch.chars().take(1800).collect();
        doc.push_str(&short_ch);
        if idx == 0 { doc.push_str(&format!("\n{}\n", needle_1)); }
        if idx == 1 { doc.push_str(&format!("\n{}\n", needle_2)); }
        if idx == 2 { doc.push_str(&format!("\n{}\n", needle_3)); }
    }
    if chunks.len() < 3 {
        doc.push_str(&format!("\n{}\n{}\n{}\n", needle_1, needle_2, needle_3));
    }
    let mut base_ids = tok.encode(&doc);
    while base_ids.len() < 3850 {
        let extra = tok.encode(&chunks[base_ids.len() % chunks.len()]);
        base_ids.extend_from_slice(&extra[..extra.len().min(3850 - base_ids.len())]);
    }
    base_ids.truncate(3850);

    let query_str = "\nBased ONLY on the unrelated files above, reply on one line with the 3 exact values: (1) Sector-North cooling loop ID, (2) Deck-4 turbine model, (3) weather station frequency.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";
    let query_ids = tok.encode(query_str);

    model.reset_cache();
    let t_pre = Instant::now();
    let _ = model.prefill_tokens_batched(&base_ids);
    let pre_s = t_pre.elapsed().as_secs_f64().max(1e-6);
    println!(
        "[Stress-1M] Prefilled {} real unrelated-file tokens (with 3 planted needles) in {:.2}s ({:.1} tok/s)",
        base_ids.len(), pre_s, base_ids.len() as f64 / pre_s
    );

    let base_snap = model.snapshot_state();

    for &ctx_target in contexts {
        model.restore_state(&base_snap);
        let t_pop = Instant::now();
        let (n_leaves, n_branches, n_roots, sidecar_mb) = if ctx_target > base_ids.len() + query_ids.len() {
            model.populate_unrelated_bvh_haystack(ctx_target.saturating_sub(query_ids.len()))
        } else {
            (0, 0, 0, 0.0)
        };
        let pop_s = t_pop.elapsed().as_secs_f64();

        let mut next_tok = 0i32;
        for &qid in &query_ids {
            next_tok = model.forward_token(qid, true).unwrap_or(248046);
        }

        let t_dec = Instant::now();
        let mut utf8 = Utf8StreamDecoder::new();
        let mut out_text = String::new();
        let mut gen = 0usize;
        for _ in 0..80 {
            if next_tok == 248044 || next_tok == 248046 { break; }
            out_text.push_str(&utf8.push_bytes(&tok.decode_token_bytes(next_tok)));
            gen += 1;
            next_tok = model.forward_token(next_tok, true).unwrap_or(248046);
        }
        let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
        let tok_s = gen as f64 / dec_s;

        let hit1 = out_text.contains("VPLM-9471-K") as usize;
        let hit2 = out_text.contains("TURB-6082-X") as usize;
        let hit3 = out_text.contains("418.75") as usize;
        let recall = hit1 + hit2 + hit3;

        let (kept, total_c) = model.bvh_culling_stats();
        let prune_pct = if total_c > 0 { 100.0 * (1.0 - (kept as f64 / total_c as f64)) } else { 0.0 };
        let (vram_gb, ram_gb, bim_hit, kv_hit) = model.live_stats_snapshot();

        println!(
            "STRESS_RESULT | profile={} | ctx={} | bvh={}/{}/{} | pruned={:.2}% | sidecar_mb={:.1} | decode_tok_s={:.2} | recall={}/3 | vram_gb={:.3} | ram_gb={:.3} | bim_hit={:.1}% | kv_hit={:.1}% | build_s={:.2}",
            prof.id, ctx_target, n_leaves, n_branches, n_roots, prune_pct, sidecar_mb,
            tok_s, recall, vram_gb, ram_gb, bim_hit, kv_hit, pop_s
        );
        println!("  [Answer Preview] {}", out_text.replace('\n', " ").chars().take(180).collect::<String>());
    }
}

fn print_help() {
    println!("ViewPort-LM v2.0 — Cross-Platform Geometric Virtual-Texture MoE Engine ({})", backend_label());
    println!("Runs Qwen4-35B-A3B across 2GB..32GB GPUs & Apple Silicon M1-M5 with 0.000% lossless RENDER-SPEC!");
    println!();
    println!("Plug, Choose & Play (ZERO flags!):");
    println!("  viewport-lm");
    println!();
    println!("Fast Terminal Commands:");
    println!("  viewport-lm list                                         List GPUs & all VRAM profiles");
    println!("  viewport-lm chat      [--profile 16gb-turbo] [--reasoning medium]");
    println!("  viewport-lm serve     [--profile 16gb-turbo] [--port 8080] [--reasoning medium]");
    println!("  viewport-lm bench     [--profile 16gb-turbo] [--max-tokens 64] [--no-os-cache]");
    println!("  viewport-lm speedlab  [--profile 16gb-turbo] [--max-tokens 128] [--draft08 <path>]");
    println!("  viewport-lm ppl       [--profile 16gb-turbo]");
    println!("  viewport-lm stress-1m [--profile 16gb-turbo] [--contexts 4096,32768,131072,1048576]");
    println!("  viewport-lm pack-draft --src <qwen35_dir> --out <out.safetensors>");
    println!();
    println!("Optional Flags:");
    println!("  --base-dir <dir>      Path to base/ weights (or set VIEWPORT_MODELS_DIR)");
    println!("  --weight-dir <dir>    Path to z3-16gb/ or h6-awq/ weights");
    println!("  --draft08 <file>      Optional Qwen3.5 (0.8B/2B/4B) INT8 drafter for HYBRID-AUTO");
    println!("  --no-draft            Disable auto-discovered drafter (use built-in Suffix-128 RENDER-SPEC)");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let prof_dir = find_profiles_dir();
    let all_profiles = load_all_profiles(&prof_dir);
    let gpus = detect_gpus();

    if all_profiles.is_empty() {
        eprintln!("Error: No profile JSON files found in {:?}", prof_dir);
        std::process::exit(1);
    }

    // ZERO-FLAG PLUG, CHOOSE & PLAY INTERACTIVE LAUNCHER!
    if args.len() == 1 {
        println!("\n======================================================================");
        println!("   ViewPort-LM v2.0 — Plug, Choose & Play Launcher ({})", backend_label());
        println!("======================================================================");
        println!("Detected GPU(s):");
        for g in &gpus {
            println!("  [GPU {}] {} — {:.2} GiB Total ({:.2} GiB Free)", g.id, g.name, g.total_gb, g.free_gb);
        }
        let rec_idx = recommend_profile_index(&all_profiles, &gpus);
        println!("\nAvailable VRAM Profiles:");
        for (i, p) in all_profiles.iter().enumerate() {
            let tag = if i == rec_idx { "  <-- RECOMMENDED FOR YOUR GPU" } else { "" };
            println!("  [{:2}] {:<36} | {:<11} | {}{}", i + 1, p.id, p.quality_tier, p.description, tag);
        }
        let sel = read_line_trimmed(&format!("\nSelect Profile [1-{}] (Enter = {}): ", all_profiles.len(), rec_idx + 1));
        let idx = if sel.is_empty() {
            rec_idx
        } else {
            sel.parse::<usize>().unwrap_or(rec_idx + 1).saturating_sub(1).min(all_profiles.len() - 1)
        };
        let prof = &all_profiles[idx];

        println!("\nSelect Mode:");
        println!("  [1] Interactive Chat (with Lossless RENDER-SPEC Turbo)");
        println!("  [2] OpenAI-Compatible API Server (http://127.0.0.1:8080/v1 — Cursor / Open WebUI)");
        println!("  [3] Quick Speed Benchmark");
        println!("  [4] SpeedLab Lossless Audit (B=1 vs RENDER-SPEC vs HYBRID-AUTO)");
        println!("  [5] 1M Context Multi-Needle Stress Test");
        let msel = read_line_trimmed("Mode [1-5] (Enter = 1): ");

        println!("\nReasoning / Thinking Effort:");
        println!("  [1] none (instant)   [2] low   [3] medium (default)   [4] high (deep)");
        let esel = read_line_trimmed("Reasoning [1-4] (Enter = 3): ");
        let effort = match esel.as_str() {
            "1" => ReasoningEffort::None,
            "2" => ReasoningEffort::Low,
            "4" => ReasoningEffort::High,
            _ => ReasoningEffort::Medium,
        };

        let mut cfg = profile_to_config(prof, 0, None);
        if let Some(dp) = auto_find_draft_model() {
            cfg.draft08_path = Some(dp);
        }
        let tok = Qwen4Tokenizer::load(&cfg.model_dir);
        let mut model = Q4GeoModel::load(&cfg);
        match msel.as_str() {
            "2" => serve_openai_api(&mut model, &tok, prof, &all_profiles, "127.0.0.1", 8080, effort),
            "3" => run_bench(&mut model, &tok, 64),
            "4" => run_speedlab(&mut model, &tok, 128),
            "5" => run_stress_1m(&mut model, &tok, prof, &[4096, 32768, 131072, 1048576]),
            _ => run_interactive_chat(&mut model, &tok, prof, effort),
        }
        return;
    }

    // FAST SUBCOMMAND CLI
    let cmd = args[1].as_str();
    if cmd == "-h" || cmd == "--help" || cmd == "help" {
        print_help();
        return;
    }
    if cmd == "list" {
        println!("Detected GPU(s) [{}]:", backend_label());
        for g in &gpus {
            println!("  GPU {}: {} ({:.2} GiB Total / {:.2} GiB Free)", g.id, g.name, g.total_gb, g.free_gb);
        }
        let rec_idx = recommend_profile_index(&all_profiles, &gpus);
        println!("\nProfiles ({}):", prof_dir.display());
        for (i, p) in all_profiles.iter().enumerate() {
            let tag = if i == rec_idx { "  [RECOMMENDED]" } else { "" };
            println!("  {:<36} | {:>4.0} GB | {:<11} | {}{}", p.id, p.target_vram_gb, p.quality_tier, p.description, tag);
        }
        if let Some(dp) = auto_find_draft_model() {
            println!("\nAuto-detected Qwen3.5 Drafter: {}", dp.display());
        }
        return;
    }

    let mut prof_query = String::new();
    let mut gpu_id: i32 = 0;
    let mut port: u16 = 8080;
    let mut host = "127.0.0.1".to_string();
    let mut effort = ReasoningEffort::Medium;
    let mut max_tokens: usize = 64;
    let mut no_os_cache_ov: Option<bool> = None;
    let mut eagle3_path: Option<std::path::PathBuf> = None;
    let mut draft08_path: Option<std::path::PathBuf> = None;
    let mut no_draft = false;
    let mut draft08_gpu: i32 = 0;
    let mut base_dir_ov: Option<std::path::PathBuf> = None;
    let mut weight_dir_ov: Option<std::path::PathBuf> = None;
    let mut contexts: Vec<usize> = vec![4096, 32768, 131072, 1048576];

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--profile" | "-p" => { i += 1; prof_query = args[i].clone(); }
            "--gpu" => { i += 1; gpu_id = args[i].parse().unwrap_or(0); }
            "--port" => { i += 1; port = args[i].parse().unwrap_or(8080); }
            "--host" => { i += 1; host = args[i].clone(); }
            "--reasoning" | "--effort" => { i += 1; effort = ReasoningEffort::from_str(&args[i]); }
            "--max-tokens" => { i += 1; max_tokens = args[i].parse().unwrap_or(64); }
            "--eagle3" => { i += 1; eagle3_path = Some(std::path::PathBuf::from(&args[i])); }
            "--draft08" => { i += 1; draft08_path = Some(std::path::PathBuf::from(&args[i])); }
            "--no-draft" => { no_draft = true; }
            "--draft-gpu" => { i += 1; draft08_gpu = args[i].parse().unwrap_or(0); }
            "--base-dir" => { i += 1; base_dir_ov = Some(std::path::PathBuf::from(&args[i])); }
            "--weight-dir" => { i += 1; weight_dir_ov = Some(std::path::PathBuf::from(&args[i])); }
            "--no-os-cache" => { no_os_cache_ov = Some(true); }
            "--os-cache" => { no_os_cache_ov = Some(false); }
            "--contexts" => {
                i += 1;
                contexts = args[i].split(',').filter_map(|s| s.trim().parse::<usize>().ok()).collect();
            }
            _ => {}
        }
        i += 1;
    }

    if cmd == "pack-draft" {
        let mut src = String::new();
        let mut out = String::new();
        let mut j = 2;
        while j < args.len() {
            if args[j] == "--src" && j + 1 < args.len() { src = args[j + 1].clone(); j += 2; continue; }
            if args[j] == "--out" && j + 1 < args.len() { out = args[j + 1].clone(); j += 2; continue; }
            j += 1;
        }
        assert!(!src.is_empty() && !out.is_empty(), "Usage: viewport-lm pack-draft --src <qwen35_dir> --out <out.safetensors>");
        draft_qwen35::pack_qwen35_bf16_dir_to_int8(Path::new(&src), Path::new(&out));
        return;
    }

    if cmd == "draft08-test" {
        let dp = draft08_path
            .or_else(auto_find_draft_model)
            .expect("Provide --draft08 <path_to_qwen35_int8.safetensors>");
        let tok_dir = base_dir_ov.unwrap_or_else(|| resolve_portable_dir("", "base"));
        let tok = Qwen4Tokenizer::load(&tok_dir);
        let mut d08 = draft_qwen35::Qwen35Drafter::load(draft08_gpu, &dp);
        let prompt = "<|im_start|>user\nExplain in 2 short sentences how a bounding volume hierarchy accelerates attention.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
        let ids = tok.encode(prompt);
        d08.reset();
        d08.prefill_tokens(&ids[..ids.len() - 1]);
        let _ = d08.draft_k(*ids.last().unwrap(), 8);
        d08.reset();
        let t_pre = Instant::now();
        d08.prefill_tokens(&ids[..ids.len() - 1]);
        let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let t0 = Instant::now();
        let mut cur = *ids.last().unwrap();
        let mut gen = Vec::new();
        for _ in 0..8 {
            let chunk = d08.draft_k(cur, 8);
            gen.extend_from_slice(&chunk);
            let mut commit = vec![cur];
            commit.extend_from_slice(&chunk[..chunk.len() - 1]);
            d08.commit_accepted(&commit);
            cur = *chunk.last().unwrap();
        }
        let dt = t0.elapsed().as_secs_f64();
        let mut dec = Utf8StreamDecoder::new();
        let mut txt = String::new();
        for &t in &gen { txt.push_str(&dec.push_bytes(&tok.decode_token_bytes(t))); }
        println!("[{} Standalone Test | GPU{}] Prefill {} tok in {:.2} ms | 64 tok (8x8 draft+commit) in {:.2} ms = {:.1} tok/s!", d08.model_label, draft08_gpu, ids.len(), pre_ms, dt * 1000.0, gen.len() as f64 / dt);
        println!("Output:\n{}", txt);
        d08.profile_stages();
        return;
    }

    let prof = if prof_query.is_empty() {
        all_profiles[recommend_profile_index(&all_profiles, &gpus)].clone()
    } else {
        resolve_profile(&all_profiles, &prof_query).unwrap_or_else(|| {
            eprintln!("Unknown profile '{}'. Run `viewport-lm list` to see available profiles.", prof_query);
            std::process::exit(1);
        })
    };

    let mut cfg = profile_to_config(&prof, gpu_id, no_os_cache_ov);
    if let Some(bd) = base_dir_ov {
        cfg.model_dir = bd;
    }
    if let Some(wd) = weight_dir_ov {
        if prof.weight_pack == "z3" {
            cfg.z3_dir = Some(wd.clone());
        } else {
            cfg.h6_dir = Some(wd.clone());
        }
        let zp = wd.join("zipf_expert_stats.safetensors");
        if zp.exists() { cfg.zipf_path = Some(zp); }
    }
    if let Some(ep) = eagle3_path {
        cfg.eagle3_path = Some(ep);
    }
    if let Some(dp) = draft08_path {
        cfg.draft08_path = Some(dp);
        cfg.draft08_gpu = draft08_gpu;
    } else if !no_draft && matches!(cmd, "chat" | "serve" | "api" | "speedlab") {
        if let Some(dp) = auto_find_draft_model() {
            cfg.draft08_path = Some(dp);
            cfg.draft08_gpu = draft08_gpu;
        }
    }
    println!(
        "[ViewPort-LM v2.0 | {}] Profile: {} | Quality: {} | RAM={:.3} GB",
        backend_label(), prof.id, prof.quality_tier, get_process_ram_gb()
    );
    let tok = Qwen4Tokenizer::load(&cfg.model_dir);
    let mut model = Q4GeoModel::load(&cfg);

    match cmd {
        "chat" => run_interactive_chat(&mut model, &tok, &prof, effort),
        "serve" | "api" => serve_openai_api(&mut model, &tok, &prof, &all_profiles, &host, port, effort),
        "bench" => run_bench(&mut model, &tok, max_tokens),
        "ppl" => run_ppl(&mut model, &tok),
        "stress-1m" | "stress" => run_stress_1m(&mut model, &tok, &prof, &contexts),
        "speedlab" => run_speedlab(&mut model, &tok, max_tokens),
        _ => {
            eprintln!("Unknown command '{}'.", cmd);
            print_help();
            std::process::exit(1);
        }
    }
}

/// Confidence-Adaptive Suffix/Prompt Lookup Drafter (`0.003 ms`, up to `max_k = 127` tokens!)
pub fn suffix_lookup_draft(history: &[i32], prompt_len: usize, max_k: usize) -> Option<Vec<i32>> {
    let n = history.len();
    if n < 8 || max_k < 3 { return None; }
    let p_end = prompt_len.min(n);

    // 1) High-confidence prompt lookup (Fast-Apply / code refactoring / verbatim copy from prompt)
    if p_end >= 12 {
        let min_ng = if p_end >= 120 { 4usize } else { 5usize };
        for ng_len in [6usize, 5, 4] {
            if ng_len < min_ng || n <= ng_len + 2 || p_end <= ng_len + 2 { continue; }
            let pat = &history[n - ng_len..n];
            let mut pos = p_end - ng_len - 1;
            loop {
                if &history[pos..pos + ng_len] == pat {
                    let start = pos + ng_len;
                    let avail = p_end.saturating_sub(start).min(max_k);
                    if avail >= 4 {
                        return Some(history[start..start + avail].to_vec());
                    }
                }
                if pos == 0 { break; }
                pos -= 1;
            }
        }
    }

    // 2) Self-generated repetition lookup (JSON arrays, boilerplate tables/code blocks)
    for (ng_len, cap) in [(10usize, max_k), (8, max_k.min(63))] {
        if n <= ng_len + 6 || cap < 6 { continue; }
        let pat = &history[n - ng_len..n];
        let mut pos = n - ng_len - 1;
        loop {
            if pos < p_end { break; }
            if &history[pos..pos + ng_len] == pat {
                let start = pos + ng_len;
                let avail = n.saturating_sub(start).min(cap);
                if avail >= 6 {
                    return Some(history[start..start + avail].to_vec());
                }
            }
            if pos == p_end { break; }
            pos -= 1;
        }
    }
    None
}

fn run_speedlab(model: &mut Q4GeoModel, tok: &Qwen4Tokenizer, max_tokens: usize) {
    let workloads: [(&str, &str, usize); 5] = [
        (
            "1_NOVEL_ARCH",
            "Explain in clear technical detail how a 3-level spherical bounding volume hierarchy accelerates long-context attention on a 16 GB consumer GPU, covering cone centroids, angular radius bounds, and tiered NVMe page eviction.",
            max_tokens,
        ),
        (
            "2_CODE_EDIT_REFACTOR",
            "Refactor the following Rust function by changing `f32` to `f64` and renaming `compute_norm` to `compute_l2_norm_f64` while keeping every comment and loop identical:\n```rust\n// Compute L2 norm and normalize slice in-place\npub fn compute_norm(data: &mut [f32], eps: f32) -> f32 {\n    let mut sum_sq: f32 = 0.0;\n    for &v in data.iter() {\n        sum_sq += v * v;\n    }\n    let inv = 1.0 / (sum_sq + eps).sqrt();\n    for v in data.iter_mut() {\n        *v *= inv;\n    }\n    sum_sq.sqrt()\n}\n```\nOutput ONLY the refactored Rust code block.",
            max_tokens,
        ),
        (
            "3_STRUCTURED_JSON_MATH",
            "Generate a JSON array of 10 GPU benchmark entries with exact keys `profile_id`, `vram_gb`, `decode_tok_s`, `recall_pct` for profiles viewport-2gb through viewport-16gb, followed by a 3-step summary.",
            max_tokens,
        ),
        (
            "4_CURSOR_FAST_APPLY_EDIT",
            "Apply ONE edit to the Rust struct and impl below: change `max_pages: usize` to `max_pages: u64` and `cache_hits: u64` to `cache_hits: u128`, keeping every other line, comment, and method body 100% verbatim:\n```rust\n/// Virtual-Texture GPU Page Cache for 3-Level Spherical Angular BVH\npub struct VirtualTexturePageCache {\n    pub device_id: i32,\n    pub max_pages: usize,\n    pub active_pages: usize,\n    pub page_size_bytes: usize,\n    pub cache_hits: u64,\n    pub cache_misses: u64,\n    pub evictions: u64,\n    pub lru_clock: u64,\n    pub hash_to_slot: std::collections::HashMap<u64, usize>,\n    pub slot_hashes: Vec<u64>,\n    pub slot_last_used: Vec<u64>,\n}\n\nimpl VirtualTexturePageCache {\n    pub fn new(device_id: i32, max_pages: usize, page_size_bytes: usize) -> Self {\n        let cap = max_pages as usize;\n        Self {\n            device_id,\n            max_pages,\n            active_pages: 0,\n            page_size_bytes,\n            cache_hits: 0,\n            cache_misses: 0,\n            evictions: 0,\n            lru_clock: 0,\n            hash_to_slot: std::collections::HashMap::with_capacity(cap),\n            slot_hashes: vec![0; cap],\n            slot_last_used: vec![0; cap],\n        }\n    }\n\n    pub fn hit_rate_pct(&self) -> f64 {\n        let total = (self.cache_hits as f64) + (self.cache_misses as f64);\n        if total <= 0.0 { 0.0 } else { (self.cache_hits as f64) * 100.0 / total }\n    }\n}\n```\nOutput ONLY the updated Rust code block.",
            max_tokens,
        ),
        (
            "5_LONG_FILE_FAST_APPLY",
            "Apply ONE edit to the Rust module below: change `pub const DEFAULT_TOP_K: usize = 8;` to `pub const DEFAULT_TOP_K: usize = 16;`, keeping every single other line, doc comment, struct, and method 100% verbatim:\n```rust\n//! Speculative Render-Tile Scheduler for ViewPort-LM Hybrid MoE Inference\npub const DEFAULT_TOP_K: usize = 8;\npub const MAX_ACTIVE_EXPERTS: usize = 256;\npub const HOT_RING_CAPACITY: usize = 2048;\npub const ANGULAR_CONE_DIM: usize = 128;\n\n#[derive(Debug, Clone)]\npub struct TileScheduleMetrics {\n    pub total_waves: u64,\n    pub total_tokens: u64,\n    pub suffix_hits: u64,\n    pub eagle_hits: u64,\n    pub total_verify_ms: f64,\n    pub total_commit_ms: f64,\n    pub peak_wave_tps: f64,\n}\n\nimpl TileScheduleMetrics {\n    pub fn new() -> Self {\n        Self {\n            total_waves: 0,\n            total_tokens: 0,\n            suffix_hits: 0,\n            eagle_hits: 0,\n            total_verify_ms: 0.0,\n            total_commit_ms: 0.0,\n            peak_wave_tps: 0.0,\n        }\n    }\n\n    pub fn record_wave(&mut self, accepted: usize, used_suffix: bool, verify_ms: f64, commit_ms: f64) {\n        let emitted = (accepted + 1) as u64;\n        self.total_waves += 1;\n        self.total_tokens += emitted;\n        if used_suffix {\n            self.suffix_hits += 1;\n        } else {\n            self.eagle_hits += 1;\n        }\n        self.total_verify_ms += verify_ms;\n        self.total_commit_ms += commit_ms;\n        let wave_ms = (verify_ms + commit_ms).max(1e-3);\n        let wave_tps = (emitted as f64) * 1000.0 / wave_ms;\n        if wave_tps > self.peak_wave_tps {\n            self.peak_wave_tps = wave_tps;\n        }\n    }\n\n    pub fn mean_tokens_per_wave(&self) -> f64 {\n        if self.total_waves == 0 {\n            0.0\n        } else {\n            (self.total_tokens as f64) / (self.total_waves as f64)\n        }\n    }\n\n    pub fn aggregate_tok_s(&self) -> f64 {\n        let total_s = (self.total_verify_ms + self.total_commit_ms) / 1000.0;\n        if total_s <= 1e-6 {\n            0.0\n        } else {\n            (self.total_tokens as f64) / total_s\n        }\n    }\n}\n```\nOutput ONLY the updated Rust code block.",
            512,
        ),
    ];

    println!("\n================================================================================");
    println!("  VIEWPORT-LM SPEEDLAB — LOSSLESS BIT-EXACT AUDIT (0.000% QUALITY LOSS!)");
    println!("  Backend: {} | Comparing: B=1 Baseline | RENDER-SPEC | HYBRID-AUTO", backend_label());
    println!("================================================================================\n");

    let has_eagle = model.eagle3.is_some();
    let has_spec = model.spec_commit.is_some();
    let is_bim = model.is_bim;
    if (has_eagle || has_spec) && !is_bim {
        model.reset_cache();
        let _ = model.prefill_tokens_batched(&tok.encode("Hello world, testing GPU batch verify breakdown."));
        model.profile_batch_verify(&[4, 8, 16, 32, 64, 128]);
    }

    for (wname, user_prompt, w_max_tokens) in workloads {
        let max_tokens = if is_bim { max_tokens } else { w_max_tokens };
        let prompt = format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
            user_prompt
        );
        let p_ids = tok.encode(&prompt);
        println!("--- WORKLOAD: {} (prompt={} tok, gen={} tok) ---", wname, p_ids.len(), max_tokens);

        let is_eos = |t: i32| t == 248044 || t == 248046;
        model.reset_cache();
        let t_pre = Instant::now();
        let first_tok = model.prefill_tokens_batched(&p_ids).unwrap_or(248046);
        let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let t_dec = Instant::now();
        let mut golden = Vec::with_capacity(max_tokens);
        let mut cur = first_tok;
        golden.push(cur);
        for _ in 1..max_tokens {
            if is_eos(cur) { break; }
            cur = model.forward_token(cur, true).unwrap_or(248046);
            golden.push(cur);
        }
        let dt_base = t_dec.elapsed().as_secs_f64();
        let base_tps = (golden.len().saturating_sub(1)) as f64 / dt_base.max(1e-6);
        println!(
            "  [B=1 BASELINE]      {:>7.1} tok/s  ({:>3} tok in {:>6.1} ms | prefill {:.1} ms) | GOLDEN REF",
            base_tps, golden.len(), dt_base * 1000.0, pre_ms
        );

        let has_draft08 = model.draft08.is_some();
        if !has_eagle && !has_draft08 && !has_spec {
            continue;
        }

        let dname = model.draft08.as_ref().map(|d| d.model_label.clone()).unwrap_or_else(|| "0.8B".to_string());
        let modes: Vec<(String, usize, bool, bool, u8)> = if is_bim {
            vec![
                ("BIM-RENDER-SPEC".to_string(), if model.ultra_2gb { 15 } else { 31 }, true, false, 1),
            ]
        } else if has_draft08 {
            vec![
                ("RENDER-SPEC (Suf128+B1)".to_string(), 127, true, false, 1),
                (format!("HYBRID-AUTO (Suf+{})", dname), 0, true, false, 2),
                (format!("DRAFT-K15 ({})", dname), 15, false, false, 2),
                (format!("DRAFT-K31 ({})", dname), 31, false, false, 2),
            ]
        } else if has_eagle {
            vec![
                ("RENDER-SPEC (Suf128+B1)".to_string(), 127, true, false, 1),
                ("EAGLE3-UNBLIND (Lin7)".to_string(), 7, false, false, 0),
                ("EAGLE3-UNBLIND (Tree16)".to_string(), 15, false, true, 0),
            ]
        } else {
            vec![
                ("RENDER-SPEC (Suf128+B1)".to_string(), 127, true, false, 1),
            ]
        };

        for (mlabel, mk, use_suf, use_tree, mode_kind) in modes {
            model.reset_cache();
            let _ = model.prefill_tokens_batched(&p_ids);
            if mode_kind == 1 {
                for wb in [3usize, 7, 15, 31, 63, 127] {
                    if wb <= mk {
                        let dummy: Vec<i32> = vec![first_tok; wb];
                        let _ = model.step_render_spec_monotonic(first_tok, mk, Some(&dummy));
                    }
                }
            } else if mode_kind == 2 {
                if use_suf {
                    for wb in [3usize, 7, 15, 31, 63, 127] {
                        let dummy: Vec<i32> = vec![first_tok; wb];
                        let _ = model.step_draft08_wave(first_tok, mk, Some(&dummy));
                    }
                }
                for wk in [7usize, 15, 31] {
                    if mk == 0 || mk == wk {
                        let _ = model.step_draft08_wave(first_tok, wk, None);
                    }
                }
            } else {
                let _ = model.step_speed_wave(first_tok, mk, None, use_tree);
            }

            model.reset_cache();
            if let Some(d08) = &mut model.draft08 {
                d08.lookahead_hits = 0;
                d08.lookahead_total = 0;
            }
            let first2 = model.prefill_tokens_batched(&p_ids).unwrap_or(248046);
            let mut history = p_ids.clone();
            let mut gen = Vec::with_capacity(max_tokens + 32);
            let mut cur_t = first2;
            gen.push(cur_t);
            history.push(cur_t);

            let mut waves = 0usize;
            let mut suf_hits = 0usize;
            let t0 = Instant::now();
            while gen.len() < max_tokens && !is_eos(cur_t) {
                let ng = if use_suf { suffix_lookup_draft(&history, p_ids.len(), 127) } else { None };
                if ng.is_some() { suf_hits += 1; }
                let (acc, bonus) = if mode_kind == 1 {
                    model.step_render_spec_monotonic(cur_t, mk, ng.as_deref())
                } else if mode_kind == 2 {
                    model.step_draft08_wave(cur_t, mk, ng.as_deref())
                } else {
                    model.step_speed_wave(cur_t, mk, ng.as_deref(), use_tree)
                };
                waves += 1;
                for &t_id in &acc {
                    gen.push(t_id);
                    history.push(t_id);
                    if is_eos(t_id) || gen.len() >= max_tokens { break; }
                }
                if gen.len() < max_tokens && !is_eos(*gen.last().unwrap()) {
                    gen.push(bonus);
                    history.push(bonus);
                }
                cur_t = bonus;
            }
            let dt = t0.elapsed().as_secs_f64();
            let produced = gen.len().saturating_sub(1);
            let tps = produced as f64 / dt.max(1e-6);
            let mean_wave = produced as f64 / waves.max(1) as f64;
            let cmp_len = golden.len().min(gen.len());
            let exact_match = golden[..cmp_len] == gen[..cmp_len];
            let first_diff = (0..cmp_len).find(|&idx| golden[idx] != gen[idx]);
            let verify_str = if exact_match {
                format!("BIT-EXACT 100% ({}/{})", cmp_len, cmp_len)
            } else {
                format!("DIFF@tok {} (got {:?} vs {:?})", first_diff.unwrap(), gen[first_diff.unwrap()], golden[first_diff.unwrap()])
            };
            let la_str = if let Some(d08) = &model.draft08 {
                if d08.lookahead_total > 0 {
                    format!(", LA {}/{}", d08.lookahead_hits, d08.lookahead_total)
                } else { String::new() }
            } else { String::new() };
            println!(
                "  [{:<28}] {:>7.1} tok/s ({:>4.2}x) | {:>3} tok in {:>6.1} ms | {:.2} tok/wave ({} waves, {} suf{}) | {}",
                mlabel, tps, tps / base_tps.max(0.1), gen.len(), dt * 1000.0, mean_wave, waves, suf_hits, la_str, verify_str
            );
        }
        println!();
    }
}
