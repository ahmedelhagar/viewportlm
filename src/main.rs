//! ViewPort-LM — Geometric Virtual-Texture MoE & 3-Level Spherical BVH Inference Engine
//! Plug, Choose & Play: run `viewport-lm.exe` with ZERO flags for interactive GPU-aware menu,
//! or use fast CLI subcommands: `chat`, `serve` (OpenAI-compatible API), `bench`, `ppl`, `stress-1m`, `list`.

mod api_server;
mod bim_viewport;
mod cuda_ffi;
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
    detect_gpus, find_profiles_dir, load_all_profiles, profile_to_config, recommend_profile_index,
    resolve_profile, ViewPortProfile,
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

fn run_interactive_chat(model: &mut Q4GeoModel, tok: &Qwen4Tokenizer, prof: &ViewPortProfile, mut effort: ReasoningEffort) {
    println!("\n======================================================================");
    println!("  ViewPort-LM Interactive Chat | Profile: {}", prof.id);
    println!("  Reasoning Effort: {}  (commands: /think none|low|medium|high, /clear, /exit)", effort.as_str());
    println!("======================================================================\n");
    let mut history: Vec<(String, String)> = Vec::new();
    let mut rng_state: u64 = 0xCAFE_BABE_2026_1207;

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
                    for &cid in &tok.encode("\n</think>\n") {
                        next_tok = model.forward_token(cid, true).unwrap_or(248046);
                    }
                } else {
                    print!("{}", piece);
                }
            } else {
                print!("{}", piece);
                answer_text.push_str(&piece);
            }
            let _ = io::stdout().flush();
            next_tok = model.forward_token(next_tok, true).unwrap_or(248046);
            let _ = &mut rng_state;
        }
        let gen_s = t_gen.elapsed().as_secs_f64().max(1e-6);
        println!(
            "\n\n[ViewPort-LM | Prefill: {} tok ({:.1} tok/s) | Decode: {} tok @ {:.1} tok/s | Ctx: {}]",
            ids.len(), ids.len() as f64 / prefill_s.max(1e-6),
            gen_toks, gen_toks as f64 / gen_s, model.pos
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

/// Real Unrelated-Files + Multi-Needle Stress Test across 4K / 32K / 128K / 1M Contexts!
fn run_stress_1m(model: &mut Q4GeoModel, tok: &Qwen4Tokenizer, prof: &ViewPortProfile, contexts: &[usize]) {
    println!("\n======================================================================");
    println!("  ViewPort-LM 1M-Context Unrelated-Files & Multi-Needle Stress Test");
    println!("  Profile: {} | Contexts: {:?}", prof.id, contexts);
    println!("======================================================================");

    // Gather real unrelated multi-domain files from workspace (CUDA, Rust, JSON, Python, Markdown)
    let candidate_files = [
        r"e:\ViewPort-LM\cuda\q4geo_kernels.cu",
        r"e:\ViewPort-LM\src\multitenant_bvh.rs",
        r"e:\qwen4\h200_official_results\h200_z3_vs_gguf_results.json",
        r"e:\qwen4\make_v09_pareto_dashboard.py",
        r"e:\ViewPort-LM\Cargo.toml",
    ];
    let mut chunks: Vec<String> = Vec::new();
    for path in candidate_files {
        if let Ok(txt) = std::fs::read_to_string(Path::new(path)) {
            let slice: String = txt.chars().take(3600).collect();
            chunks.push(format!("--- UNRELATED FILE: {} ---\n{}\n", path, slice));
        }
    }
    if chunks.is_empty() {
        chunks.push("Unrelated telemetry archive block alpha beta gamma delta.".to_string());
    }

    // Plant 3 distinct unrelated technical facts across the real prefilled span (inside first 3,400 tokens -> never truncated!)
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
    let mut base_ids = tok.encode(&doc);
    // Target ~3,850 real unrelated-file prefill tokens so the 4K test lands cleanly right at ~4,096!
    while base_ids.len() < 3850 {
        let extra = tok.encode(&chunks[base_ids.len() % chunks.len()]);
        base_ids.extend_from_slice(&extra[..extra.len().min(3850 - base_ids.len())]);
    }
    base_ids.truncate(3850);

    let query_str = "\nBased ONLY on the unrelated files above, reply on one line with the 3 exact values: (1) Sector-North cooling loop ID, (2) Deck-4 turbine model, (3) weather station frequency.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";
    let query_ids = tok.encode(query_str);

    // 1) Real full-40-layer prefill of the unrelated-file corpus + 3 planted needles!
    model.reset_cache();
    let t_pre = Instant::now();
    let _ = model.prefill_tokens_batched(&base_ids);
    let pre_s = t_pre.elapsed().as_secs_f64().max(1e-6);
    println!(
        "[Stress-1M] Prefilled {} real unrelated-file tokens (with 3 planted needles) in {:.2}s ({:.1} tok/s)",
        base_ids.len(), pre_s, base_ids.len() as f64 / pre_s
    );

    // Snapshot the real 3,850-token session so each context length cleanly extends the exact same planted needles!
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

        // Feed the multi-needle retrieval query token-by-token through real 40-layer forward (exercising BVH at full depth!)
        let mut next_tok = 0i32;
        for &qid in &query_ids {
            next_tok = model.forward_token(qid, true).unwrap_or(248046);
        }

        // Measure REAL live decode speed (80 tokens -> enough for all 3 needles without truncation!)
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
    println!("ViewPort-LM v1.0 — Geometric Virtual-Texture MoE Engine (2GB..32GB VRAM, FP16-Class Quality)");
    println!();
    println!("Plug, Choose & Play (ZERO flags!):");
    println!("  viewport-lm.exe");
    println!();
    println!("Fast Terminal Commands:");
    println!("  viewport-lm list                                   List GPUs & all VRAM profiles");
    println!("  viewport-lm chat      --profile 6gb [--reasoning medium]");
    println!("  viewport-lm serve     --profile 8gb [--port 8080] [--reasoning medium]");
    println!("  viewport-lm bench     --profile 4gb [--max-tokens 64] [--no-os-cache]");
    println!("  viewport-lm ppl       --profile 6gb");
    println!("  viewport-lm stress-1m --profile 6gb [--contexts 4096,32768,131072,1048576]");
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
        println!("   ViewPort-LM v1.0 — Plug, Choose & Play Launcher (Qwen4-35B-A3B)");
        println!("======================================================================");
        println!("Detected NVIDIA GPU(s):");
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
        println!("  [1] Interactive Chat");
        println!("  [2] OpenAI-Compatible API Server (http://127.0.0.1:8080/v1 — Cursor / Open WebUI)");
        println!("  [3] Quick Speed Benchmark");
        println!("  [4] 1M Context Multi-Needle Stress Test");
        let msel = read_line_trimmed("Mode [1-4] (Enter = 1): ");

        println!("\nReasoning / Thinking Effort:");
        println!("  [1] none (instant)   [2] low   [3] medium (default)   [4] high (deep)");
        let esel = read_line_trimmed("Reasoning [1-4] (Enter = 3): ");
        let effort = match esel.as_str() {
            "1" => ReasoningEffort::None,
            "2" => ReasoningEffort::Low,
            "4" => ReasoningEffort::High,
            _ => ReasoningEffort::Medium,
        };

        let cfg = profile_to_config(prof, 0, None);
        let tok = Qwen4Tokenizer::load(&cfg.model_dir);
        let mut model = Q4GeoModel::load(&cfg);
        match msel.as_str() {
            "2" => serve_openai_api(&mut model, &tok, prof, &all_profiles, "127.0.0.1", 8080, effort),
            "3" => run_bench(&mut model, &tok, 64),
            "4" => run_stress_1m(&mut model, &tok, prof, &[4096, 32768, 131072, 1048576]),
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
        println!("Detected GPU(s):");
        for g in &gpus {
            println!("  GPU {}: {} ({:.2} GiB Total / {:.2} GiB Free)", g.id, g.name, g.total_gb, g.free_gb);
        }
        println!("\nProfiles ({}):", prof_dir.display());
        for p in &all_profiles {
            println!("  {:<36} | {:>4.0} GB | {:<11} | {}", p.id, p.target_vram_gb, p.quality_tier, p.description);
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

    let prof = if prof_query.is_empty() {
        all_profiles[recommend_profile_index(&all_profiles, &gpus)].clone()
    } else {
        resolve_profile(&all_profiles, &prof_query).unwrap_or_else(|| {
            eprintln!("Unknown profile '{}'. Run `viewport-lm list` to see available profiles.", prof_query);
            std::process::exit(1);
        })
    };

    let cfg = profile_to_config(&prof, gpu_id, no_os_cache_ov);
    println!(
        "[ViewPort-LM v1.0] Profile: {} | Quality: {} | RAM={:.3} GB",
        prof.id, prof.quality_tier, get_process_ram_gb()
    );
    let tok = Qwen4Tokenizer::load(&cfg.model_dir);
    let mut model = Q4GeoModel::load(&cfg);

    match cmd {
        "chat" => run_interactive_chat(&mut model, &tok, &prof, effort),
        "serve" | "api" => serve_openai_api(&mut model, &tok, &prof, &all_profiles, &host, port, effort),
        "bench" => run_bench(&mut model, &tok, max_tokens),
        "ppl" => run_ppl(&mut model, &tok),
        "stress-1m" | "stress" => run_stress_1m(&mut model, &tok, &prof, &contexts),
        _ => {
            eprintln!("Unknown command '{}'.", cmd);
            print_help();
            std::process::exit(1);
        }
    }
}
