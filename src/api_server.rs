//! OpenAI-Compatible HTTP/1.1 API Server for ViewPort-LM
//! Works natively with Cursor, Open WebUI, Continue, and the official OpenAI Python/JS SDKs!
//! Supports:
//!   - GET  /v1/models
//!   - POST /v1/chat/completions (stream: true SSE & stream: false JSON)
//!   - Standard OpenAI `reasoning_effort`: "none" | "low" | "medium" | "high"
//!   - Clean separation of `reasoning_content` (<think>...</think>) and `content`!
//!   - GET  /health (live VRAM/RAM/Hit-Rate telemetry)

use crate::model::Q4GeoModel;
use crate::profiles::ViewPortProfile;
use crate::tokenizer::{Qwen4Tokenizer, Utf8StreamDecoder};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    None,
    Low,
    Medium,
    High,
}

impl ReasoningEffort {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_lowercase().as_str() {
            "none" | "off" | "0" | "instant" => Self::None,
            "low" | "fast" | "minimal" | "1" => Self::Low,
            "high" | "xhigh" | "max" | "deep" | "3" => Self::High,
            _ => Self::Medium,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    /// Maximum thinking tokens allowed before closing </think> cleanly!
    pub fn max_think_tokens(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Low => 384,
            Self::Medium => 1536,
            Self::High => 16384,
        }
    }
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: serde_json::Value,
}

impl ChatMessage {
    fn text(&self) -> String {
        match &self.content {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Array(arr) => {
                let mut out = String::new();
                for item in arr {
                    if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                        if !out.is_empty() { out.push('\n'); }
                        out.push_str(t);
                    }
                }
                out
            }
            _ => String::new(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Option<serde_json::Value>,
    #[serde(default)]
    stop: Option<serde_json::Value>,
}

#[derive(Serialize)]
struct ModelCard<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    owned_by: &'static str,
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(1760000000)
}

pub fn build_qwen4_prompt(messages: &[(String, String)], effort: ReasoningEffort) -> String {
    let mut prompt = String::new();
    let has_system = messages.iter().any(|(r, _)| r == "system");
    if !has_system {
        prompt.push_str("<|im_start|>system\nYou are ViewPort-LM powered by Qwen4-35B-A3B. Be accurate, concise, and helpful.<|im_end|>\n");
    }
    for (role, content) in messages {
        prompt.push_str("<|im_start|>");
        prompt.push_str(role);
        prompt.push('\n');
        prompt.push_str(content);
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>assistant\n");
    if effort == ReasoningEffort::None {
        // Standard Qwen3/Qwen4 zero-thinking prefill
        prompt.push_str("<think>\n\n</think>\n");
    } else {
        prompt.push_str("<think>\n");
    }
    prompt
}

fn write_http_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {}\r\n\
         Content-Type: {}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Connection: close\r\n\r\n{}",
        status, content_type, body.len(), body
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

pub fn serve_openai_api(
    model: &mut Q4GeoModel,
    tok: &Qwen4Tokenizer,
    active_profile: &ViewPortProfile,
    all_profiles: &[ViewPortProfile],
    host: &str,
    port: u16,
    default_effort: ReasoningEffort,
) {
    let addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| panic!("Failed to bind {}: {}", addr, e));
    println!("\n======================================================================");
    println!("  ViewPort-LM OpenAI-Compatible API Server READY!");
    println!("  Base URL  : http://{}/v1", addr);
    println!("  Model ID  : {}", active_profile.id);
    println!("  Reasoning : {} (supports reasoning_effort: none | low | medium | high)", default_effort.as_str());
    println!("  Cursor / Open WebUI: set Base URL = http://{}/v1, API Key = viewport-local", addr);
    println!("======================================================================\n");

    let mut rng_state: u64 = 0x5EED_2026_1207_CAFE;
    let mut req_counter: u64 = 0;

    for incoming in listener.incoming() {
        let Ok(mut stream) = incoming else { continue; };
        let _ = stream.set_nodelay(true);

        // Parse HTTP/1.1 request line + headers + body
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut req_line = String::new();
        if reader.read_line(&mut req_line).unwrap_or(0) == 0 { continue; }
        let parts: Vec<&str> = req_line.split_whitespace().collect();
        if parts.len() < 2 { continue; }
        let method = parts[0];
        let path = parts[1].split('?').next().unwrap_or(parts[1]);

        let mut content_len: usize = 0;
        loop {
            let mut hline = String::new();
            let n = reader.read_line(&mut hline).unwrap_or(0);
            if n == 0 || hline == "\r\n" || hline == "\n" { break; }
            if let Some((k, v)) = hline.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    content_len = v.trim().parse().unwrap_or(0);
                }
            }
        }

        if method == "OPTIONS" {
            write_http_response(&mut stream, "204 No Content", "text/plain", "");
            continue;
        }

        if method == "GET" && (path == "/health" || path == "/") {
            let (vram_gb, ram_gb, bim_hit, kv_hit) = model.live_stats_snapshot();
            let body = serde_json::json!({
                "status": "ok",
                "engine": "ViewPort-LM v1.0",
                "active_model": active_profile.id,
                "quality_tier": active_profile.quality_tier,
                "cuda_alloc_gb": (vram_gb * 1000.0).round() / 1000.0,
                "process_ram_gb": (ram_gb * 1000.0).round() / 1000.0,
                "bim_hit_rate_pct": (bim_hit * 100.0).round() / 100.0,
                "kv_page_hit_rate_pct": (kv_hit * 100.0).round() / 100.0,
                "reasoning_effort_supported": ["none", "low", "medium", "high"],
            }).to_string();
            write_http_response(&mut stream, "200 OK", "application/json", &body);
            continue;
        }

        if method == "GET" && path == "/v1/models" {
            let now = unix_now();
            let mut data = vec![ModelCard {
                id: &active_profile.id,
                object: "model",
                created: now,
                owned_by: "viewport-lm",
            }];
            for p in all_profiles {
                if p.id != active_profile.id {
                    data.push(ModelCard { id: &p.id, object: "model", created: now, owned_by: "viewport-lm" });
                }
            }
            let body = serde_json::json!({ "object": "list", "data": data }).to_string();
            write_http_response(&mut stream, "200 OK", "application/json", &body);
            continue;
        }

        if method == "POST" && path == "/v1/chat/completions" {
            let mut body_bytes = vec![0u8; content_len];
            if content_len > 0 && reader.read_exact(&mut body_bytes).is_err() {
                write_http_response(&mut stream, "400 Bad Request", "application/json", r#"{"error":"incomplete body"}"#);
                continue;
            }
            let req: ChatCompletionRequest = match serde_json::from_slice(&body_bytes) {
                Ok(r) => r,
                Err(e) => {
                    let msg = serde_json::json!({ "error": format!("Invalid JSON: {}", e) }).to_string();
                    write_http_response(&mut stream, "400 Bad Request", "application/json", &msg);
                    continue;
                }
            };

            req_counter += 1;
            let chat_id = format!("chatcmpl-vplm-{}-{}", unix_now(), req_counter);
            let created = unix_now();
            let model_name = req.model.clone().unwrap_or_else(|| active_profile.id.clone());
            let kw_effort = req
                .chat_template_kwargs
                .as_ref()
                .and_then(|v| v.get("reasoning_effort"))
                .and_then(|v| v.as_str());
            let effort = req
                .reasoning_effort
                .as_deref()
                .or(kw_effort)
                .map(ReasoningEffort::from_str)
                .unwrap_or(default_effort);
            let max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(8192).clamp(1, 32768);
            let temperature = req.temperature.unwrap_or(0.0);
            let top_p = req.top_p.unwrap_or(0.95);
            let do_stream = req.stream.unwrap_or(false);

            let mut stop_strs: Vec<String> = vec!["<|im_end|>".to_string(), "<|endoftext|>".to_string()];
            if let Some(sv) = &req.stop {
                match sv {
                    serde_json::Value::String(s) if !s.is_empty() => stop_strs.push(s.clone()),
                    serde_json::Value::Array(arr) => {
                        for item in arr {
                            if let Some(s) = item.as_str() {
                                if !s.is_empty() { stop_strs.push(s.to_string()); }
                            }
                        }
                    }
                    _ => {}
                }
            }

            let msgs: Vec<(String, String)> = req.messages.iter().map(|m| (m.role.clone(), m.text())).collect();
            let prompt_str = build_qwen4_prompt(&msgs, effort);
            let prompt_ids = tok.encode(&prompt_str);
            let prompt_tokens = prompt_ids.len();

            let t0 = Instant::now();
            model.reset_cache();
            let first_greedy = model.prefill_tokens_batched(&prompt_ids).unwrap_or(0);
            let mut next_tok = if temperature <= 0.05 {
                first_greedy
            } else {
                model.sample_from_last_logits(temperature, top_p, &mut rng_state)
            };
            let t_prefill = t0.elapsed().as_secs_f64();

            if do_stream {
                let hdr = "HTTP/1.1 200 OK\r\n\
                           Content-Type: text/event-stream\r\n\
                           Cache-Control: no-cache\r\n\
                           Access-Control-Allow-Origin: *\r\n\
                           Connection: close\r\n\r\n";
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.flush();
            }

            let mut in_think = effort != ReasoningEffort::None;
            let max_think = effort.max_think_tokens();
            let mut think_toks = 0usize;
            let mut completion_toks = 0usize;
            let mut full_reasoning = String::new();
            let mut full_content = String::new();
            let mut utf8 = Utf8StreamDecoder::new();
            let mut finish_reason = "length";
            let t_gen = Instant::now();

            let max_k = model.spec_commit.as_ref().map(|c| c.max_b.saturating_sub(1)).unwrap_or(0);
            let mut tok_history = prompt_ids.clone();
            tok_history.push(next_tok);
            let mut pending: std::collections::VecDeque<i32> = std::collections::VecDeque::new();

            let eos_ids = [248044i32, 248046i32]; // <|endoftext|>, <|im_end|>

            while completion_toks < max_tokens {
                if eos_ids.contains(&next_tok) {
                    finish_reason = "stop";
                    break;
                }
                completion_toks += 1;
                let piece = utf8.push_bytes(&tok.decode_token_bytes(next_tok));

                // Handle thinking boundary transitions cleanly
                let mut delta_think = String::new();
                let mut delta_content = String::new();
                let mut forced_close = false;
                if in_think {
                    think_toks += 1;
                    if let Some(pos) = piece.find("</think>") {
                        delta_think.push_str(&piece[..pos]);
                        delta_content.push_str(&piece[pos + 8..]);
                        in_think = false;
                    } else if think_toks >= max_think {
                        // Gracefully close thinking if effort budget reached!
                        delta_think.push_str(&piece);
                        in_think = false;
                        pending.clear();
                        // Inject </think>\n into model KV state so final answer follows immediately!
                        let close_ids = tok.encode("\n</think>\n");
                        for &cid in &close_ids {
                            tok_history.push(cid);
                            next_tok = model.forward_token(cid, true).unwrap_or(248046);
                        }
                        tok_history.push(next_tok);
                        forced_close = true;
                    } else {
                        delta_think.push_str(&piece);
                    }
                } else {
                    delta_content.push_str(&piece);
                }

                // Check stop strings in content
                if !delta_content.is_empty() {
                    full_content.push_str(&delta_content);
                    if stop_strs.iter().any(|st| full_content.ends_with(st)) {
                        finish_reason = "stop";
                        break;
                    }
                }
                if !delta_think.is_empty() {
                    full_reasoning.push_str(&delta_think);
                }

                if do_stream && (!delta_think.is_empty() || !delta_content.is_empty()) {
                    let mut delta_obj = serde_json::Map::new();
                    if !delta_think.is_empty() {
                        delta_obj.insert("reasoning_content".to_string(), serde_json::Value::String(delta_think));
                    }
                    if !delta_content.is_empty() {
                        delta_obj.insert("content".to_string(), serde_json::Value::String(delta_content));
                    }
                    let chunk = serde_json::json!({
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "delta": delta_obj,
                            "finish_reason": serde_json::Value::Null
                        }]
                    });
                    let line = format!("data: {}\n\n", chunk);
                    if stream.write_all(line.as_bytes()).is_err() { break; }
                    let _ = stream.flush();
                }

                if forced_close { continue; }
                if temperature <= 0.05 && max_k >= 3 {
                    if let Some(queued) = pending.pop_front() {
                        next_tok = queued;
                    } else {
                        let ng = crate::suffix_lookup_draft(&tok_history, prompt_ids.len(), max_k);
                        let (acc, bonus) = model.step_render_spec_monotonic(next_tok, max_k, ng.as_deref());
                        for t_id in acc {
                            tok_history.push(t_id);
                            pending.push_back(t_id);
                        }
                        tok_history.push(bonus);
                        pending.push_back(bonus);
                        next_tok = pending.pop_front().unwrap_or(248046);
                    }
                } else {
                    let greedy = model.forward_token(next_tok, true).unwrap_or(248046);
                    next_tok = if temperature <= 0.05 {
                        greedy
                    } else {
                        model.sample_from_last_logits(temperature, top_p, &mut rng_state)
                    };
                    tok_history.push(next_tok);
                }
            }

            let gen_s = t_gen.elapsed().as_secs_f64().max(1e-6);
            println!(
                "[API #{}] model={} effort={} | prefill={} tok ({:.1} t/s) | gen={} tok ({:.1} t/s) | reason={}",
                req_counter, model_name, effort.as_str(),
                prompt_tokens, prompt_tokens as f64 / t_prefill.max(1e-6),
                completion_toks, completion_toks as f64 / gen_s, finish_reason
            );

            if do_stream {
                let end_chunk = serde_json::json!({
                    "id": chat_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": finish_reason
                    }]
                });
                let _ = stream.write_all(format!("data: {}\n\ndata: [DONE]\n\n", end_chunk).as_bytes());
                let _ = stream.flush();
            } else {
                let resp_json = serde_json::json!({
                    "id": chat_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "reasoning_content": if full_reasoning.is_empty() { serde_json::Value::Null } else { serde_json::Value::String(full_reasoning) },
                            "content": full_content.trim_start().to_string()
                        },
                        "finish_reason": finish_reason
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_toks,
                        "total_tokens": prompt_tokens + completion_toks
                    }
                }).to_string();
                write_http_response(&mut stream, "200 OK", "application/json", &resp_json);
            }
            continue;
        }

        write_http_response(&mut stream, "404 Not Found", "application/json", r#"{"error":"Endpoint not found. Use GET /v1/models or POST /v1/chat/completions"}"#);
    }
}
