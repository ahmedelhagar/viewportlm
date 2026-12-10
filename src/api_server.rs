//! OpenAI-Compatible HTTP/1.1 API Server for ViewPort-LM
//! Works natively with Studio, Cursor, Open WebUI, Continue, and the official OpenAI Python/JS SDKs!
//! Supports:
//!   - GET  /v1/models
//!   - POST /v1/chat/completions (stream: true SSE & stream: false JSON)
//!   - Full native Qwen4 OpenAI Tool Calling (`tools`, `tool_choice`, `delta.tool_calls`, `role: "tool"`)
//!   - Standard OpenAI `reasoning_effort`: "none" | "low" | "medium" | "high"
//!   - Clean separation of `reasoning_content` (<think>...</think>) and `content`
//!   - Official Qwen4 sampling (`temperature`, `top_p`, `top_k`, `presence_penalty`, `repetition_penalty`)
//!   - Hard N-gram repetition-loop circuit breaker (prevents runaway thinking or output loops!)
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
            Self::Low => 512,
            Self::Medium => 2048,
            Self::High => 6144,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct IncomingToolFn {
    name: String,
    #[serde(default)]
    arguments: serde_json::Value,
}

#[derive(Debug, Clone, Deserialize)]
struct IncomingToolCall {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: Option<IncomingToolFn>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: serde_json::Value,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<IncomingToolCall>>,
    #[serde(default)]
    #[allow(dead_code)]
    tool_call_id: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    name: Option<String>,
}

impl ChatMessage {
    fn text(&self) -> String {
        match &self.content {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Array(arr) => {
                let mut out = String::new();
                for item in arr {
                    if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                        if !out.is_empty() {
                            out.push('\n');
                        }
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
    top_k: Option<usize>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Option<serde_json::Value>,
    #[serde(default)]
    stop: Option<serde_json::Value>,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
}

#[derive(Serialize)]
struct ModelCard<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    owned_by: &'static str,
}

#[derive(Debug, Clone)]
struct ParsedToolCall {
    id: String,
    name: String,
    arguments_json: String,
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(1760000000)
}

/// Simple prompt builder kept public for CLI / interactive chat callers.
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
        prompt.push_str("<think>\n\n</think>\n\n");
    } else {
        prompt.push_str("<think>\n");
    }
    prompt
}

fn format_tool_arg_value(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn render_incoming_tool_call_xml(tc: &IncomingToolCall) -> Option<String> {
    let (name, args_val) = if let Some(f) = &tc.function {
        (f.name.as_str(), &f.arguments)
    } else if let Some(n) = &tc.name {
        (n.as_str(), tc.arguments.as_ref().unwrap_or(&serde_json::Value::Null))
    } else {
        return None;
    };

    let parsed_obj: Option<serde_json::Map<String, serde_json::Value>> = match args_val {
        serde_json::Value::Object(m) => Some(m.clone()),
        serde_json::Value::String(s) => serde_json::from_str::<serde_json::Value>(s)
            .ok()
            .and_then(|v| v.as_object().cloned()),
        _ => None,
    };

    let mut out = format!("<tool_call>\n<function={}>\n", name);
    if let Some(map) = parsed_obj {
        for (k, v) in map {
            out.push_str(&format!(
                "<parameter={}>\n{}\n</parameter>\n",
                k,
                format_tool_arg_value(&v)
            ));
        }
    }
    out.push_str("</function>\n</tool_call>");
    Some(out)
}

/// Exact official Qwen3.5 / Qwen4 native chat template with `# Tools`, `<tool_call>`, and `<tool_response>`!
fn build_qwen4_prompt_ex(
    messages: &[ChatMessage],
    tools: &[serde_json::Value],
    effort: ReasoningEffort,
) -> String {
    let mut prompt = String::new();
    let first_sys = messages
        .first()
        .filter(|m| m.role == "system")
        .map(|m| m.text().trim().to_string());

    // 1) System message + native Qwen4 # Tools header
    if !tools.is_empty() {
        prompt.push_str("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for tool in tools {
            prompt.push('\n');
            prompt.push_str(&tool.to_string());
        }
        prompt.push_str(
            "\n</tools>\n\n\
If you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
<tool_call>\n\
<function=example_function_name>\n\
<parameter=example_parameter_1>\n\
value_1\n\
</parameter>\n\
<parameter=example_parameter_2>\n\
This is the value for the second parameter\n\
that can span\n\
multiple lines\n\
</parameter>\n\
</function>\n\
</tool_call>\n\n\
<IMPORTANT>\n\
Reminder:\n\
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
- Required parameters MUST be specified\n\
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n\
</IMPORTANT>",
        );
        if let Some(sys) = &first_sys {
            if !sys.is_empty() {
                prompt.push_str("\n\n");
                prompt.push_str(sys);
            }
        }
        prompt.push_str("<|im_end|>\n");
    } else if let Some(sys) = &first_sys {
        prompt.push_str("<|im_start|>system\n");
        prompt.push_str(sys);
        prompt.push_str("<|im_end|>\n");
    } else {
        prompt.push_str("<|im_start|>system\nYou are ViewPort-LM powered by Qwen4-35B-A3B. Be accurate, concise, and helpful.<|im_end|>\n");
    }

    // Find last non-tool-response user message index (matches official Qwen4 template)
    let mut last_query_idx = messages.len().saturating_sub(1);
    for (i, m) in messages.iter().enumerate().rev() {
        if m.role == "user" {
            let t = m.text();
            let trimmed = t.trim();
            if !(trimmed.starts_with("<tool_response>") && trimmed.ends_with("</tool_response>")) {
                last_query_idx = i;
                break;
            }
        }
    }

    // 2) Conversation turns
    let mut i = 0usize;
    while i < messages.len() {
        let m = &messages[i];
        match m.role.as_str() {
            "system" => {
                // First system message already emitted above; merge any mid-conversation system note as user note.
                if i > 0 {
                    let t = m.text();
                    let trimmed = t.trim();
                    if !trimmed.is_empty() {
                        prompt.push_str("<|im_start|>user\n");
                        prompt.push_str(trimmed);
                        prompt.push_str("<|im_end|>\n");
                    }
                }
                i += 1;
            }
            "user" => {
                let t = m.text();
                prompt.push_str("<|im_start|>user\n");
                prompt.push_str(t.trim());
                prompt.push_str("<|im_end|>\n");
                i += 1;
            }
            "assistant" => {
                let raw_content = m.text();
                let mut content = raw_content.trim().to_string();
                let mut reasoning = m.reasoning_content.clone().unwrap_or_default();
                if reasoning.is_empty() && content.contains("</think>") {
                    if let Some((pre, post)) = content.split_once("</think>") {
                        let r = pre.rsplit("<think>").next().unwrap_or(pre).trim();
                        reasoning = r.to_string();
                        content = post.trim().to_string();
                    }
                }
                let reasoning = reasoning.trim();
                prompt.push_str("<|im_start|>assistant\n");
                if i > last_query_idx && !reasoning.is_empty() {
                    prompt.push_str("<think>\n");
                    prompt.push_str(reasoning);
                    prompt.push_str("\n</think>\n\n");
                    prompt.push_str(&content);
                } else {
                    prompt.push_str(&content);
                }

                if let Some(tcs) = &m.tool_calls {
                    for (idx, tc) in tcs.iter().enumerate() {
                        if let Some(xml) = render_incoming_tool_call_xml(tc) {
                            if idx == 0 {
                                if !content.is_empty() {
                                    prompt.push_str("\n\n");
                                }
                            } else {
                                prompt.push('\n');
                            }
                            prompt.push_str(&xml);
                        }
                    }
                }
                prompt.push_str("<|im_end|>\n");
                i += 1;
            }
            "tool" => {
                // Group consecutive tool responses into a single `<|im_start|>user` block!
                prompt.push_str("<|im_start|>user");
                while i < messages.len() && messages[i].role == "tool" {
                    let t = messages[i].text();
                    prompt.push_str("\n<tool_response>\n");
                    prompt.push_str(t.trim());
                    prompt.push_str("\n</tool_response>");
                    i += 1;
                }
                prompt.push_str("<|im_end|>\n");
            }
            other => {
                let t = m.text();
                prompt.push_str("<|im_start|>");
                prompt.push_str(other);
                prompt.push('\n');
                prompt.push_str(t.trim());
                prompt.push_str("<|im_end|>\n");
                i += 1;
            }
        }
    }

    prompt.push_str("<|im_start|>assistant\n");
    if effort == ReasoningEffort::None {
        prompt.push_str("<think>\n\n</think>\n\n");
    } else {
        prompt.push_str("<think>\n");
    }
    prompt
}

/// Look up JSON schema property type for `(tool_name, param_name)` so XML parameters coerce cleanly!
fn lookup_param_schema_type<'a>(
    tools: &'a [serde_json::Value],
    fn_name: &str,
    param_name: &str,
) -> Option<&'a str> {
    for tool in tools {
        let f = tool.get("function").unwrap_or(tool);
        if f.get("name").and_then(|v| v.as_str()) == Some(fn_name) {
            return f
                .get("parameters")
                .and_then(|p| p.get("properties"))
                .and_then(|props| props.get(param_name))
                .and_then(|prop| prop.get("type"))
                .and_then(|t| t.as_str());
        }
    }
    None
}

fn coerce_xml_param_value(raw: &str, schema_type: Option<&str>) -> serde_json::Value {
    let trimmed = raw.trim();
    match schema_type {
        Some("string") => serde_json::Value::String(raw.to_string()),
        Some("boolean") => match trimmed.to_lowercase().as_str() {
            "true" => serde_json::Value::Bool(true),
            "false" => serde_json::Value::Bool(false),
            _ => serde_json::Value::String(raw.to_string()),
        },
        Some("integer") => trimmed
            .parse::<i64>()
            .map(|n| serde_json::Value::Number(n.into()))
            .unwrap_or_else(|_| serde_json::Value::String(raw.to_string())),
        Some("number") => trimmed
            .parse::<f64>()
            .ok()
            .and_then(serde_json::Number::from_f64)
            .map(serde_json::Value::Number)
            .unwrap_or_else(|| serde_json::Value::String(raw.to_string())),
        Some("object") | Some("array") => serde_json::from_str::<serde_json::Value>(trimmed)
            .unwrap_or_else(|_| serde_json::Value::String(raw.to_string())),
        _ => {
            // Heuristic when schema type is absent or union: parse JSON objects/arrays/bools/numbers, keep plain strings as strings.
            if trimmed == "true" {
                return serde_json::Value::Bool(true);
            }
            if trimmed == "false" {
                return serde_json::Value::Bool(false);
            }
            if (trimmed.starts_with('{') && trimmed.ends_with('}'))
                || (trimmed.starts_with('[') && trimmed.ends_with(']'))
            {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) {
                    return v;
                }
            }
            serde_json::Value::String(raw.to_string())
        }
    }
}

/// Parse the inner body of `<tool_call> ... </tool_call>` (supports BOTH Qwen4 XML AND JSON formats!).
fn parse_tool_call_block(
    inner: &str,
    tools: &[serde_json::Value],
    req_counter: u64,
    call_idx: usize,
) -> Option<ParsedToolCall> {
    let body = inner.trim();
    if body.is_empty() {
        return None;
    }
    let id = format!("call_vplm_{}_{}", req_counter, call_idx);

    // Format 1: Official Qwen3.5 / Qwen4 XML `<function=NAME> <parameter=KEY>VAL</parameter> </function>`
    if let Some(fn_pos) = body.find("<function=") {
        let after_fn = &body[fn_pos + 10..];
        let name_end = after_fn.find('>')?;
        let fn_name = after_fn[..name_end].trim();
        if fn_name.is_empty() {
            return None;
        }
        let params_region = &after_fn[name_end + 1..];
        let params_region = params_region
            .find("</function>")
            .map(|e| &params_region[..e])
            .unwrap_or(params_region);

        let mut args_map = serde_json::Map::new();
        let mut cursor = params_region;
        while let Some(p_start) = cursor.find("<parameter=") {
            let after_p = &cursor[p_start + 11..];
            let Some(p_name_end) = after_p.find('>') else {
                break;
            };
            let param_name = after_p[..p_name_end].trim();
            let val_start = &after_p[p_name_end + 1..];
            let (raw_val, rest) = if let Some(p_close) = val_start.find("</parameter>") {
                (&val_start[..p_close], &val_start[p_close + 12..])
            } else {
                (val_start, "")
            };
            // Strip exactly one leading & one trailing newline added by the template format!
            let cleaned = raw_val
                .strip_prefix('\n')
                .unwrap_or(raw_val);
            let cleaned = cleaned
                .strip_suffix('\n')
                .unwrap_or(cleaned);
            let schema_ty = lookup_param_schema_type(tools, fn_name, param_name);
            args_map.insert(
                param_name.to_string(),
                coerce_xml_param_value(cleaned, schema_ty),
            );
            cursor = rest;
        }

        let arguments_json = serde_json::Value::Object(args_map).to_string();
        return Some(ParsedToolCall {
            id,
            name: fn_name.to_string(),
            arguments_json,
        });
    }

    // Format 2: JSON fallback `{"name": "...", "arguments": {...}}`
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(body) {
        if let Some(fn_name) = v.get("name").and_then(|n| n.as_str()) {
            let args = match v.get("arguments") {
                Some(serde_json::Value::String(s)) => {
                    // Validate JSON object or wrap
                    if serde_json::from_str::<serde_json::Value>(s)
                        .ok()
                        .map(|jv| jv.is_object())
                        .unwrap_or(false)
                    {
                        s.clone()
                    } else {
                        "{}".to_string()
                    }
                }
                Some(serde_json::Value::Object(m)) => serde_json::Value::Object(m.clone()).to_string(),
                _ => "{}".to_string(),
            };
            return Some(ParsedToolCall {
                id,
                name: fn_name.to_string(),
                arguments_json: args,
            });
        }
    }

    None
}

/// Detect whether `s` ends with a non-empty prefix of `tag` (so we hold back partial `<tool_call>` tags while streaming!).
fn partial_tag_suffix_len(s: &str, tag: &str) -> usize {
    let max_check = s.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_check).rev() {
        if s.is_char_boundary(s.len() - len) && tag.starts_with(&s[s.len() - len..]) {
            return len;
        }
    }
    0
}

/// Hard N-gram token repetition detector: returns true if the tail of `gen_toks` is stuck in a periodic loop!
fn detect_token_loop(gen_toks: &[i32]) -> bool {
    let n = gen_toks.len();
    if n < 24 {
        return false;
    }
    // Check periods p = 1..=128:
    // - Short periods (1..=3): require 12 consecutive repeats (avoids false positives on indented spaces/tables)
    // - Medium/long periods (4..=128): require 4 consecutive exact repeats!
    for p in 1..=128usize {
        let reps = if p <= 3 { 12 } else { 4 };
        if n < p * reps {
            continue;
        }
        let pat = &gen_toks[n - p..n];
        let mut all_match = true;
        for r in 2..=reps {
            if &gen_toks[n - r * p..n - (r - 1) * p] != pat {
                all_match = false;
                break;
            }
        }
        if all_match {
            return true;
        }
    }
    false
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
        status,
        content_type,
        body.len(),
        body
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn send_sse_chunk(stream: &mut TcpStream, chunk: &serde_json::Value) -> bool {
    let line = format!("data: {}\n\n", chunk);
    if stream.write_all(line.as_bytes()).is_err() {
        return false;
    }
    let _ = stream.flush();
    true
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
    let listener =
        TcpListener::bind(&addr).unwrap_or_else(|e| panic!("Failed to bind {}: {}", addr, e));
    println!("\n======================================================================");
    println!("  ViewPort-LM OpenAI-Compatible API Server READY!");
    println!("  Base URL  : http://{}/v1", addr);
    println!("  Model ID  : {}", active_profile.id);
    println!(
        "  Reasoning : {} (supports reasoning_effort: none | low | medium | high)",
        default_effort.as_str()
    );
    println!("  Features  : Native Qwen4 Tool Calling + Repetition Guard + SSE Streaming");
    println!(
        "  Studio / Cursor / Open WebUI: Base URL = http://{}/v1, API Key = viewport-local",
        addr
    );
    println!("======================================================================\n");

    let mut rng_state: u64 = 0x5EED_2026_1207_CAFE;
    let mut req_counter: u64 = 0;

    for incoming in listener.incoming() {
        let Ok(mut stream) = incoming else { continue; };
        let _ = stream.set_nodelay(true);

        // Parse HTTP/1.1 request line + headers + body
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut req_line = String::new();
        if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
            continue;
        }
        let parts: Vec<&str> = req_line.split_whitespace().collect();
        if parts.len() < 2 {
            continue;
        }
        let method = parts[0];
        let path = parts[1].split('?').next().unwrap_or(parts[1]);

        let mut content_len: usize = 0;
        loop {
            let mut hline = String::new();
            let n = reader.read_line(&mut hline).unwrap_or(0);
            if n == 0 || hline == "\r\n" || hline == "\n" {
                break;
            }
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
                "engine": "ViewPort-LM v2.0",
                "active_model": active_profile.id,
                "quality_tier": active_profile.quality_tier,
                "cuda_alloc_gb": (vram_gb * 1000.0).round() / 1000.0,
                "process_ram_gb": (ram_gb * 1000.0).round() / 1000.0,
                "bim_hit_rate_pct": (bim_hit * 100.0).round() / 100.0,
                "kv_page_hit_rate_pct": (kv_hit * 100.0).round() / 100.0,
                "reasoning_effort_supported": ["none", "low", "medium", "high"],
                "tool_calling_supported": true,
            })
            .to_string();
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
                    data.push(ModelCard {
                        id: &p.id,
                        object: "model",
                        created: now,
                        owned_by: "viewport-lm",
                    });
                }
            }
            let body = serde_json::json!({ "object": "list", "data": data }).to_string();
            write_http_response(&mut stream, "200 OK", "application/json", &body);
            continue;
        }

        if method == "POST" && path == "/v1/chat/completions" {
            let mut body_bytes = vec![0u8; content_len];
            if content_len > 0 && reader.read_exact(&mut body_bytes).is_err() {
                write_http_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json",
                    r#"{"error":"incomplete body"}"#,
                );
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
            let max_tokens = req
                .max_completion_tokens
                .or(req.max_tokens)
                .unwrap_or(8192)
                .clamp(1, 32768);
            let temperature = req.temperature.unwrap_or(0.6);
            let top_p = req.top_p.unwrap_or(0.95);
            let top_k = req.top_k.unwrap_or(20);
            let presence_penalty = req.presence_penalty.unwrap_or(0.0);
            let repetition_penalty = req.repetition_penalty.unwrap_or(1.0);
            let do_stream = req.stream.unwrap_or(false);

            let tools_disabled = req
                .tool_choice
                .as_ref()
                .and_then(|v| v.as_str())
                .map(|s| s.eq_ignore_ascii_case("none"))
                .unwrap_or(false);
            let active_tools: Vec<serde_json::Value> = if tools_disabled {
                Vec::new()
            } else {
                req.tools.clone().unwrap_or_default()
            };

            let mut stop_strs: Vec<String> =
                vec!["<|im_end|>".to_string(), "<|endoftext|>".to_string()];
            if let Some(sv) = &req.stop {
                match sv {
                    serde_json::Value::String(s) if !s.is_empty() => stop_strs.push(s.clone()),
                    serde_json::Value::Array(arr) => {
                        for item in arr {
                            if let Some(s) = item.as_str() {
                                if !s.is_empty() {
                                    stop_strs.push(s.to_string());
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }

            let prompt_str = build_qwen4_prompt_ex(&req.messages, &active_tools, effort);
            let prompt_ids = tok.encode(&prompt_str);
            let prompt_tokens = prompt_ids.len();

            let t0 = Instant::now();
            model.reset_cache();
            let first_greedy = model.prefill_tokens_batched(&prompt_ids).unwrap_or(0);
            let use_spec = temperature <= 0.05
                && presence_penalty <= 1e-4
                && (repetition_penalty - 1.0).abs() <= 1e-4;
            let mut next_tok = if use_spec {
                first_greedy
            } else {
                model.sample_from_last_logits_penalized(
                    temperature,
                    top_p,
                    top_k,
                    presence_penalty,
                    repetition_penalty,
                    &[],
                    &mut rng_state,
                )
            };
            let t_prefill = t0.elapsed().as_secs_f64();

            if do_stream {
                let hdr = "HTTP/1.1 200 OK\r\n\
                           Content-Type: text/event-stream\r\n\
                           Cache-Control: no-cache\r\n\
                           Access-Control-Allow-Origin: *\r\n\
                           Connection: close\r\n\r\n";
                if stream.write_all(hdr.as_bytes()).is_err() {
                    continue;
                }
                let _ = stream.flush();
            }

            let mut in_think = effort != ReasoningEffort::None;
            // Always reserve at least 1/3 of max_tokens for actual response / tool calls!
            let max_think = if effort == ReasoningEffort::None {
                0
            } else {
                effort
                    .max_think_tokens()
                    .min((max_tokens * 2) / 3)
                    .max(256.min(max_tokens / 2))
            };
            let mut think_toks = 0usize;
            let mut completion_toks = 0usize;
            let mut full_reasoning = String::new();
            let mut full_content = String::new();
            let mut utf8 = Utf8StreamDecoder::new();
            let mut finish_reason = "length";
            let t_gen = Instant::now();

            // Tool-call streaming parser state
            let mut in_tool_call = false;
            let mut tool_buf = String::new();
            let mut content_hold = String::new();
            let mut parsed_tool_calls: Vec<ParsedToolCall> = Vec::new();
            let mut client_disconnected = false;
            let mut loop_broken = false;

            let max_k = model
                .spec_commit
                .as_ref()
                .map(|c| c.max_b.saturating_sub(1))
                .unwrap_or(0);
            let mut tok_history = prompt_ids.clone();
            tok_history.push(next_tok);
            let mut gen_toks: Vec<i32> = Vec::with_capacity(2048);
            let mut pending: std::collections::VecDeque<i32> = std::collections::VecDeque::new();

            let eos_ids = [tok.eos_id, tok.im_end_id]; // <|endoftext|>, <|im_end|>

            while completion_toks < max_tokens {
                if eos_ids.contains(&next_tok) {
                    finish_reason = "stop";
                    break;
                }
                completion_toks += 1;
                gen_toks.push(next_tok);
                let piece = utf8.push_bytes(&tok.decode_token_bytes(next_tok));

                // Repetition-loop circuit breaker!
                let is_loop = detect_token_loop(&gen_toks);

                // Handle thinking boundary transitions cleanly
                let mut delta_think = String::new();
                let mut raw_content_piece = String::new();
                let mut forced_close = false;

                if in_think {
                    think_toks += 1;
                    if let Some(pos) = piece.find("</think>") {
                        delta_think.push_str(&piece[..pos]);
                        raw_content_piece.push_str(&piece[pos + 8..]);
                        in_think = false;
                    } else if think_toks >= max_think || is_loop {
                        // Gracefully close thinking if effort budget reached or circular thinking detected!
                        if !is_loop {
                            delta_think.push_str(&piece);
                        }
                        in_think = false;
                        pending.clear();
                        let close_ids = tok.encode("\n</think>\n\n");
                        for &cid in &close_ids {
                            tok_history.push(cid);
                            let g = model.forward_token(cid, true).unwrap_or(tok.im_end_id);
                            next_tok = if use_spec {
                                g
                            } else {
                                model.sample_from_last_logits_penalized(
                                    temperature,
                                    top_p,
                                    top_k,
                                    presence_penalty,
                                    repetition_penalty,
                                    &gen_toks,
                                    &mut rng_state,
                                )
                            };
                        }
                        tok_history.push(next_tok);
                        forced_close = true;
                    } else {
                        delta_think.push_str(&piece);
                    }
                } else {
                    if is_loop {
                        loop_broken = true;
                        finish_reason = "stop";
                        break;
                    }
                    raw_content_piece.push_str(&piece);
                }

                if !delta_think.is_empty() {
                    full_reasoning.push_str(&delta_think);
                }

                // Parse <tool_call>...</tool_call> cleanly without leaking XML to delta.content!
                let mut delta_content_emit = String::new();
                let mut newly_parsed_calls: Vec<(usize, ParsedToolCall)> = Vec::new();
                if !raw_content_piece.is_empty() {
                    content_hold.push_str(&raw_content_piece);
                    loop {
                        if in_tool_call {
                            if let Some(end_idx) = content_hold.find("</tool_call>") {
                                tool_buf.push_str(&content_hold[..end_idx]);
                                content_hold.drain(..end_idx + 12);
                                in_tool_call = false;
                                let call_idx = parsed_tool_calls.len();
                                if let Some(tc) = parse_tool_call_block(
                                    &tool_buf,
                                    &active_tools,
                                    req_counter,
                                    call_idx,
                                ) {
                                    newly_parsed_calls.push((call_idx, tc.clone()));
                                    parsed_tool_calls.push(tc);
                                } else {
                                    // Unparseable block -> pass through safely so nothing is lost
                                    delta_content_emit.push_str(&tool_buf);
                                }
                                tool_buf.clear();
                            } else {
                                // Keep tail in case `</tool_call>` is split across tokens
                                let hold = partial_tag_suffix_len(&content_hold, "</tool_call>");
                                let take = content_hold.len() - hold;
                                if take > 0 {
                                    tool_buf.push_str(&content_hold[..take]);
                                    content_hold.drain(..take);
                                }
                                break;
                            }
                        } else if !active_tools.is_empty() {
                            if let Some(start_idx) = content_hold.find("<tool_call>") {
                                if start_idx > 0 {
                                    delta_content_emit.push_str(&content_hold[..start_idx]);
                                }
                                content_hold.drain(..start_idx + 11);
                                in_tool_call = true;
                                tool_buf.clear();
                            } else {
                                let hold = partial_tag_suffix_len(&content_hold, "<tool_call>");
                                let take = content_hold.len() - hold;
                                if take > 0 {
                                    delta_content_emit.push_str(&content_hold[..take]);
                                    content_hold.drain(..take);
                                }
                                break;
                            }
                        } else {
                            delta_content_emit.push_str(&content_hold);
                            content_hold.clear();
                            break;
                        }
                    }
                }

                // Check stop strings in emitted content
                if !delta_content_emit.is_empty() {
                    full_content.push_str(&delta_content_emit);
                    if stop_strs.iter().any(|st| full_content.ends_with(st)) {
                        for st in &stop_strs {
                            if full_content.ends_with(st) {
                                let new_len = full_content.len() - st.len();
                                full_content.truncate(new_len);
                                break;
                            }
                        }
                        finish_reason = "stop";
                        break;
                    }
                }

                if do_stream {
                    if !delta_think.is_empty() || !delta_content_emit.is_empty() {
                        let mut delta_obj = serde_json::Map::new();
                        if !delta_think.is_empty() {
                            delta_obj.insert(
                                "reasoning_content".to_string(),
                                serde_json::Value::String(delta_think),
                            );
                        }
                        if !delta_content_emit.is_empty() {
                            delta_obj.insert(
                                "content".to_string(),
                                serde_json::Value::String(delta_content_emit),
                            );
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
                        if !send_sse_chunk(&mut stream, &chunk) {
                            client_disconnected = true;
                            break;
                        }
                    }
                    for (idx, tc) in &newly_parsed_calls {
                        let tc_chunk = serde_json::json!({
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": idx,
                                        "id": tc.id,
                                        "type": "function",
                                        "function": {
                                            "name": tc.name,
                                            "arguments": tc.arguments_json
                                        }
                                    }]
                                },
                                "finish_reason": serde_json::Value::Null
                            }]
                        });
                        if !send_sse_chunk(&mut stream, &tc_chunk) {
                            client_disconnected = true;
                            break;
                        }
                    }
                    // Keep SSE connection alive & detect client Stop while buffering large tool calls (e.g. HTML file writes)!
                    if in_tool_call && completion_toks % 16 == 0 {
                        if stream.write_all(b": keepalive\n\n").is_err() {
                            client_disconnected = true;
                        } else {
                            let _ = stream.flush();
                        }
                    }
                    if client_disconnected {
                        break;
                    }
                }

                if forced_close {
                    continue;
                }
                if use_spec && max_k >= 3 {
                    if let Some(queued) = pending.pop_front() {
                        next_tok = queued;
                    } else {
                        let ng = crate::suffix_lookup_draft(&tok_history, prompt_ids.len(), max_k);
                        let (acc, bonus) =
                            model.step_render_spec_monotonic(next_tok, max_k, ng.as_deref());
                        for t_id in acc {
                            tok_history.push(t_id);
                            pending.push_back(t_id);
                        }
                        tok_history.push(bonus);
                        pending.push_back(bonus);
                        next_tok = pending.pop_front().unwrap_or(tok.im_end_id);
                    }
                } else {
                    let greedy = model.forward_token(next_tok, true).unwrap_or(tok.im_end_id);
                    next_tok = if use_spec {
                        greedy
                    } else {
                        model.sample_from_last_logits_penalized(
                            temperature,
                            top_p,
                            top_k,
                            presence_penalty,
                            repetition_penalty,
                            &gen_toks,
                            &mut rng_state,
                        )
                    };
                    tok_history.push(next_tok);
                }
            }

            // Flush any trailing held text (outside tool call)
            if !in_tool_call && !content_hold.is_empty() && !client_disconnected {
                full_content.push_str(&content_hold);
                if do_stream {
                    let tail_chunk = serde_json::json!({
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "delta": { "content": content_hold },
                            "finish_reason": serde_json::Value::Null
                        }]
                    });
                    let _ = send_sse_chunk(&mut stream, &tail_chunk);
                }
            }

            if !parsed_tool_calls.is_empty() && finish_reason != "length" {
                finish_reason = "tool_calls";
            }

            let gen_s = t_gen.elapsed().as_secs_f64().max(1e-6);
            println!(
                "[API #{}] model={} effort={} temp={:.2} | prefill={} tok ({:.1} t/s) | gen={} tok ({:.1} t/s) | tools={} | reason={}{}",
                req_counter,
                model_name,
                effort.as_str(),
                temperature,
                prompt_tokens,
                prompt_tokens as f64 / t_prefill.max(1e-6),
                completion_toks,
                completion_toks as f64 / gen_s,
                parsed_tool_calls.len(),
                finish_reason,
                if loop_broken { " [loop-guard]" } else if client_disconnected { " [aborted]" } else { "" }
            );

            if do_stream {
                if !client_disconnected {
                    let end_chunk = serde_json::json!({
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason
                        }],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_toks,
                            "total_tokens": prompt_tokens + completion_toks
                        }
                    });
                    let _ = stream.write_all(
                        format!("data: {}\n\ndata: [DONE]\n\n", end_chunk).as_bytes(),
                    );
                    let _ = stream.flush();
                }
            } else {
                let mut msg_obj = serde_json::Map::new();
                msg_obj.insert("role".to_string(), serde_json::Value::String("assistant".to_string()));
                msg_obj.insert(
                    "reasoning_content".to_string(),
                    if full_reasoning.is_empty() {
                        serde_json::Value::Null
                    } else {
                        serde_json::Value::String(full_reasoning)
                    },
                );
                let trimmed_content = full_content.trim();
                msg_obj.insert(
                    "content".to_string(),
                    if trimmed_content.is_empty() && !parsed_tool_calls.is_empty() {
                        serde_json::Value::Null
                    } else {
                        serde_json::Value::String(trimmed_content.to_string())
                    },
                );
                if !parsed_tool_calls.is_empty() {
                    let tc_json: Vec<serde_json::Value> = parsed_tool_calls
                        .iter()
                        .map(|tc| {
                            serde_json::json!({
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments_json
                                }
                            })
                        })
                        .collect();
                    msg_obj.insert("tool_calls".to_string(), serde_json::Value::Array(tc_json));
                }

                let resp_json = serde_json::json!({
                    "id": chat_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "message": msg_obj,
                        "finish_reason": finish_reason
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_toks,
                        "total_tokens": prompt_tokens + completion_toks
                    }
                })
                .to_string();
                write_http_response(&mut stream, "200 OK", "application/json", &resp_json);
            }
            continue;
        }

        write_http_response(
            &mut stream,
            "404 Not Found",
            "application/json",
            r#"{"error":"Endpoint not found. Use GET /v1/models or POST /v1/chat/completions"}"#,
        );
    }
}
