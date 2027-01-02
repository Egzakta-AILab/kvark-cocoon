//! Native Anthropic Messages API (`POST /v1/messages`) adapter for `cocoon-serve`.
//!
//! Enables Claude Code and Anthropic SDK clients to connect directly to Kvark Cocoon
//! (single-stream and batched serving) without an external proxy or translation gateway.
//! Preserves exact prompt formatting, thinking separation, tool calling, stop sequences,
//! and deterministic sampling through the shared `ParsedChatReq` pipeline.

use crate::{
    apply_stop_strings, parse_mode, unix_secs, write_chunk, ParsedChatReq, NEXT_REQ_SEQ,
};
use cocoon_engine::olmoe::DecodeMode;
use cocoon_engine::sampling::SampleSpec;
use cocoon_format::json::{escape_json_str, parse_json, JsonValue};
use cocoon_tok::{BpeTokenizer, ChatMessage, ChatToolCall, RichChatMessage, ToolChoice, ToolDef};
use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::Ordering;

/// Format an Anthropic-shaped error JSON payload.
pub fn format_anthropic_error_json(err_type: &str, msg: &str) -> String {
    format!(
        "{{\"type\":\"error\",\"error\":{{\"type\":{},\"message\":{}}}}}",
        escape_json_str(err_type),
        escape_json_str(msg)
    )
}

fn extract_anthropic_text_blocks_checked(val: Option<&JsonValue>) -> Result<String, &'static str> {
    match val {
        None | Some(JsonValue::Null) => Ok(String::new()),
        Some(JsonValue::String(s)) => Ok(s.clone()),
        Some(JsonValue::Array(arr)) => {
            let mut out = String::new();
            for item in arr {
                let btype = item.get("type").and_then(|v| v.as_str()).unwrap_or("text");
                if matches!(btype, "image" | "image_url" | "document" | "audio" | "video") {
                    return Err("multimodal image/document content blocks are not supported");
                }
                if btype == "text" {
                    if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                        out.push_str(t);
                    }
                }
            }
            Ok(out)
        }
        _ => Err("content block must be a string or array"),
    }
}

/// Parse an Anthropic `POST /v1/messages` JSON body into the shared `ParsedChatReq`
/// using `DEFAULT_MAX_TOKENS_LIMIT` as the upper bound on `max_tokens`.
pub fn parse_anthropic_messages_request(
    json: &JsonValue,
    tok: &BpeTokenizer,
    default_max: usize,
    default_temp: f32,
    default_mode: DecodeMode,
    default_think: Option<usize>,
    thinking_answer_reserve: usize,
) -> Result<ParsedChatReq, &'static str> {
    parse_anthropic_messages_request_with_defaults(
        json,
        tok,
        default_max,
        super::DEFAULT_MAX_TOKENS_LIMIT,
        super::SamplingDefaults {
            temperature: default_temp,
            ..super::SamplingDefaults::default()
        },
        default_mode,
        default_think,
        thinking_answer_reserve,
    )
}

/// Parse an Anthropic `POST /v1/messages` JSON body into the shared `ParsedChatReq`,
/// enforcing `1 <= max_tokens <= max_tokens_limit`.
#[allow(clippy::too_many_arguments)]
pub fn parse_anthropic_messages_request_with_limit(
    json: &JsonValue,
    tok: &BpeTokenizer,
    default_max: usize,
    max_tokens_limit: usize,
    default_temp: f32,
    default_mode: DecodeMode,
    default_think: Option<usize>,
    thinking_answer_reserve: usize,
) -> Result<ParsedChatReq, &'static str> {
    parse_anthropic_messages_request_with_defaults(
        json,
        tok,
        default_max,
        max_tokens_limit,
        super::SamplingDefaults {
            temperature: default_temp,
            ..super::SamplingDefaults::default()
        },
        default_mode,
        default_think,
        thinking_answer_reserve,
    )
}

/// Parse an Anthropic `POST /v1/messages` JSON body with explicit `SamplingDefaults`
/// (`generation_config.json` / CLI fallback) and strict 400 rejection of unsupported inputs.
#[allow(clippy::too_many_arguments)]
pub fn parse_anthropic_messages_request_with_defaults(
    json: &JsonValue,
    tok: &BpeTokenizer,
    default_max: usize,
    max_tokens_limit: usize,
    sampling_defaults: super::SamplingDefaults,
    default_mode: DecodeMode,
    default_think: Option<usize>,
    thinking_answer_reserve: usize,
) -> Result<ParsedChatReq, &'static str> {
    super::validate_supported_request_params(json)?;
    let mut rich_messages = Vec::new();
    let mut plain_messages = Vec::new();

    // Optional top-level `system` (string or array of `{type:"text", text:"..."}` blocks).
    if let Some(sys_val) = json.get("system") {
        let sys_text = extract_anthropic_text_blocks_checked(Some(sys_val))?;
        if !sys_text.is_empty() {
            plain_messages.push(ChatMessage {
                role: "system".to_string(),
                content: sys_text.clone(),
            });
            rich_messages.push(RichChatMessage {
                role: "system".to_string(),
                content: sys_text,
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
            });
        }
    }

    if let Some(arr) = json.get("messages").and_then(|v| v.as_arr()) {
        for m in arr {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            match m.get("content") {
                Some(JsonValue::String(s)) => {
                    plain_messages.push(ChatMessage {
                        role: role.to_string(),
                        content: s.clone(),
                    });
                    rich_messages.push(RichChatMessage {
                        role: role.to_string(),
                        content: s.clone(),
                        reasoning_content: None,
                        tool_calls: Vec::new(),
                        tool_call_id: None,
                        name: None,
                    });
                }
                Some(JsonValue::Array(blocks)) => {
                    let mut text_parts = String::new();
                    let mut thinking_parts = String::new();
                    let mut tool_calls = Vec::new();
                    let mut tool_results: Vec<(String, String)> = Vec::new();

                    for (bidx, blk) in blocks.iter().enumerate() {
                        let btype = blk.get("type").and_then(|v| v.as_str()).unwrap_or("text");
                        match btype {
                            "text" => {
                                if let Some(t) = blk.get("text").and_then(|v| v.as_str()) {
                                    if !text_parts.is_empty() && !t.is_empty() {
                                        text_parts.push('\n');
                                    }
                                    text_parts.push_str(t);
                                }
                            }
                            "image" | "image_url" | "document" | "audio" | "video" => {
                                return Err("multimodal image/document content blocks are not supported");
                            }
                            "tool_use" => {
                                let id = blk
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .map(|s| s.to_string())
                                    .unwrap_or_else(|| format!("toolu_prev_{bidx}"));
                                let name = blk
                                    .get("name")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_string();
                                let arguments = match blk.get("input") {
                                    Some(JsonValue::String(s)) => s.clone(),
                                    Some(other) => other.to_json_string(),
                                    None => "{}".to_string(),
                                };
                                if !name.is_empty() {
                                    tool_calls.push(ChatToolCall {
                                        id,
                                        name,
                                        arguments,
                                    });
                                }
                            }
                            "tool_result" => {
                                let tool_use_id = blk
                                    .get("tool_use_id")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_string();
                                let res_text = extract_anthropic_text_blocks_checked(blk.get("content"))?;
                                tool_results.push((tool_use_id, res_text));
                            }
                            "thinking" => {
                                if let Some(t) = blk.get("thinking").and_then(|v| v.as_str()) {
                                    if !thinking_parts.is_empty() && !t.is_empty() {
                                        thinking_parts.push('\n');
                                    }
                                    thinking_parts.push_str(t);
                                }
                            }
                            "redacted_thinking" => {}
                            _ => {}
                        }
                    }

                    // Emit tool_result blocks as `role="tool"` turns, preserving turn order.
                    for (tid, res_text) in tool_results {
                        plain_messages.push(ChatMessage {
                            role: "tool".to_string(),
                            content: res_text.clone(),
                        });
                        rich_messages.push(RichChatMessage {
                            role: "tool".to_string(),
                            content: res_text,
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                            tool_call_id: if tid.is_empty() { None } else { Some(tid) },
                            name: None,
                        });
                    }

                    if !text_parts.is_empty() || !tool_calls.is_empty() || !thinking_parts.is_empty() {
                        plain_messages.push(ChatMessage {
                            role: role.to_string(),
                            content: text_parts.clone(),
                        });
                        rich_messages.push(RichChatMessage {
                            role: role.to_string(),
                            content: text_parts,
                            reasoning_content: if thinking_parts.is_empty() {
                                None
                            } else {
                                Some(thinking_parts)
                            },
                            tool_calls,
                            tool_call_id: None,
                            name: None,
                        });
                    }
                }
                _ => {}
            }
        }
    }

    if rich_messages.is_empty() {
        return Err("messages: field required and must be non-empty");
    }

    // Convert Anthropic tools `{name, description, input_schema}` into ToolDef JSON.
    let mut tools = Vec::new();
    if let Some(arr) = json.get("tools").and_then(|v| v.as_arr()) {
        for t in arr {
            let name = t
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if name.is_empty() {
                continue;
            }
            let desc = t
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let params_json = t
                .get("input_schema")
                .map(|v| v.to_json_string())
                .unwrap_or_else(|| "{\"type\":\"object\",\"properties\":{}}".to_string());
            let raw_json = format!(
                "{{\"type\":\"function\",\"function\":{{\"name\":{},\"description\":{},\"parameters\":{params_json}}}}}",
                escape_json_str(&name),
                escape_json_str(desc),
            );
            tools.push(ToolDef { name, raw_json });
        }
    }

    let tool_choice = match json.get("tool_choice") {
        Some(JsonValue::Object(_)) => {
            let tc_type = json
                .get("tool_choice")
                .and_then(|v| v.get("type"))
                .and_then(|v| v.as_str())
                .unwrap_or("auto");
            match tc_type {
                "none" => ToolChoice::None,
                "any" => ToolChoice::Required,
                "tool" => json
                    .get("tool_choice")
                    .and_then(|v| v.get("name"))
                    .and_then(|v| v.as_str())
                    .map(|n| ToolChoice::Named(n.to_string()))
                    .unwrap_or(ToolChoice::Auto),
                _ => ToolChoice::Auto,
            }
        }
        Some(JsonValue::String(s)) => match s.as_str() {
            "none" => ToolChoice::None,
            "any" | "required" => ToolChoice::Required,
            _ => ToolChoice::Auto,
        },
        _ => ToolChoice::Auto,
    };

    // Anthropic `thinking: {type: "enabled", budget_tokens: N}` or `{type: "disabled"}`.
    let mut reasoning_effort: Option<String> = None;
    let mut req_think_budget: Option<usize> = None;
    if let Some(th) = json.get("thinking") {
        match th.get("type").and_then(|v| v.as_str()) {
            Some("disabled") => {
                reasoning_effort = Some("off".to_string());
            }
            Some("enabled") => {
                req_think_budget = th
                    .get("budget_tokens")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .filter(|&v| v > 0);
            }
            _ => {}
        }
    }

    let stream_sse = json.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let max_new = super::validate_max_tokens_value(
        json.get("max_tokens"),
        default_max,
        max_tokens_limit,
    )?;
    let temperature = json
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map(|v| (v as f32).max(0.0))
        .unwrap_or(sampling_defaults.temperature);
    let top_p = json
        .get("top_p")
        .and_then(|v| v.as_f64())
        .map(|v| (v as f32).clamp(0.0, 1.0))
        .unwrap_or(sampling_defaults.top_p);
    let top_k = json
        .get("top_k")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(sampling_defaults.top_k);
    let seed = json
        .get("seed")
        .and_then(|v| v.as_u64())
        .unwrap_or_else(|| {
            if temperature <= 0.0 {
                42
            } else {
                let seq = NEXT_REQ_SEQ.fetch_add(1, Ordering::Relaxed);
                unix_secs().wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seq
            }
        });

    let think_budget = req_think_budget
        .or_else(|| {
            json.get("thinking_token_budget")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .filter(|&v| v > 0)
        })
        .or(default_think)
        .or_else(|| {
            if thinking_answer_reserve > 0 && max_new > 128 {
                let eff_res = thinking_answer_reserve.min(max_new / 4).max(64);
                if max_new > eff_res + 64 {
                    Some(max_new - eff_res)
                } else {
                    None
                }
            } else {
                None
            }
        });

    let mut stop_strings = Vec::new();
    if let Some(arr) = json.get("stop_sequences").and_then(|v| v.as_arr()) {
        for item in arr {
            if let Some(s) = item.as_str() {
                if !s.is_empty() {
                    stop_strings.push(s.to_string());
                }
            }
        }
    }

    let mode = json
        .get("mode")
        .and_then(|v| v.as_str())
        .map(parse_mode)
        .unwrap_or(default_mode);

    let has_tools = !tools.is_empty() && tool_choice != ToolChoice::None;
    let prompt_str = tok
        .format_chat_prompt_with_tools(
            &rich_messages,
            &tools,
            &tool_choice,
            reasoning_effort.as_deref(),
            true,
        )
        .map_err(|_| {
            "unsupported or unrecognized chat template for loaded tokenizer (supported: qwen4, gemma4, inkling2, qwen38_chatml, qwen35_chatml, deepseek_v41, olmoe); refusing silent fallback"
        })?;
    let prompt_ids = tok.encode(&prompt_str);
    let chat_eos_id = tok.token_to_id("<|im_end|>").or(tok.eos_id).unwrap_or(248046);
    let reusable_prefix_len =
        cocoon_engine::blocks::prefix_index::reusable_prefix_end_pos(&prompt_ids, chat_eos_id);
    let prior_ids_opt: Option<Vec<u32>> = if rich_messages.len() >= 2 {
        let pref_str = tok
            .format_chat_prompt_with_tools(
                &rich_messages[..rich_messages.len() - 1],
                &tools,
                &tool_choice,
                reasoning_effort.as_deref(),
                false,
            )
            .map_err(|_| {
                "unsupported or unrecognized chat template for loaded tokenizer (supported: qwen4, gemma4, inkling2, qwen38_chatml, qwen35_chatml, deepseek_v41, olmoe); refusing silent fallback"
            })?;
        Some(tok.encode(&pref_str))
    } else {
        None
    };
    let prefix_snap_target = cocoon_engine::blocks::prefix_index::choose_chat_prefix_snap_target(
        &prompt_ids,
        chat_eos_id,
        prior_ids_opt.as_deref(),
        64,
        4096,
    );

    Ok(ParsedChatReq {
        plain_messages,
        has_tools,
        tools,
        stream_sse,
        include_usage: true,
        return_token_ids: false,
        max_new,
        sample_spec: SampleSpec {
            temperature,
            top_p,
            top_k,
            seed,
            want_logprobs: false,
            top_logprobs: 0,
            ..SampleSpec::default()
        },
        think_budget,
        stop_strings,
        mode,
        prompt_ids,
        prefix_snap_target,
        reusable_prefix_len,
        n_choices: 1,
        echo: false,
        raw_prompt_text: String::new(),
        logit_bias: Vec::new(),
        response_format: None,
    })
}

/// Map internal finish reasons (`stop`, `length`, `tool_calls`, `stop_sequence`) to Anthropic `stop_reason`.
pub fn map_anthropic_stop_reason(finish_reason: &str, hit_stop_seq: bool, has_tool_calls: bool) -> &'static str {
    if has_tool_calls || finish_reason == "tool_calls" {
        "tool_use"
    } else if hit_stop_seq {
        "stop_sequence"
    } else if finish_reason == "length" {
        "max_tokens"
    } else {
        "end_turn"
    }
}

fn normalized_tool_input_json(arguments: &str) -> String {
    match parse_json(arguments) {
        Ok(JsonValue::Object(_)) => arguments.trim().to_string(),
        _ => "{}".to_string(),
    }
}

/// Format a non-streaming Anthropic `POST /v1/messages` response JSON body.
#[allow(clippy::too_many_arguments)]
pub fn format_anthropic_message_json(
    msg_id: &str,
    model_name: &str,
    reasoning: Option<&str>,
    visible_text: &str,
    tool_calls: &[ChatToolCall],
    stop_reason: &str,
    stop_sequence: Option<&str>,
    input_tokens: usize,
    output_tokens: usize,
    cache_read_input_tokens: usize,
    extra_fields: &str,
) -> String {
    let mut blocks: Vec<String> = Vec::new();
    if let Some(rea) = reasoning {
        if !rea.is_empty() {
            blocks.push(format!(
                "{{\"type\":\"thinking\",\"thinking\":{}}}",
                escape_json_str(rea)
            ));
        }
    }
    if !visible_text.is_empty() || (tool_calls.is_empty() && blocks.is_empty()) {
        blocks.push(format!(
            "{{\"type\":\"text\",\"text\":{}}}",
            escape_json_str(visible_text)
        ));
    }
    for (idx, tc) in tool_calls.iter().enumerate() {
        let tid = if tc.id.is_empty() {
            format!("toolu_cocoon_{idx}")
        } else {
            tc.id.clone()
        };
        let input_obj = normalized_tool_input_json(&tc.arguments);
        blocks.push(format!(
            "{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{input_obj}}}",
            escape_json_str(&tid),
            escape_json_str(&tc.name),
        ));
    }
    let stop_seq_json = match stop_sequence {
        Some(s) => escape_json_str(s),
        None => "null".to_string(),
    };
    format!(
        "{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[{}],\
         \"stop_reason\":{},\"stop_sequence\":{stop_seq_json},\
         \"usage\":{{\"input_tokens\":{input_tokens},\"output_tokens\":{output_tokens},\"cache_read_input_tokens\":{cache_read_input_tokens}}}{extra_fields}}}",
        escape_json_str(msg_id),
        escape_json_str(model_name),
        blocks.join(","),
        escape_json_str(stop_reason),
    )
}

/// Find the earliest matching stop sequence and return `(trimmed_text, matched_stop_seq)`.
pub fn apply_anthropic_stop_sequences(text: &str, stops: &[String]) -> (String, Option<String>) {
    let (trimmed, hit) = apply_stop_strings(text, stops);
    if !hit {
        return (trimmed, None);
    }
    let tail = &text[trimmed.len()..];
    for s in stops {
        if !s.is_empty() && tail.starts_with(s.as_str()) {
            return (trimmed, Some(s.clone()));
        }
    }
    (trimmed, None)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveBlock {
    None,
    Thinking,
    Text,
}

/// Stateful Anthropic Messages API SSE frame writer shared by single-stream and batched servers.
pub struct AnthropicSseState {
    next_index: usize,
    active: ActiveBlock,
    active_index: usize,
}

impl AnthropicSseState {
    pub fn start(
        stream: &mut TcpStream,
        msg_id: &str,
        model_name: &str,
        input_tokens: usize,
        cache_read_input_tokens: usize,
    ) -> Option<Self> {
        let ev = format!(
            "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{input_tokens},\"output_tokens\":0,\"cache_read_input_tokens\":{cache_read_input_tokens}}}}}}}\n\n",
            escape_json_str(msg_id),
            escape_json_str(model_name),
        );
        if !write_chunk(stream, &ev) {
            return None;
        }
        Some(Self {
            next_index: 0,
            active: ActiveBlock::None,
            active_index: 0,
        })
    }

    fn close_active(&mut self, stream: &mut TcpStream) -> bool {
        if self.active == ActiveBlock::None {
            return true;
        }
        let idx = self.active_index;
        self.active = ActiveBlock::None;
        let ev = format!(
            "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{idx}}}\n\n"
        );
        write_chunk(stream, &ev)
    }

    pub fn emit_thinking(&mut self, stream: &mut TcpStream, piece: &str) -> bool {
        if piece.is_empty() {
            return true;
        }
        if self.active != ActiveBlock::Thinking {
            if !self.close_active(stream) {
                return false;
            }
            let idx = self.next_index;
            self.next_index += 1;
            self.active = ActiveBlock::Thinking;
            self.active_index = idx;
            let start = format!(
                "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{idx},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}\n\n"
            );
            if !write_chunk(stream, &start) {
                return false;
            }
        }
        let ev = format!(
            "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":{}}}}}\n\n",
            self.active_index,
            escape_json_str(piece),
        );
        write_chunk(stream, &ev)
    }

    pub fn emit_text(&mut self, stream: &mut TcpStream, piece: &str) -> bool {
        if piece.is_empty() {
            return true;
        }
        if self.active != ActiveBlock::Text {
            if !self.close_active(stream) {
                return false;
            }
            let idx = self.next_index;
            self.next_index += 1;
            self.active = ActiveBlock::Text;
            self.active_index = idx;
            let start = format!(
                "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{idx},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n"
            );
            if !write_chunk(stream, &start) {
                return false;
            }
        }
        let ev = format!(
            "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{{\"type\":\"text_delta\",\"text\":{}}}}}\n\n",
            self.active_index,
            escape_json_str(piece),
        );
        write_chunk(stream, &ev)
    }

    pub fn emit_tool_calls(&mut self, stream: &mut TcpStream, calls: &[ChatToolCall]) -> bool {
        if calls.is_empty() {
            return true;
        }
        if !self.close_active(stream) {
            return false;
        }
        for (i, tc) in calls.iter().enumerate() {
            let idx = self.next_index;
            self.next_index += 1;
            let tid = if tc.id.is_empty() {
                format!("toolu_cocoon_{i}")
            } else {
                tc.id.clone()
            };
            let start = format!(
                "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{idx},\"content_block\":{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{{}}}}}}\n\n",
                escape_json_str(&tid),
                escape_json_str(&tc.name),
            );
            if !write_chunk(stream, &start) {
                return false;
            }
            let input_json = normalized_tool_input_json(&tc.arguments);
            let delta = format!(
                "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{idx},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{}}}}}\n\n",
                escape_json_str(&input_json),
            );
            if !write_chunk(stream, &delta) {
                return false;
            }
            let stop = format!(
                "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{idx}}}\n\n"
            );
            if !write_chunk(stream, &stop) {
                return false;
            }
        }
        true
    }

    pub fn finish(
        self,
        stream: &mut TcpStream,
        stop_reason: &str,
        stop_sequence: Option<&str>,
        output_tokens: usize,
    ) {
        self.finish_with_usage(stream, stop_reason, stop_sequence, 0, output_tokens, 0);
    }

    pub fn finish_with_usage(
        mut self,
        stream: &mut TcpStream,
        stop_reason: &str,
        stop_sequence: Option<&str>,
        input_tokens: usize,
        output_tokens: usize,
        cache_read_input_tokens: usize,
    ) {
        let _ = self.close_active(stream);
        let stop_seq_json = match stop_sequence {
            Some(s) => escape_json_str(s),
            None => "null".to_string(),
        };
        let usage_json = if input_tokens > 0 || cache_read_input_tokens > 0 {
            format!(
                "{{\"input_tokens\":{input_tokens},\"output_tokens\":{output_tokens},\"cache_read_input_tokens\":{cache_read_input_tokens}}}"
            )
        } else {
            format!("{{\"output_tokens\":{output_tokens}}}")
        };
        let end_ev = format!(
            "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":{},\"stop_sequence\":{stop_seq_json}}},\"usage\":{usage_json}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
            escape_json_str(stop_reason),
        );
        let _ = write_chunk(stream, &end_ev);
        let _ = stream.write_all(b"0\r\n\r\n");
        let _ = stream.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::net::TcpListener;

    fn mini_tok() -> BpeTokenizer {
        BpeTokenizer::from_json_str(
            r#"{"model":{"vocab":{"hello":0,"world":1,"system":2,"user":3,"a":4," ":5,"<|im_start|>":6,"<|im_end|>":7},"merges":[]},"added_tokens":[{"id":6,"content":"<|im_start|>","special":true},{"id":7,"content":"<|im_end|>","special":true}]}"#,
        )
        .unwrap()
    }

    #[test]
    fn parse_anthropic_request_handles_system_thinking_tools_and_stops() {
        let tok = mini_tok();
        let body = r#"{
            "model": "qwen4-35b-a3b",
            "max_tokens": 512,
            "system": [{"type": "text", "text": "Be concise."}],
            "temperature": 0.0,
            "top_k": 20,
            "stop_sequences": ["END_NOW"],
            "thinking": {"type": "enabled", "budget_tokens": 256},
            "tools": [
                {
                    "name": "read_file",
                    "description": "Read a file",
                    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}
                }
            ],
            "tool_choice": {"type": "auto"},
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hello"}]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "plan"},
                    {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "a.txt"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "world"}
                ]}
            ]
        }"#;
        let json = parse_json(body).unwrap();
        let req = parse_anthropic_messages_request(
            &json,
            &tok,
            128,
            0.0,
            DecodeMode::ExactK1,
            None,
            0,
        )
        .unwrap();
        assert_eq!(req.max_new, 512);
        assert_eq!(req.think_budget, Some(256));
        assert_eq!(req.stop_strings, vec!["END_NOW".to_string()]);
        assert!(req.has_tools);
        assert_eq!(req.tools.len(), 1);
        assert_eq!(req.tools[0].name, "read_file");
        assert_eq!(req.plain_messages[0].role, "system");
        assert_eq!(req.plain_messages[0].content, "Be concise.");
        assert!(req.plain_messages.iter().any(|m| m.role == "tool" && m.content == "world"));
    }

    #[test]
    fn format_anthropic_response_json_roundtrips_cleanly() {
        let calls = vec![ChatToolCall {
            id: "toolu_abc".to_string(),
            name: "run_cmd".to_string(),
            arguments: r#"{"cmd":"ls"}"#.to_string(),
        }];
        let out = format_anthropic_message_json(
            "msg_cocoon_1",
            "qwen4",
            Some("checking files"),
            "Running command.",
            &calls,
            "tool_use",
            None,
            120,
            34,
            64,
            "",
        );
        let parsed = parse_json(&out).unwrap();
        assert_eq!(parsed.get("type").and_then(|v| v.as_str()), Some("message"));
        assert_eq!(parsed.get("stop_reason").and_then(|v| v.as_str()), Some("tool_use"));
        let content = parsed.get("content").and_then(|v| v.as_arr()).unwrap();
        assert_eq!(content.len(), 3);
        assert_eq!(content[0].get("type").and_then(|v| v.as_str()), Some("thinking"));
        assert_eq!(content[1].get("type").and_then(|v| v.as_str()), Some("text"));
        assert_eq!(content[2].get("type").and_then(|v| v.as_str()), Some("tool_use"));
        assert_eq!(
            content[2]
                .get("input")
                .and_then(|v| v.get("cmd"))
                .and_then(|v| v.as_str()),
            Some("ls")
        );
        assert_eq!(
            parsed
                .get("usage")
                .and_then(|u| u.get("cache_read_input_tokens"))
                .and_then(|v| v.as_u64()),
            Some(64)
        );
    }

    #[test]
    fn anthropic_sse_writer_emits_valid_monotonic_event_stream() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let reader_thread = std::thread::spawn(move || {
            let mut c = TcpStream::connect(addr).unwrap();
            let mut buf = String::new();
            let _ = c.read_to_string(&mut buf);
            buf
        });
        let (mut srv, _) = listener.accept().unwrap();
        let mut sse = AnthropicSseState::start(&mut srv, "msg_cocoon_9", "qwen4", 42, 0).unwrap();
        assert!(sse.emit_thinking(&mut srv, "step 1"));
        assert!(sse.emit_text(&mut srv, "hello "));
        assert!(sse.emit_text(&mut srv, "world"));
        sse.finish(&mut srv, "end_turn", None, 12);
        drop(srv);

        let raw = reader_thread.join().unwrap();
        assert!(raw.contains("event: message_start\n"));
        assert!(raw.contains("\"type\":\"thinking_delta\""));
        assert!(raw.contains("\"type\":\"text_delta\""));
        assert!(raw.contains("event: message_delta\n"));
        assert!(raw.contains("event: message_stop\n"));
        // Verify every `data: ...` payload is valid JSON.
        let mut data_count = 0usize;
        for line in raw.lines() {
            if let Some(payload) = line.strip_prefix("data: ") {
                parse_json(payload).expect("valid SSE JSON payload");
                data_count += 1;
            }
        }
        assert!(data_count >= 9, "expected >=9 SSE data frames, got {data_count}");
    }

    #[test]
    fn brief_b3_anthropic_rejects_image_and_document_blocks_and_reports_cached_usage() {
        let tok = mini_tok();
        let img_body = r#"{
            "model": "qwen4",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
            ]}]
        }"#;
        let j_img = parse_json(img_body).unwrap();
        assert!(
            parse_anthropic_messages_request(&j_img, &tok, 64, 0.0, DecodeMode::ExactK1, None, 0).is_err(),
            "Anthropic image block must be rejected with 400"
        );

        let doc_body = r#"{
            "model": "qwen4",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [
                {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "AAAA"}}
            ]}]
        }"#;
        let j_doc = parse_json(doc_body).unwrap();
        assert!(
            parse_anthropic_messages_request(&j_doc, &tok, 64, 0.0, DecodeMode::ExactK1, None, 0).is_err(),
            "Anthropic document block must be rejected with 400"
        );

        // Verify Anthropic SSE reports real non-zero cache_read_input_tokens in message_start & message_delta
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let reader_thread = std::thread::spawn(move || {
            let mut c = TcpStream::connect(addr).unwrap();
            let mut buf = String::new();
            let _ = c.read_to_string(&mut buf);
            buf
        });
        let (mut srv, _) = listener.accept().unwrap();
        let mut sse = AnthropicSseState::start(&mut srv, "msg_cocoon_cache", "qwen4", 290, 1024).unwrap();
        assert!(sse.emit_text(&mut srv, "ok"));
        sse.finish_with_usage(&mut srv, "end_turn", None, 290, 5, 1024);
        drop(srv);

        let raw = reader_thread.join().unwrap();
        assert!(raw.contains("\"input_tokens\":290"), "expected uncached input_tokens=290: {raw}");
        assert!(raw.contains("\"cache_read_input_tokens\":1024"), "expected cache_read_input_tokens=1024: {raw}");
    }
}
