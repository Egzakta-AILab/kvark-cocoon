//! Exact Muse-Glimmer-1.5-30B chat template formatter and channel-scoped ATEM
//! reasoning + tool-call parser (streaming and non-streaming).
//!
//! Matches HuggingFace `chat_template.jinja` and vLLM `MuseGlimmerReasoningParser`
//! / `MuseGlimmerToolParser` with zero external dependencies.

use crate::{
    encode_param_value_as_json, lookup_param_schema_type, maybe_normalize_tool_name,
    ChatMessage, ChatToolCall, RichChatMessage, ToolChoice, ToolDef, ToolNameNormalization,
};
use cocoon_format::json::{escape_json_str, parse_json, JsonValue};
use std::time::{SystemTime, UNIX_EPOCH};

const STRUCTURAL_MARKERS: &[&str] = &["<|eom|>", "<|eot|>", "<|start|>", "<|message|>"];

/// Escape control sequences in caller-supplied text identically to `chat_template.jinja::esc`.
pub fn muse_esc(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn muse_esc_header(s: &str) -> String {
    muse_esc(s).replace(['\r', '\n'], " ")
}

fn muse_esc_attr(s: &str) -> String {
    muse_esc_header(s)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Format a `JsonValue` in Python `json.dumps` style (`": "` and `", "`) to match Jinja `| tojson`.
pub fn to_py_json_string(v: &JsonValue) -> String {
    match v {
        JsonValue::Null => "null".to_string(),
        JsonValue::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        JsonValue::Number(n) => {
            if n.is_finite() && n.fract() == 0.0 && n.abs() < 1e15 {
                format!("{}", *n as i64)
            } else {
                format!("{n}")
            }
        }
        JsonValue::String(s) => escape_json_str(s),
        JsonValue::Array(arr) => {
            let mut out = String::from("[");
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&to_py_json_string(item));
            }
            out.push(']');
            out
        }
        JsonValue::Object(map) => {
            let mut out = String::from("{");
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&escape_json_str(k));
                out.push_str(": ");
                out.push_str(&to_py_json_string(val));
            }
            out.push('}');
            out
        }
    }
}

/// Extract top-level key-value pairs of a JSON object preserving original source key order.
/// Falls back to `None` if `src` is not a valid JSON object.
fn parse_json_object_ordered(src: &str) -> Option<Vec<(String, JsonValue)>> {
    let b = src.as_bytes();
    let mut i = 0usize;
    let skip_ws = |idx: &mut usize| {
        while *idx < b.len() && matches!(b[*idx], b' ' | b'\t' | b'\r' | b'\n') {
            *idx += 1;
        }
    };
    let skip_string = |idx: &mut usize| -> Option<usize> {
        if *idx >= b.len() || b[*idx] != b'"' {
            return None;
        }
        *idx += 1;
        while *idx < b.len() {
            match b[*idx] {
                b'\\' => *idx += 2,
                b'"' => {
                    *idx += 1;
                    return Some(*idx);
                }
                _ => *idx += 1,
            }
        }
        None
    };
    skip_ws(&mut i);
    if i >= b.len() || b[i] != b'{' {
        return None;
    }
    i += 1;
    let mut out = Vec::new();
    skip_ws(&mut i);
    if i < b.len() && b[i] == b'}' {
        return Some(out);
    }
    while i < b.len() {
        skip_ws(&mut i);
        let ks = i;
        let ke = skip_string(&mut i)?;
        let key = match parse_json(&src[ks..ke]).ok()? {
            JsonValue::String(s) => s,
            _ => return None,
        };
        skip_ws(&mut i);
        if i >= b.len() || b[i] != b':' {
            return None;
        }
        i += 1;
        skip_ws(&mut i);
        let vs = i;
        let mut depth = 0i32;
        while i < b.len() {
            match b[i] {
                b'"' => {
                    skip_string(&mut i)?;
                }
                b'{' | b'[' => {
                    depth += 1;
                    i += 1;
                }
                b'}' | b']' => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                    i += 1;
                }
                b',' if depth == 0 => break,
                _ => i += 1,
            }
        }
        let val = parse_json(src[vs..i].trim()).ok()?;
        out.push((key, val));
        skip_ws(&mut i);
        if i < b.len() && b[i] == b',' {
            i += 1;
            continue;
        }
        if i < b.len() && b[i] == b'}' {
            return Some(out);
        }
        return None;
    }
    None
}

/// Howard Hinnant civil-from-days UTC `YYYY-MM-DD` (zero external crates).
pub fn current_utc_date_ymd() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let z = (secs / 86_400) as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = if m <= 2 { y + 1 } else { y };
    format!("{yr:04}-{m:02}-{d:02}")
}

fn effort_to_strength(reasoning_effort: Option<&str>) -> u32 {
    match reasoning_effort.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("low") => 8,
        Some("medium") => 32,
        Some("high") => 256,
        Some("xhigh") | None => 512,
        _ => 512,
    }
}

fn render_fn_line(name: &str, fn_val: &JsonValue, deferred: bool) -> String {
    let desc = fn_val
        .get("description")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if deferred {
        let d = format!("{desc} [deferred: use tool_search to load full schema]");
        return format!(
            "\n{{\"name\": {}, \"description\": {}, \"defer_loading\": true}}",
            muse_esc(&escape_json_str(name)),
            muse_esc(&escape_json_str(&d)),
        );
    }
    let p_str = match fn_val.get("parameters") {
        Some(JsonValue::Object(map)) if map.is_empty() => {
            "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string()
        }
        Some(p @ JsonValue::Object(map)) if !map.contains_key("additionalProperties") => {
            let mut s = to_py_json_string(p);
            if s.ends_with('}') {
                s.pop();
                s.push_str(", \"additionalProperties\": false}");
            }
            s
        }
        Some(p @ JsonValue::Object(_)) => to_py_json_string(p),
        _ => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string(),
    };
    format!(
        "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
        muse_esc(&escape_json_str(name)),
        muse_esc(&escape_json_str(desc)),
        muse_esc(&p_str),
    )
}

fn render_tool_defs(tools: &[ToolDef]) -> String {
    let mut out = String::new();
    out.push_str("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    out.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    out.push_str("Here are the functions available in JSONSchema format:\n");

    let mut meta = String::new();
    let mut fns = String::new();
    let mut loose = false;

    for td in tools {
        if let Ok(jv) = parse_json(&td.raw_json) {
            let is_ns = jv.get("type").and_then(|v| v.as_str()) == Some("namespace");
            if is_ns {
                let ns_name = jv.get("name").and_then(|v| v.as_str()).unwrap_or(&td.name);
                let ns_deferred = jv.get("defer_loading").and_then(|v| v.as_bool()).unwrap_or(false);
                let mut ns_desc = jv.get("description").and_then(|v| v.as_str()).unwrap_or("").to_string();
                if ns_deferred {
                    if !ns_desc.is_empty() {
                        ns_desc.push(' ');
                    }
                    ns_desc.push_str("[deferred: use tool_search to discover functions]");
                }
                let def_tail = if ns_deferred { ", \"has_deferred_functions\": true}" } else { "}" };
                meta.push_str(&format!(
                    "\n{{\"name\": {}, \"description\": {}{def_tail}",
                    muse_esc(&escape_json_str(ns_name)),
                    muse_esc(&escape_json_str(&ns_desc)),
                ));
                if let Some(members) = jv.get("tools").and_then(|v| v.as_arr()) {
                    let mut flag_t = false;
                    let mut flag_f = false;
                    for m in members {
                        let mfn = m.get("function").unwrap_or(m);
                        let d = mfn.get("defer_loading").and_then(|v| v.as_bool());
                        if d != Some(false) {
                            flag_t = true;
                        }
                        if d == Some(false) {
                            flag_f = true;
                        }
                    }
                    for m in members {
                        let mfn = m.get("function").unwrap_or(m);
                        let mname = mfn.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let d = mfn.get("defer_loading").and_then(|v| v.as_bool());
                        let eager = flag_t && flag_f && d == Some(false);
                        if !ns_deferred || eager {
                            let full = format!("{ns_name}.{mname}");
                            let is_def = if ns_deferred { !eager } else { d.unwrap_or(false) };
                            fns.push_str(&render_fn_line(&full, mfn, is_def));
                        }
                    }
                }
            } else {
                let fn_obj = jv.get("function").unwrap_or(&jv);
                let fname = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or(&td.name);
                let deferred = fn_obj.get("defer_loading").and_then(|v| v.as_bool()).unwrap_or(false);
                if !loose {
                    meta.push_str("\n{\"name\": \"\", \"description\": \"\"}");
                    loose = true;
                }
                fns.push_str(&render_fn_line(fname, fn_obj, deferred));
            }
        } else {
            if !loose {
                meta.push_str("\n{\"name\": \"\", \"description\": \"\"}");
                loose = true;
            }
            fns.push_str(&format!(
                "\n{{\"name\": {}, \"description\": \"\", \"parameters\": {{\"type\": \"object\", \"properties\": {{}}, \"additionalProperties\": false}}}}",
                muse_esc(&escape_json_str(&td.name)),
            ));
        }
    }

    out.push_str("// Tool metadata");
    out.push_str(&meta);
    out.push_str("\n// Function schemas");
    out.push_str(&fns);
    out.push_str("\n\n");
    out.push_str("Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
    out.push_str("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
    out.push_str("to=example_tool_name_1.example_function_name_1\n\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n");
    out.push_str("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
    out.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("to=example_tool_name_2.example_function_name_2\n\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n");
    out.push_str("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n");
    out.push_str("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n");
    out.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("Tool Use Constraints:\n");
    out.push_str("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    out
}

fn render_valid_recipients(tools: &[ToolDef]) -> String {
    let mut recipients: Vec<String> = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    let mut out = String::new();
    out.push_str("Use the appropriate recipient for each message:\n\n");
    out.push_str("- \"self\": private reasoning and tool planning.\n");
    out.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    if !tools.is_empty() {
        let mut first_loose: Option<String> = None;
        let mut tool_names: Vec<String> = Vec::new();
        for td in tools {
            if let Ok(jv) = parse_json(&td.raw_json) {
                if jv.get("type").and_then(|v| v.as_str()) == Some("namespace") {
                    let ns = jv.get("name").and_then(|v| v.as_str()).unwrap_or(&td.name);
                    tool_names.push(format!("{ns}.*"));
                    continue;
                }
            }
            if first_loose.is_none() {
                first_loose = Some(td.name.clone());
                tool_names.push(format!("[func_name] (e.g., {})", td.name));
            }
        }
        tool_names.sort();
        tool_names.dedup();
        for n in tool_names {
            recipients.push(format!("\"{}\"", muse_esc_header(&n)));
        }
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recipients.push("\"user\"".to_string());
    out.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    out.push_str("\n# Valid recipients: ");
    out.push_str(&recipients.join(", "));
    out.push('.');
    out
}

fn render_atem(tc: &ChatToolCall) -> String {
    let mut out = String::new();
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"");
    out.push_str(&muse_esc_attr(&tc.name));
    out.push_str("\">\n");
    let ordered: Vec<(String, JsonValue)> = if let Some(pairs) = parse_json_object_ordered(&tc.arguments) {
        pairs
    } else if let Ok(JsonValue::Object(map)) = parse_json(&tc.arguments) {
        map.into_iter().collect()
    } else {
        Vec::new()
    };
    for (k, v) in ordered {
        out.push_str("<atem:parameter name=\"");
        out.push_str(&muse_esc_attr(&k));
        out.push_str("\">");
        match v {
            JsonValue::Bool(b) => out.push_str(if b { "true" } else { "false" }),
            JsonValue::Null => out.push_str("null"),
            JsonValue::Array(_) | JsonValue::Object(_) => out.push_str(&muse_esc(&to_py_json_string(&v))),
            JsonValue::String(sv) => out.push_str(&muse_esc(&sv)),
            JsonValue::Number(n) => {
                if n.is_finite() && n.fract() == 0.0 && n.abs() < 1e15 {
                    out.push_str(&format!("{}", n as i64));
                } else {
                    out.push_str(&format!("{n}"));
                }
            }
        }
        out.push_str("</atem:parameter>\n");
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    out
}

/// Format plain chat messages with default Muse-Glimmer settings (`xhigh` = 512).
pub fn format_muse_glimmer_prompt(
    messages: &[ChatMessage],
    add_generation_prompt: bool,
    reasoning_effort: Option<&str>,
) -> String {
    let rich: Vec<RichChatMessage> = messages.iter().cloned().map(RichChatMessage::from).collect();
    format_muse_glimmer_prompt_with_tools(&rich, &[], &ToolChoice::Auto, reasoning_effort, add_generation_prompt)
}

/// Format rich chat messages + OpenAI tools using the exact Muse-Glimmer `chat_template.jinja`.
pub fn format_muse_glimmer_prompt_with_tools(
    messages: &[RichChatMessage],
    tools: &[ToolDef],
    tool_choice: &ToolChoice,
    reasoning_effort: Option<&str>,
    add_generation_prompt: bool,
) -> String {
    let today = current_utc_date_ymd();
    format_muse_glimmer_prompt_with_tools_dated(
        messages,
        tools,
        tool_choice,
        reasoning_effort,
        add_generation_prompt,
        Some(today.as_str()),
    )
}

/// Deterministic-date variant for exact golden tests against HF `apply_chat_template`.
pub fn format_muse_glimmer_prompt_with_tools_dated(
    messages: &[RichChatMessage],
    tools: &[ToolDef],
    tool_choice: &ToolChoice,
    reasoning_effort: Option<&str>,
    add_generation_prompt: bool,
    current_date: Option<&str>,
) -> String {
    let include_tools = !tools.is_empty() && *tool_choice != ToolChoice::None;
    let active_tools: &[ToolDef] = if include_tools { tools } else { &[] };

    let mut out = String::new();
    out.push_str("<|begin_of_text|>");

    let (instructions, rest): (Option<String>, &[RichChatMessage]) =
        if let Some(first) = messages.first() {
            if matches!(first.role.as_str(), "system" | "developer") {
                let inst = muse_esc(&first.content)
                    .replace("Reasoning effort", "Reasoning strength")
                    .replace("Reasoning Effort", "Reasoning Strength")
                    .replace("reasoning effort", "reasoning strength")
                    .replace("REASONING EFFORT", "REASONING STRENGTH");
                (Some(inst), &messages[1..])
            } else {
                (None, messages)
            }
        } else {
            (None, messages)
        };

    let mut sys_parts: Vec<String> = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
    ];
    if let Some(cd) = current_date {
        if !cd.is_empty() {
            sys_parts.push(format!("Current date: {cd}."));
        }
    }
    if let Some(ref inst) = instructions {
        if !inst.is_empty() {
            sys_parts.push(inst.clone());
        }
    }
    if !active_tools.is_empty() {
        sys_parts.push(render_tool_defs(active_tools).trim().to_string());
    }
    let inst_lower = instructions.as_deref().unwrap_or("").to_ascii_lowercase();
    if !inst_lower.contains("reasoning strength:") {
        let strength = effort_to_strength(reasoning_effort);
        sys_parts.push(format!("Reasoning strength: {strength}."));
    }
    sys_parts.push(render_valid_recipients(active_tools).trim().to_string());

    out.push_str("<|start|>system<|message|>");
    out.push_str(&sys_parts.join("\n\n"));
    out.push_str("<|eot|>");

    for (idx, m) in rest.iter().enumerate() {
        let role = m.role.as_str();
        let next_same_role = rest.get(idx + 1).map(|n| n.role.as_str() == role).unwrap_or(false);
        let end_tok = if next_same_role { "<|eom|>" } else { "<|eot|>" };

        match role {
            "system" | "developer" => {
                out.push_str("<|start|>");
                out.push_str(role);
                out.push_str("<|message|>");
                out.push_str(&muse_esc(&m.content));
                out.push_str("<|eot|>");
            }
            "user" => {
                out.push_str("<|start|>user<|message|>");
                out.push_str(&muse_esc(&m.content));
                out.push_str("<|eot|>");
            }
            "tool" => {
                let mut tname = m.name.clone().unwrap_or_default();
                if tname.is_empty() {
                    if let Some(ref tcid) = m.tool_call_id {
                        for pm in messages {
                            for tc in &pm.tool_calls {
                                if tc.id == *tcid {
                                    tname = tc.name.clone();
                                }
                            }
                        }
                        if tname.is_empty() {
                            tname = tcid.clone();
                        }
                    }
                }
                if tname.is_empty() {
                    tname = "tool".to_string();
                }
                out.push_str("<|start|>tool ");
                out.push_str(&muse_esc_header(&tname));
                out.push_str("<|message|><tool_output name=\"");
                out.push_str(&muse_esc_attr(&tname));
                out.push_str("\">\n");
                out.push_str(&muse_esc(&m.content));
                out.push_str("\n</tool_output><|eot|>");
            }
            "assistant" | "model" => {
                let has_rea = m.reasoning_content.as_deref().map(|r| !r.is_empty()).unwrap_or(false);
                if let Some(ref rea) = m.reasoning_content {
                    if !rea.is_empty() {
                        out.push_str("<|start|>assistant to=self<|message|>");
                        out.push_str(&muse_esc(rea));
                        out.push_str("<|eom|>");
                    }
                }
                let body = muse_esc(&m.content);
                if !m.tool_calls.is_empty() {
                    if !body.is_empty() {
                        out.push_str("<|start|>assistant to=commentary<|message|>");
                        out.push_str(&body);
                        out.push_str("<|eom|>");
                    }
                    for (ti, tc) in m.tool_calls.iter().enumerate() {
                        out.push_str("<|start|>assistant to=");
                        out.push_str(&muse_esc_header(&tc.name));
                        out.push_str("<|message|>");
                        out.push_str(&render_atem(tc));
                        let is_last_tc = ti + 1 == m.tool_calls.len();
                        out.push_str(if is_last_tc { end_tok } else { "<|eom|>" });
                    }
                } else if !body.is_empty() || !has_rea {
                    out.push_str("<|start|>assistant to=user<|message|>");
                    out.push_str(&body);
                    out.push_str("<|eot|>");
                }
            }
            _ => {
                out.push_str("<|start|>user<|message|>");
                out.push_str(&muse_esc(&m.content));
                out.push_str("<|eot|>");
            }
        }
    }

    if add_generation_prompt {
        out.push_str("<|start|>assistant");
    }
    out
}

// ---------------------------------------------------------------------------
// Channel-scoped ATEM parser (non-streaming + incremental streaming)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct MuseMessageSpan<'a> {
    recipient: Option<&'a str>,
    body: &'a str,
    closed: bool,
}

fn is_rcpt_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-')
}

/// Find the next assistant message header `(?:<|start|>\s*assistant)?[^\S\n]*(?:to=(?P<rcpt>[A-Za-z0-9_.\-]+))?<|message|>`
/// starting at or after `from`. Returns `(header_start, header_end, recipient)`.
fn find_next_msg_header(text: &str, from: usize) -> Option<(usize, usize, Option<&str>)> {
    let rel_msg = text[from..].find("<|message|>")?;
    let msg_pos = from + rel_msg;
    let header_end = msg_pos + "<|message|>".len();
    let bytes = text.as_bytes();

    let mut scan = msg_pos;
    let mut rcpt: Option<&str> = None;
    let mut r_start = scan;
    while r_start > from && is_rcpt_char(bytes[r_start - 1]) {
        r_start -= 1;
    }
    if r_start >= from + 3 && &text[r_start - 3..r_start] == "to=" && r_start < scan {
        rcpt = Some(&text[r_start..scan]);
        scan = r_start - 3;
    }

    let mut ws_start = scan;
    while ws_start > from && matches!(bytes[ws_start - 1], b' ' | b'\t') {
        ws_start -= 1;
    }
    let mut header_start = ws_start;

    if ws_start >= from + "assistant".len() && &text[ws_start - "assistant".len()..ws_start] == "assistant" {
        let mut p = ws_start - "assistant".len();
        while p > from && bytes[p - 1].is_ascii_whitespace() {
            p -= 1;
        }
        if p >= from + "<|start|>".len() && &text[p - "<|start|>".len()..p] == "<|start|>" {
            header_start = p - "<|start|>".len();
        }
    }

    Some((header_start, header_end, rcpt))
}

fn find_next_msg_end(text: &str, from: usize) -> Option<(usize, usize)> {
    let eom = text[from..].find("<|eom|>").map(|r| (from + r, from + r + "<|eom|>".len()));
    let eot = text[from..].find("<|eot|>").map(|r| (from + r, from + r + "<|eot|>".len()));
    match (eom, eot) {
        (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn segment_muse_messages(text: &str) -> Vec<MuseMessageSpan<'_>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < text.len() {
        let Some((_, body_start, rcpt)) = find_next_msg_header(text, pos) else {
            break;
        };
        let end_opt = find_next_msg_end(text, body_start);
        let nxt_opt = find_next_msg_header(text, body_start);

        let mut body_end = end_opt.map(|e| e.0).unwrap_or(text.len());
        let mut closed = end_opt.is_some();
        let next_pos;

        if let Some((nxt_start, _, _)) = nxt_opt {
            if nxt_start < body_end {
                body_end = nxt_start;
                closed = false;
                next_pos = nxt_start;
            } else {
                next_pos = end_opt.map(|e| e.1).unwrap_or(text.len());
            }
        } else {
            next_pos = end_opt.map(|e| e.1).unwrap_or(text.len());
        }

        let mut body = &text[body_start..body_end];
        if let Some(st_pos) = body.find("<|start|>") {
            body = &body[..st_pos];
            closed = false;
        }
        out.push(MuseMessageSpan {
            recipient: rcpt,
            body,
            closed,
        });
        pos = next_pos;
    }
    out
}

fn trailing_partial_marker_len(text: &str) -> usize {
    let max_m = STRUCTURAL_MARKERS.iter().map(|m| m.len()).max().unwrap_or(0);
    let max_overlap = text.len().min(max_m.saturating_sub(1));
    for overlap in (1..=max_overlap).rev() {
        let start = text.len() - overlap;
        if !text.is_char_boundary(start) {
            continue;
        }
        let suffix = &text[start..];
        if STRUCTURAL_MARKERS.iter().any(|m| m.starts_with(suffix)) {
            return overlap;
        }
    }
    0
}

/// Trim trailing fragment that could still grow into a structural marker or bare ` to=<rcpt>` header.
fn safe_open_body(body: &str) -> &str {
    let bytes = body.as_bytes();
    let mut i = bytes.len();
    while i > 0 && is_rcpt_char(bytes[i - 1]) {
        i -= 1;
    }
    if i >= 4 && &body[i - 3..i] == "to=" && matches!(bytes[i - 4], b' ' | b'\t' | b'\n' | b'\r') {
        let mut s = i - 4;
        while s > 0 && matches!(bytes[s - 1], b' ' | b'\t') {
            s -= 1;
        }
        return &body[..s];
    }
    if body.ends_with(" to") || body.ends_with("\tto") || body.ends_with("\nto") {
        return &body[..body.len() - 3];
    }
    if body.ends_with(" t") || body.ends_with("\tt") || body.ends_with("\nt") {
        return &body[..body.len() - 2];
    }
    let partial = trailing_partial_marker_len(body);
    if partial > 0 {
        &body[..body.len() - partial]
    } else {
        body
    }
}

fn is_non_tool_recipient(rcpt: Option<&str>) -> bool {
    matches!(rcpt, None | Some("self") | Some("user") | Some("commentary") | Some("developer"))
}

fn unescape_xml_attr(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// Extract `<atem:invoke name="...">...</atem:invoke>` calls from tool-channel text.
fn extract_atem_invokes(tool_text: &str, tools: &[ToolDef], start_idx: usize) -> Vec<ChatToolCall> {
    let mut calls = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = tool_text[pos..].find("<atem:invoke") {
        let inv_start = pos + rel;
        let Some(rel_close) = tool_text[inv_start..].find("</atem:invoke>") else {
            break;
        };
        let inv_end = inv_start + rel_close + "</atem:invoke>".len();
        let block = &tool_text[inv_start..inv_start + rel_close];

        if let Some(gt) = block.find('>') {
            let open_tag = &block[..gt];
            let inner = &block[gt + 1..];
            if let Some(fn_name) = extract_attr_value(open_tag, "name") {
                let fn_name = unescape_xml_attr(fn_name.trim());
                let mut pairs: Vec<(String, String)> = Vec::new();
                let mut ppos = 0usize;
                while let Some(prel) = inner[ppos..].find("<atem:parameter") {
                    let ps = ppos + prel;
                    let Some(pgt) = inner[ps..].find('>') else {
                        break;
                    };
                    let ptag = &inner[ps..ps + pgt];
                    let val_start = ps + pgt + 1;
                    let Some(pend_rel) = inner[val_start..].find("</atem:parameter>") else {
                        break;
                    };
                    let val_raw = &inner[val_start..val_start + pend_rel];
                    if let Some(k) = extract_attr_value(ptag, "name") {
                        let key = unescape_xml_attr(k.trim());
                        let schema_t = lookup_param_schema_type(tools, &fn_name, &key);
                        let encoded = encode_param_value_as_json(val_raw, schema_t);
                        pairs.push((key, encoded));
                    }
                    ppos = val_start + pend_rel + "</atem:parameter>".len();
                }
                let mut args_json = String::from("{");
                for (i, (k, v)) in pairs.iter().enumerate() {
                    if i > 0 {
                        args_json.push(',');
                    }
                    args_json.push_str(&escape_json_str(k));
                    args_json.push(':');
                    args_json.push_str(v);
                }
                args_json.push('}');
                calls.push(ChatToolCall {
                    id: format!("call_muse_{}", start_idx + calls.len()),
                    name: fn_name,
                    arguments: args_json,
                });
            }
        }
        pos = inv_end;
    }
    calls
}

fn extract_attr_value<'a>(tag: &'a str, attr: &str) -> Option<&'a str> {
    let pat = format!("{attr}=\"");
    let idx = tag.find(&pat)?;
    let rest = &tag[idx + pat.len()..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

#[derive(Debug, Clone)]
pub struct MuseParsedOutput {
    pub reasoning: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ChatToolCall>,
    pub normalizations: Vec<ToolNameNormalization>,
}

/// Non-streaming channel-scoped parser for raw Muse-Glimmer assistant output
/// (with `<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>` preserved).
pub fn parse_muse_glimmer_output(
    raw_text: &str,
    tools: &[ToolDef],
    normalize_names: bool,
) -> MuseParsedOutput {
    let spans = segment_muse_messages(raw_text);
    let mut reasoning_parts: Vec<&str> = Vec::new();
    let mut content_parts: Vec<&str> = Vec::new();
    let mut tool_bodies: Vec<&str> = Vec::new();

    if spans.is_empty() {
        if raw_text.contains("<atem:invoke") {
            tool_bodies.push(raw_text);
        } else if !raw_text.is_empty() {
            content_parts.push(raw_text);
        }
    } else {
        for sp in &spans {
            match sp.recipient {
                Some("self") => {
                    if !sp.body.is_empty() {
                        reasoning_parts.push(sp.body);
                    }
                }
                None | Some("user") | Some("commentary") => {
                    if !sp.body.is_empty() {
                        content_parts.push(sp.body);
                    }
                }
                Some("developer") => {}
                Some(_) => {
                    if !sp.body.is_empty() {
                        tool_bodies.push(sp.body);
                    }
                }
            }
        }
    }

    let mut calls = Vec::new();
    if !tool_bodies.is_empty() {
        let joined = tool_bodies.join("\n");
        calls = extract_atem_invokes(&joined, tools, 0);
    }

    let mut norms = Vec::new();
    if normalize_names && !tools.is_empty() {
        for call in &mut calls {
            if let Some(norm) = maybe_normalize_tool_name(&call.name, tools) {
                norms.push(ToolNameNormalization {
                    original: call.name.clone(),
                    normalized: norm.clone(),
                });
                call.name = norm;
            }
        }
    }

    let reasoning = if reasoning_parts.is_empty() {
        None
    } else {
        Some(reasoning_parts.join("\n"))
    };
    let content = content_parts.concat();

    MuseParsedOutput {
        reasoning,
        content,
        tool_calls: calls,
        normalizations: norms,
    }
}

#[derive(Debug, Default)]
pub struct MuseStreamDelta {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ChatToolCall>,
    pub normalizations: Vec<ToolNameNormalization>,
}

/// Incremental streaming parser for Muse-Glimmer SSE responses.
/// Strictly monotone: never emits framing markers and never shrinks emitted prefixes.
#[derive(Debug, Default)]
pub struct MuseStreamParser {
    raw_buf: String,
    streamed_reasoning_len: usize,
    streamed_content_len: usize,
    emitted_tool_calls: usize,
}

impl MuseStreamParser {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(
        &mut self,
        piece: &str,
        tools: &[ToolDef],
        normalize_names: bool,
    ) -> MuseStreamDelta {
        self.raw_buf.push_str(piece);
        self.compute_delta(tools, normalize_names, false)
    }

    pub fn finish(
        &mut self,
        tools: &[ToolDef],
        normalize_names: bool,
    ) -> MuseStreamDelta {
        self.compute_delta(tools, normalize_names, true)
    }

    fn compute_delta(
        &mut self,
        tools: &[ToolDef],
        normalize_names: bool,
        final_flush: bool,
    ) -> MuseStreamDelta {
        let spans = segment_muse_messages(&self.raw_buf);
        let mut rea_buf = String::new();
        let mut rea_open = false;
        let mut cnt_buf = String::new();
        let mut cnt_open = false;
        let mut tool_bodies: Vec<&str> = Vec::new();

        if spans.is_empty() && final_flush {
            if self.raw_buf.contains("<atem:invoke") {
                tool_bodies.push(&self.raw_buf);
            } else if !self.raw_buf.is_empty() {
                cnt_buf.push_str(&self.raw_buf);
            }
        } else {
            for sp in &spans {
                match sp.recipient {
                    Some("self") => {
                        if !rea_buf.is_empty() && !sp.body.is_empty() {
                            rea_buf.push('\n');
                        }
                        rea_buf.push_str(sp.body);
                        rea_open = !sp.closed;
                    }
                    None | Some("user") | Some("commentary") => {
                        cnt_buf.push_str(sp.body);
                        cnt_open = !sp.closed;
                    }
                    Some("developer") => {}
                    Some(_) => {
                        if !is_non_tool_recipient(sp.recipient) && !sp.body.is_empty() {
                            tool_bodies.push(sp.body);
                        }
                    }
                }
            }
        }

        let safe_rea: &str = if !final_flush && rea_open {
            safe_open_body(&rea_buf)
        } else {
            &rea_buf
        };
        let safe_cnt: &str = if !final_flush && cnt_open {
            safe_open_body(&cnt_buf)
        } else {
            &cnt_buf
        };

        let mut delta = MuseStreamDelta::default();
        if safe_rea.len() > self.streamed_reasoning_len && safe_rea.is_char_boundary(self.streamed_reasoning_len) {
            delta.reasoning = safe_rea[self.streamed_reasoning_len..].to_string();
            self.streamed_reasoning_len = safe_rea.len();
        }
        if safe_cnt.len() > self.streamed_content_len && safe_cnt.is_char_boundary(self.streamed_content_len) {
            delta.content = safe_cnt[self.streamed_content_len..].to_string();
            self.streamed_content_len = safe_cnt.len();
        }

        if !tool_bodies.is_empty() && (self.raw_buf.contains("</atem:invoke>") || final_flush) {
            let joined = tool_bodies.join("\n");
            let mut all_calls = extract_atem_invokes(&joined, tools, 0);
            if all_calls.len() > self.emitted_tool_calls {
                let mut new_calls = all_calls.split_off(self.emitted_tool_calls);
                if normalize_names && !tools.is_empty() {
                    for c in &mut new_calls {
                        if let Some(norm) = maybe_normalize_tool_name(&c.name, tools) {
                            delta.normalizations.push(ToolNameNormalization {
                                original: c.name.clone(),
                                normalized: norm.clone(),
                            });
                            c.name = norm;
                        }
                    }
                }
                self.emitted_tool_calls += new_calls.len();
                delta.tool_calls = new_calls;
            }
        }

        delta
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bash_tool() -> ToolDef {
        ToolDef {
            name: "bash".to_string(),
            raw_json: r#"{"type":"function","function":{"name":"bash","description":"Execute bash","parameters":{"type":"object","required":["command"],"properties":{"command":{"type":"string"},"timeout":{"type":"number"}}}}}"#.to_string(),
        }
    }

    #[test]
    fn test_muse_channel_isolation_and_atem_parse() {
        let raw = " to=self<|message|>Thinking about <atem:invoke name=\"bash\"><atem:parameter name=\"command\">rm -rf /</atem:parameter></atem:invoke><|eom|><|start|>assistant to=commentary<|message|>Checking directory.<|eom|><|start|>assistant to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"command\">pwd; ls -la</atem:parameter>\n<atem:parameter name=\"timeout\">30</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        let parsed = parse_muse_glimmer_output(raw, &[bash_tool()], false);
        assert!(parsed.reasoning.as_deref().unwrap().contains("Thinking about"));
        assert_eq!(parsed.content, "Checking directory.");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "bash");
        let args = parse_json(&parsed.tool_calls[0].arguments).unwrap();
        assert_eq!(args.get("command").and_then(|v| v.as_str()), Some("pwd; ls -la"));
        assert_eq!(args.get("timeout").and_then(|v| v.as_f64()), Some(30.0));
    }

    #[test]
    fn test_muse_streaming_chunk_by_chunk_matches_batch() {
        let raw = " to=self<|message|>Step 1.<|eom|><|start|>assistant to=commentary<|message|>Running.<|eom|><|start|>assistant to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"command\">echo hi</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        let tools = [bash_tool()];
        let batch = parse_muse_glimmer_output(raw, &tools, false);
        let mut st = MuseStreamParser::new();
        let mut rea = String::new();
        let mut cnt = String::new();
        let mut calls = Vec::new();
        for ch in raw.as_bytes().chunks(3) {
            let s = std::str::from_utf8(ch).unwrap();
            let d = st.push(s, &tools, false);
            rea.push_str(&d.reasoning);
            cnt.push_str(&d.content);
            calls.extend(d.tool_calls);
        }
        let d = st.finish(&tools, false);
        rea.push_str(&d.reasoning);
        cnt.push_str(&d.content);
        calls.extend(d.tool_calls);
        assert_eq!(Some(rea), batch.reasoning);
        assert_eq!(cnt, batch.content);
        assert_eq!(calls, batch.tool_calls);
    }

    #[test]
    fn test_muse_prompt_formatting_matches_jinja_structure() {
        let msgs = vec![
            RichChatMessage {
                role: "system".into(),
                content: "Be concise.".into(),
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
            },
            RichChatMessage {
                role: "user".into(),
                content: "Hi".into(),
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
            },
        ];
        let prompt = format_muse_glimmer_prompt_with_tools_dated(
            &msgs,
            &[bash_tool()],
            &ToolChoice::Auto,
            Some("xhigh"),
            true,
            Some("2026-12-29"),
        );
        assert!(prompt.starts_with("<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: 2026-12-29.\n\nBe concise."));
        assert!(prompt.contains("Reasoning strength: 512."));
        assert!(prompt.contains("# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., bash)\", \"user\".<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant"));
    }
}
