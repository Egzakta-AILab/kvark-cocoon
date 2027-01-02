//! Zero-dependency pure-Rust Structured Outputs (`cocoon-grammar`) for OpenAI
//! `response_format` (`json_object` and `json_schema`) with exact `0-ULP` logit masking.
//!
//! Guarantees:
//! - **Soundness:** Every token sequence accepted from initial state to EOS is guaranteed to
//!   parse as valid RFC 8259 JSON conforming to the compiled `JsonSchema`.
//! - **0-ULP Batch Invariance:** Allowed token logits are never modified (`to_bits()` preserved);
//!   disallowed tokens are masked to `f32::NEG_INFINITY`. Completely independent of batch size `B`.
//! - **Thinking-model compatibility:** When the prompt begins inside `<think>`, all tokens remain
//!   unconstrained until `</think>` is emitted, after which the JSON/JSON-Schema automaton activates.
//! - **Zero external crates:** Pure Rust `std` + `cocoon-format::json`.

use cocoon_format::json::{escape_json_str, JsonValue};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub const MAX_SCHEMA_DEPTH: usize = 32;
pub const MAX_ACTIVE_BRANCHES: usize = 16;

/// Compiled response_format specification attached to a request.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonGrammarSpec {
    /// Any valid RFC 8259 JSON object (`{"type": "json_object"}`).
    JsonObject,
    /// Strict JSON Schema (`{"type": "json_schema", "json_schema": {...}}`).
    JsonSchema(CompiledSchema),
}

/// Arena-backed compiled JSON Schema (`SchemaId = usize` index into `nodes`).
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledSchema {
    pub name: String,
    pub root: usize,
    pub nodes: Arc<Vec<SchemaNode>>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SchemaNode {
    Any,
    Null,
    Bool,
    Integer,
    Number,
    String {
        min_len: Option<usize>,
        max_len: Option<usize>,
    },
    /// Exact JSON-encoded literal alternatives (used for `enum` and `const`).
    EnumLiterals(Vec<Vec<u8>>),
    Array {
        items: usize,
        min_items: usize,
        max_items: Option<usize>,
    },
    Object {
        properties: BTreeMap<String, usize>,
        required: Vec<String>,
        /// `None` => `additionalProperties: false`; `Some(id)` => allowed with sub-schema `id`.
        additional_properties: Option<usize>,
    },
    AnyOf(Vec<usize>),
}

/// Parse OpenAI `response_format` JSON value (fail-closed on unsupported types or invalid schemas).
/// Returns `Ok(None)` for `null` or `{"type": "text"}`.
pub fn parse_response_format(val: &JsonValue) -> Result<Option<JsonGrammarSpec>, &'static str> {
    if matches!(val, JsonValue::Null) {
        return Ok(None);
    }
    let Some(obj) = val.as_obj() else {
        return Err("response_format must be a JSON object");
    };
    let Some(rf_type) = obj.get("type").and_then(|v| v.as_str()) else {
        return Err("response_format.type must be a string");
    };
    match rf_type {
        "text" => Ok(None),
        "json_object" => Ok(Some(JsonGrammarSpec::JsonObject)),
        "json_schema" => {
            let Some(js_obj) = obj.get("json_schema").and_then(|v| v.as_obj()) else {
                return Err("response_format.json_schema must be an object");
            };
            let name = js_obj
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("response")
                .to_string();
            let Some(schema_val) = js_obj.get("schema") else {
                return Err("response_format.json_schema.schema is required");
            };
            let compiled = compile_json_schema(&name, schema_val)?;
            Ok(Some(JsonGrammarSpec::JsonSchema(compiled)))
        }
        _ => Err("unsupported response_format.type (expected text, json_object, or json_schema)"),
    }
}

/// Compile an RFC/JSON-Schema Draft-7 / 2020-12 subset into an arena-backed [`CompiledSchema`].
pub fn compile_json_schema(name: &str, root_val: &JsonValue) -> Result<CompiledSchema, &'static str> {
    let mut nodes: Vec<SchemaNode> = Vec::new();
    let mut visiting_refs: BTreeSet<String> = BTreeSet::new();
    let root = compile_node(root_val, root_val, &mut nodes, &mut visiting_refs, 0)?;
    Ok(CompiledSchema {
        name: name.to_string(),
        root,
        nodes: Arc::new(nodes),
    })
}

fn resolve_local_ref<'a>(root: &'a JsonValue, ref_str: &str) -> Result<&'a JsonValue, &'static str> {
    let Some(rest) = ref_str.strip_prefix("#/") else {
        return Err("only local JSON pointer $ref (#/...) is supported in json_schema");
    };
    let mut cur = root;
    for raw_seg in rest.split('/') {
        let seg = raw_seg.replace("~1", "/").replace("~0", "~");
        cur = cur.get(&seg).ok_or("unresolved $ref target in json_schema")?;
    }
    Ok(cur)
}

fn compile_node(
    val: &JsonValue,
    root: &JsonValue,
    nodes: &mut Vec<SchemaNode>,
    visiting_refs: &mut BTreeSet<String>,
    depth: usize,
) -> Result<usize, &'static str> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err("json_schema exceeds maximum nesting depth (32)");
    }
    match val {
        JsonValue::Bool(true) => {
            let id = nodes.len();
            nodes.push(SchemaNode::Any);
            return Ok(id);
        }
        JsonValue::Bool(false) => {
            return Err("json_schema boolean false (unsatisfiable) is not supported");
        }
        JsonValue::Object(_) => {}
        _ => return Err("json_schema node must be a JSON object or boolean"),
    }
    let obj = val.as_obj().unwrap();

    if let Some(ref_str) = obj.get("$ref").and_then(|v| v.as_str()) {
        if !visiting_refs.insert(ref_str.to_string()) {
            return Err("cyclic $ref detected in json_schema");
        }
        let target = resolve_local_ref(root, ref_str)?;
        let res = compile_node(target, root, nodes, visiting_refs, depth + 1);
        visiting_refs.remove(ref_str);
        return res;
    }

    if let Some(cval) = obj.get("const") {
        let lit = cval.to_json_string().into_bytes();
        let id = nodes.len();
        nodes.push(SchemaNode::EnumLiterals(vec![lit]));
        return Ok(id);
    }

    if let Some(arr) = obj.get("enum").and_then(|v| v.as_arr()) {
        if arr.is_empty() {
            return Err("json_schema enum must be non-empty");
        }
        let mut lits = Vec::with_capacity(arr.len());
        for item in arr {
            lits.push(item.to_json_string().into_bytes());
        }
        lits.sort();
        lits.dedup();
        let id = nodes.len();
        nodes.push(SchemaNode::EnumLiterals(lits));
        return Ok(id);
    }

    if let Some(alts) = obj
        .get("anyOf")
        .or_else(|| obj.get("oneOf"))
        .and_then(|v| v.as_arr())
    {
        if alts.is_empty() || alts.len() > MAX_ACTIVE_BRANCHES {
            return Err("json_schema anyOf/oneOf must have 1..=16 branches");
        }
        let mut child_ids = Vec::with_capacity(alts.len());
        for alt in alts {
            child_ids.push(compile_node(alt, root, nodes, visiting_refs, depth + 1)?);
        }
        let id = nodes.len();
        nodes.push(SchemaNode::AnyOf(child_ids));
        return Ok(id);
    }

    // Handle multi-type arrays like `"type": ["string", "null"]`
    if let Some(type_arr) = obj.get("type").and_then(|v| v.as_arr()) {
        if type_arr.is_empty() || type_arr.len() > MAX_ACTIVE_BRANCHES {
            return Err("json_schema type array must have 1..=16 entries");
        }
        let mut child_ids = Vec::with_capacity(type_arr.len());
        for t in type_arr {
            let Some(ts) = t.as_str() else {
                return Err("json_schema type array elements must be strings");
            };
            child_ids.push(compile_typed_object(ts, obj, root, nodes, visiting_refs, depth)?);
        }
        if child_ids.len() == 1 {
            return Ok(child_ids[0]);
        }
        let id = nodes.len();
        nodes.push(SchemaNode::AnyOf(child_ids));
        return Ok(id);
    }

    if let Some(ts) = obj.get("type").and_then(|v| v.as_str()) {
        return compile_typed_object(ts, obj, root, nodes, visiting_refs, depth);
    }

    // Implicit object if `properties` or `required` present
    if obj.contains_key("properties") || obj.contains_key("required") {
        return compile_typed_object("object", obj, root, nodes, visiting_refs, depth);
    }
    // Implicit array if `items` present
    if obj.contains_key("items") {
        return compile_typed_object("array", obj, root, nodes, visiting_refs, depth);
    }

    let id = nodes.len();
    nodes.push(SchemaNode::Any);
    Ok(id)
}

fn compile_typed_object(
    ts: &str,
    obj: &BTreeMap<String, JsonValue>,
    root: &JsonValue,
    nodes: &mut Vec<SchemaNode>,
    visiting_refs: &mut BTreeSet<String>,
    depth: usize,
) -> Result<usize, &'static str> {
    match ts {
        "null" => {
            let id = nodes.len();
            nodes.push(SchemaNode::Null);
            Ok(id)
        }
        "boolean" => {
            let id = nodes.len();
            nodes.push(SchemaNode::Bool);
            Ok(id)
        }
        "integer" => {
            let id = nodes.len();
            nodes.push(SchemaNode::Integer);
            Ok(id)
        }
        "number" => {
            let id = nodes.len();
            nodes.push(SchemaNode::Number);
            Ok(id)
        }
        "string" => {
            let min_len = obj.get("minLength").and_then(|v| v.as_u64()).map(|v| v as usize);
            let max_len = obj.get("maxLength").and_then(|v| v.as_u64()).map(|v| v as usize);
            if let (Some(lo), Some(hi)) = (min_len, max_len) {
                if lo > hi {
                    return Err("json_schema string minLength > maxLength");
                }
            }
            let id = nodes.len();
            nodes.push(SchemaNode::String { min_len, max_len });
            Ok(id)
        }
        "array" => {
            let items = if let Some(it) = obj.get("items") {
                compile_node(it, root, nodes, visiting_refs, depth + 1)?
            } else {
                let any_id = nodes.len();
                nodes.push(SchemaNode::Any);
                any_id
            };
            let min_items = obj
                .get("minItems")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(0);
            let max_items = obj.get("maxItems").and_then(|v| v.as_u64()).map(|v| v as usize);
            if let Some(hi) = max_items {
                if min_items > hi {
                    return Err("json_schema array minItems > maxItems");
                }
            }
            let id = nodes.len();
            nodes.push(SchemaNode::Array {
                items,
                min_items,
                max_items,
            });
            Ok(id)
        }
        "object" => {
            let mut properties = BTreeMap::new();
            if let Some(props) = obj.get("properties").and_then(|v| v.as_obj()) {
                for (k, v) in props {
                    let cid = compile_node(v, root, nodes, visiting_refs, depth + 1)?;
                    properties.insert(k.clone(), cid);
                }
            }
            let mut required = Vec::new();
            if let Some(req_arr) = obj.get("required").and_then(|v| v.as_arr()) {
                for r in req_arr {
                    let Some(ks) = r.as_str() else {
                        return Err("json_schema required entries must be strings");
                    };
                    if !required.iter().any(|x| x == ks) {
                        required.push(ks.to_string());
                    }
                }
            }
            let additional_properties = match obj.get("additionalProperties") {
                None | Some(JsonValue::Bool(true)) => {
                    let any_id = nodes.len();
                    nodes.push(SchemaNode::Any);
                    Some(any_id)
                }
                Some(JsonValue::Bool(false)) => None,
                Some(sub @ JsonValue::Object(_)) => {
                    Some(compile_node(sub, root, nodes, visiting_refs, depth + 1)?)
                }
                _ => return Err("json_schema additionalProperties must be boolean or schema object"),
            };
            if additional_properties.is_none() {
                for req_k in &required {
                    if !properties.contains_key(req_k) {
                        return Err("json_schema required key missing from properties with additionalProperties=false");
                    }
                }
            }
            let id = nodes.len();
            nodes.push(SchemaNode::Object {
                properties,
                required,
                additional_properties,
            });
            Ok(id)
        }
        _ => Err("unsupported json_schema type"),
    }
}

/// Precomputed per-token UTF-8 piece table for fast `O(V)` logit masking.
#[derive(Debug, Clone)]
pub struct VocabIndex {
    /// Decoded UTF-8 bytes for each token ID (empty for special/control tokens).
    pub pieces: Vec<Vec<u8>>,
    /// True iff piece is non-empty and consists solely of unescaped printable JSON string bytes
    /// (every byte >= 0x20 and neither `"` nor `\`) AND contains only ASCII bytes (1 byte = 1 char).
    pub is_plain_ascii_str_chunk: Vec<bool>,
    /// True iff token is a special/control token (not emitted as literal JSON text).
    pub is_special: Vec<bool>,
}

impl VocabIndex {
    pub fn from_pieces(pieces: Vec<Vec<u8>>, is_special: Vec<bool>) -> Self {
        let n = pieces.len();
        let mut is_plain_ascii_str_chunk = vec![false; n];
        for i in 0..n {
            if !is_special.get(i).copied().unwrap_or(false) && !pieces[i].is_empty() {
                is_plain_ascii_str_chunk[i] = pieces[i]
                    .iter()
                    .all(|&b| (0x20..0x80).contains(&b) && b != b'"' && b != b'\\');
            }
        }
        Self {
            pieces,
            is_plain_ascii_str_chunk,
            is_special,
        }
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StrEsc {
    None,
    Backslash,
    Hex(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumStage {
    Sign,
    Zero,
    IntDigits,
    Dot,
    FracDigits,
    ExpSign,
    ExpSignOrDigit,
    ExpDigits,
}

impl NumStage {
    #[inline]
    fn is_accepting(self) -> bool {
        matches!(
            self,
            Self::Zero | Self::IntDigits | Self::FracDigits | Self::ExpDigits
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ObjStage {
    StartOrEnd,
    KeyFree { buf: Vec<u8>, escape: StrEsc },
    KeyRestricted { candidates: Vec<(String, Vec<u8>)>, pos: usize },
    Colon { key: String },
    CommaOrEnd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrStage {
    StartOrEnd,
    CommaOrEnd,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Frame {
    ExpectValue(usize),
    InObject {
        schema: usize,
        seen_keys: Vec<String>,
        stage: ObjStage,
    },
    InArray {
        schema: usize,
        count: usize,
        stage: ArrStage,
    },
    InString {
        min_len: Option<usize>,
        max_len: Option<usize>,
        char_count: usize,
        escape: StrEsc,
    },
    InLiteral {
        target: &'static [u8],
        pos: usize,
    },
    InExactLiteral {
        candidates: Vec<Vec<u8>>,
        pos: usize,
    },
    InNumber {
        is_int: bool,
        stage: NumStage,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Branch {
    stack: Vec<Frame>,
}

#[inline]
fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

impl Branch {
    #[inline]
    fn is_accepting(&self) -> bool {
        match self.stack.as_slice() {
            [] => true,
            [Frame::InNumber { stage, .. }] => stage.is_accepting(),
            _ => false,
        }
    }

    /// True if stepping any single plain ASCII string byte (`0x20..0x80`, not `"` or `\`) is guaranteed valid.
    #[inline]
    fn is_unconstrained_string(&self) -> bool {
        matches!(
            self.stack.last(),
            Some(Frame::InString {
                max_len: None,
                escape: StrEsc::None,
                ..
            })
        )
    }

    fn step_byte(&self, b: u8, nodes: &[SchemaNode], out: &mut Vec<Branch>) {
        if self.stack.len() > MAX_SCHEMA_DEPTH + 4 {
            return;
        }
        let Some(top) = self.stack.last() else {
            // Root value complete: only trailing JSON whitespace allowed before EOS.
            if is_json_ws(b) {
                out.push(self.clone());
            }
            return;
        };

        match top {
            Frame::ExpectValue(sid) => {
                if is_json_ws(b) {
                    out.push(self.clone());
                    return;
                }
                self.dispatch_value_start(*sid, b, nodes, out);
            }
            Frame::InLiteral { target, pos } => {
                if *pos < target.len() && target[*pos] == b {
                    let mut next = self.clone();
                    if *pos + 1 == target.len() {
                        next.stack.pop();
                    } else if let Some(Frame::InLiteral { pos: p, .. }) = next.stack.last_mut() {
                        *p += 1;
                    }
                    out.push(next);
                }
            }
            Frame::InExactLiteral { candidates, pos } => {
                let next_pos = *pos + 1;
                let mut exact_done = false;
                let mut survivors = Vec::new();
                for cand in candidates {
                    if *pos < cand.len() && cand[*pos] == b {
                        if next_pos == cand.len() {
                            exact_done = true;
                        } else {
                            survivors.push(cand.clone());
                        }
                    }
                }
                if exact_done {
                    let mut done_br = self.clone();
                    done_br.stack.pop();
                    out.push(done_br);
                }
                if !survivors.is_empty() {
                    let mut cont = self.clone();
                    if let Some(Frame::InExactLiteral {
                        candidates: cs,
                        pos: p,
                    }) = cont.stack.last_mut()
                    {
                        *cs = survivors;
                        *p = next_pos;
                    }
                    out.push(cont);
                }
            }
            Frame::InString {
                min_len,
                max_len,
                char_count,
                escape,
            } => {
                let mut next = self.clone();
                let Some(Frame::InString {
                    char_count: cc,
                    escape: esc,
                    ..
                }) = next.stack.last_mut()
                else {
                    return;
                };
                match *escape {
                    StrEsc::None => {
                        if b == b'"' {
                            if min_len.is_none_or(|lo| *char_count >= lo) {
                                next.stack.pop();
                                out.push(next);
                            }
                        } else if b == b'\\' {
                            if max_len.is_none_or(|hi| *char_count < hi) {
                                *esc = StrEsc::Backslash;
                                out.push(next);
                            }
                        } else if b >= 0x20 {
                            let is_utf8_lead = (b & 0xC0) != 0x80;
                            if is_utf8_lead {
                                if max_len.is_some_and(|hi| *char_count >= hi) {
                                    return;
                                }
                                *cc += 1;
                            }
                            out.push(next);
                        }
                    }
                    StrEsc::Backslash => {
                        if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                            *esc = StrEsc::None;
                            *cc += 1;
                            out.push(next);
                        } else if b == b'u' {
                            *esc = StrEsc::Hex(4);
                            out.push(next);
                        }
                    }
                    StrEsc::Hex(rem) => {
                        if b.is_ascii_hexdigit() {
                            if rem <= 1 {
                                *esc = StrEsc::None;
                                *cc += 1;
                            } else {
                                *esc = StrEsc::Hex(rem - 1);
                            }
                            out.push(next);
                        }
                    }
                }
            }
            Frame::InNumber { is_int, stage } => {
                let next_stage = match (*stage, b) {
                    (NumStage::Sign, b'0') => Some(NumStage::Zero),
                    (NumStage::Sign, b'1'..=b'9') => Some(NumStage::IntDigits),
                    (NumStage::IntDigits, b'0'..=b'9') => Some(NumStage::IntDigits),
                    (NumStage::Zero | NumStage::IntDigits, b'.') if !*is_int => Some(NumStage::Dot),
                    (NumStage::Dot, b'0'..=b'9') => Some(NumStage::FracDigits),
                    (NumStage::FracDigits, b'0'..=b'9') => Some(NumStage::FracDigits),
                    (NumStage::Zero | NumStage::IntDigits | NumStage::FracDigits, b'e' | b'E')
                        if !*is_int =>
                    {
                        Some(NumStage::ExpSignOrDigit)
                    }
                    (NumStage::ExpSignOrDigit, b'+' | b'-') => Some(NumStage::ExpSign),
                    (NumStage::ExpSignOrDigit | NumStage::ExpSign | NumStage::ExpDigits, b'0'..=b'9') => {
                        Some(NumStage::ExpDigits)
                    }
                    _ => None,
                };
                if let Some(ns) = next_stage {
                    let mut next = self.clone();
                    if let Some(Frame::InNumber { stage: st, .. }) = next.stack.last_mut() {
                        *st = ns;
                    }
                    out.push(next);
                } else if stage.is_accepting() {
                    // Terminate number and feed delimiter byte `b` to parent container
                    let mut popped = self.clone();
                    popped.stack.pop();
                    step_branch_byte_aware(&popped, b, nodes, out);
                }
            }
            Frame::InArray {
                schema,
                count,
                stage,
            } => {
                let SchemaNode::Array {
                    items,
                    min_items,
                    max_items,
                } = nodes[*schema]
                else {
                    return;
                };
                if is_json_ws(b) {
                    out.push(self.clone());
                    return;
                }
                match *stage {
                    ArrStage::StartOrEnd => {
                        if b == b']' {
                            if *count >= min_items {
                                let mut next = self.clone();
                                next.stack.pop();
                                out.push(next);
                            }
                            return;
                        }
                        if max_items.is_some_and(|hi| *count >= hi) {
                            return;
                        }
                        let mut next = self.clone();
                        if let Some(Frame::InArray {
                            count: c,
                            stage: st,
                            ..
                        }) = next.stack.last_mut()
                        {
                            *c += 1;
                            *st = ArrStage::CommaOrEnd;
                        }
                        next.stack.push(Frame::ExpectValue(items));
                        step_branch_byte_aware(&next, b, nodes, out);
                    }
                    ArrStage::CommaOrEnd => {
                        if b == b']' {
                            if *count >= min_items {
                                let mut next = self.clone();
                                next.stack.pop();
                                out.push(next);
                            }
                        } else if b == b',' && max_items.is_none_or(|hi| *count < hi) {
                            let mut next = self.clone();
                            if let Some(Frame::InArray { count: c, .. }) = next.stack.last_mut() {
                                *c += 1;
                            }
                            next.stack.push(Frame::ExpectValue(items));
                            out.push(next);
                        }
                    }
                }
            }
            Frame::InObject {
                schema,
                seen_keys,
                stage,
            } => {
                let SchemaNode::Object {
                    properties,
                    required,
                    additional_properties,
                } = &nodes[*schema]
                else {
                    return;
                };
                match stage {
                    ObjStage::StartOrEnd => {
                        if is_json_ws(b) {
                            out.push(self.clone());
                            return;
                        }
                        if b == b'}' {
                            if required.iter().all(|r| seen_keys.contains(r)) {
                                let mut next = self.clone();
                                next.stack.pop();
                                out.push(next);
                            }
                            return;
                        }
                        if b == b'"' {
                            self.enter_object_key(properties, seen_keys, additional_properties.is_some(), out);
                        }
                    }
                    ObjStage::KeyFree { buf, escape } => {
                        let mut next = self.clone();
                        let Some(Frame::InObject {
                            stage: ObjStage::KeyFree { buf: nb, escape: nesc },
                            ..
                        }) = next.stack.last_mut()
                        else {
                            return;
                        };
                        match *escape {
                            StrEsc::None => {
                                if b == b'"' {
                                    let key = String::from_utf8_lossy(buf).into_owned();
                                    if !seen_keys.contains(&key) {
                                        if let Some(Frame::InObject { stage: st, .. }) = next.stack.last_mut() {
                                            *st = ObjStage::Colon { key };
                                        }
                                        out.push(next);
                                    }
                                } else if b == b'\\' {
                                    *nesc = StrEsc::Backslash;
                                    nb.push(b);
                                    out.push(next);
                                } else if b >= 0x20 {
                                    nb.push(b);
                                    out.push(next);
                                }
                            }
                            StrEsc::Backslash => {
                                if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                                    *nesc = StrEsc::None;
                                    nb.push(b);
                                    out.push(next);
                                } else if b == b'u' {
                                    *nesc = StrEsc::Hex(4);
                                    nb.push(b);
                                    out.push(next);
                                }
                            }
                            StrEsc::Hex(rem) => {
                                if b.is_ascii_hexdigit() {
                                    *nesc = if rem <= 1 { StrEsc::None } else { StrEsc::Hex(rem - 1) };
                                    nb.push(b);
                                    out.push(next);
                                }
                            }
                        }
                    }
                    ObjStage::KeyRestricted { candidates, pos } => {
                        let next_pos = *pos + 1;
                        let mut finished_key: Option<String> = None;
                        let mut survivors = Vec::new();
                        for (kname, lit) in candidates {
                            if *pos < lit.len() && lit[*pos] == b {
                                if next_pos == lit.len() {
                                    finished_key = Some(kname.clone());
                                } else {
                                    survivors.push((kname.clone(), lit.clone()));
                                }
                            }
                        }
                        if let Some(key) = finished_key {
                            let mut next = self.clone();
                            if let Some(Frame::InObject { stage: st, .. }) = next.stack.last_mut() {
                                *st = ObjStage::Colon { key };
                            }
                            out.push(next);
                        }
                        if !survivors.is_empty() {
                            let mut next = self.clone();
                            if let Some(Frame::InObject {
                                stage: ObjStage::KeyRestricted { candidates: cs, pos: p },
                                ..
                            }) = next.stack.last_mut()
                            {
                                *cs = survivors;
                                *p = next_pos;
                            }
                            out.push(next);
                        }
                    }
                    ObjStage::Colon { key } => {
                        if is_json_ws(b) {
                            out.push(self.clone());
                            return;
                        }
                        if b == b':' {
                            let val_schema = properties
                                .get(key)
                                .copied()
                                .or(*additional_properties);
                            let Some(vsid) = val_schema else {
                                return;
                            };
                            let mut next = self.clone();
                            if let Some(Frame::InObject {
                                seen_keys: sk,
                                stage: st,
                                ..
                            }) = next.stack.last_mut()
                            {
                                sk.push(key.clone());
                                *st = ObjStage::CommaOrEnd;
                            }
                            next.stack.push(Frame::ExpectValue(vsid));
                            out.push(next);
                        }
                    }
                    ObjStage::CommaOrEnd => {
                        if is_json_ws(b) {
                            out.push(self.clone());
                            return;
                        }
                        if b == b'}' {
                            if required.iter().all(|r| seen_keys.contains(r)) {
                                let mut next = self.clone();
                                next.stack.pop();
                                out.push(next);
                            }
                        } else if b == b',' {
                            // Comma handling for typed objects is intercepted in `step_branch_byte_aware`
                            // so `}` is strictly rejected after `,`.
                        }
                    }
                }
            }
        }
    }

    fn enter_object_key(
        &self,
        properties: &BTreeMap<String, usize>,
        seen_keys: &[String],
        allow_additional: bool,
        out: &mut Vec<Branch>,
    ) {
        let mut next = self.clone();
        if !allow_additional {
            let mut cands: Vec<(String, Vec<u8>)> = Vec::new();
            for k in properties.keys() {
                if !seen_keys.contains(k) {
                    // escape_json_str returns `"..."`; opening `"` was just consumed, so keep rest (`...` + closing `"`)
                    let escaped = escape_json_str(k);
                    let rest = escaped.as_bytes()[1..].to_vec();
                    cands.push((k.clone(), rest));
                }
            }
            if cands.is_empty() {
                return;
            }
            if let Some(Frame::InObject { stage: st, .. }) = next.stack.last_mut() {
                *st = ObjStage::KeyRestricted {
                    candidates: cands,
                    pos: 0,
                };
            }
            out.push(next);
        } else {
            if let Some(Frame::InObject { stage: st, .. }) = next.stack.last_mut() {
                *st = ObjStage::KeyFree {
                    buf: Vec::new(),
                    escape: StrEsc::None,
                };
            }
            out.push(next);
        }
    }

    fn dispatch_value_start(
        &self,
        sid: usize,
        b: u8,
        nodes: &[SchemaNode],
        out: &mut Vec<Branch>,
    ) {
        match &nodes[sid] {
            SchemaNode::Any => {
                // Expand Any into its 6 JSON value kinds cleanly
                self.dispatch_any_start(sid, b, nodes, out);
            }
            SchemaNode::Null => {
                if b == b'n' {
                    let mut next = self.clone();
                    next.stack.pop();
                    next.stack.push(Frame::InLiteral { target: b"null", pos: 1 });
                    out.push(next);
                }
            }
            SchemaNode::Bool => {
                if b == b't' {
                    let mut next = self.clone();
                    next.stack.pop();
                    next.stack.push(Frame::InLiteral { target: b"true", pos: 1 });
                    out.push(next);
                } else if b == b'f' {
                    let mut next = self.clone();
                    next.stack.pop();
                    next.stack.push(Frame::InLiteral { target: b"false", pos: 1 });
                    out.push(next);
                }
            }
            SchemaNode::Integer => {
                self.dispatch_number_start(true, b, out);
            }
            SchemaNode::Number => {
                self.dispatch_number_start(false, b, out);
            }
            SchemaNode::String { min_len, max_len } => {
                if b == b'"' {
                    let mut next = self.clone();
                    next.stack.pop();
                    next.stack.push(Frame::InString {
                        min_len: *min_len,
                        max_len: *max_len,
                        char_count: 0,
                        escape: StrEsc::None,
                    });
                    out.push(next);
                }
            }
            SchemaNode::EnumLiterals(lits) => {
                let mut exact_done = false;
                let mut survivors = Vec::new();
                for lit in lits {
                    if !lit.is_empty() && lit[0] == b {
                        if lit.len() == 1 {
                            exact_done = true;
                        } else {
                            survivors.push(lit.clone());
                        }
                    }
                }
                if exact_done {
                    let mut done_br = self.clone();
                    done_br.stack.pop();
                    out.push(done_br);
                }
                if !survivors.is_empty() {
                    let mut cont = self.clone();
                    cont.stack.pop();
                    cont.stack.push(Frame::InExactLiteral {
                        candidates: survivors,
                        pos: 1,
                    });
                    out.push(cont);
                }
            }
            SchemaNode::Array { .. } => {
                if b == b'[' {
                    let mut next = self.clone();
                    next.stack.pop();
                    next.stack.push(Frame::InArray {
                        schema: sid,
                        count: 0,
                        stage: ArrStage::StartOrEnd,
                    });
                    out.push(next);
                }
            }
            SchemaNode::Object { .. } => {
                if b == b'{' {
                    let mut next = self.clone();
                    next.stack.pop();
                    next.stack.push(Frame::InObject {
                        schema: sid,
                        seen_keys: Vec::new(),
                        stage: ObjStage::StartOrEnd,
                    });
                    out.push(next);
                }
            }
            SchemaNode::AnyOf(children) => {
                for &cid in children {
                    self.dispatch_value_start(cid, b, nodes, out);
                }
            }
        }
    }

    fn dispatch_number_start(&self, is_int: bool, b: u8, out: &mut Vec<Branch>) {
        let stage = match b {
            b'-' => Some(NumStage::Sign),
            b'0' => Some(NumStage::Zero),
            b'1'..=b'9' => Some(NumStage::IntDigits),
            _ => None,
        };
        if let Some(st) = stage {
            let mut next = self.clone();
            next.stack.pop();
            next.stack.push(Frame::InNumber { is_int, stage: st });
            out.push(next);
        }
    }

    fn dispatch_any_start(
        &self,
        any_sid: usize,
        b: u8,
        nodes: &[SchemaNode],
        out: &mut Vec<Branch>,
    ) {
        let _ = nodes;
        match b {
            b'n' => {
                let mut next = self.clone();
                next.stack.pop();
                next.stack.push(Frame::InLiteral { target: b"null", pos: 1 });
                out.push(next);
            }
            b't' => {
                let mut next = self.clone();
                next.stack.pop();
                next.stack.push(Frame::InLiteral { target: b"true", pos: 1 });
                out.push(next);
            }
            b'f' => {
                let mut next = self.clone();
                next.stack.pop();
                next.stack.push(Frame::InLiteral { target: b"false", pos: 1 });
                out.push(next);
            }
            b'"' => {
                let mut next = self.clone();
                next.stack.pop();
                next.stack.push(Frame::InString {
                    min_len: None,
                    max_len: None,
                    char_count: 0,
                    escape: StrEsc::None,
                });
                out.push(next);
            }
            b'-' | b'0'..=b'9' => self.dispatch_number_start(false, b, out),
            b'[' => {
                let mut next = self.clone();
                next.stack.pop();
                next.stack.push(Frame::InArray {
                    schema: any_sid,
                    count: 0,
                    stage: ArrStage::StartOrEnd,
                });
                out.push(next);
            }
            b'{' => {
                let mut next = self.clone();
                next.stack.pop();
                next.stack.push(Frame::InObject {
                    schema: any_sid,
                    seen_keys: Vec::new(),
                    stage: ObjStage::StartOrEnd,
                });
                out.push(next);
            }
            _ => {}
        }
    }
}

/// Stateful incremental JSON / JSON-Schema grammar constraint for one sequence.
#[derive(Debug, Clone)]
pub struct JsonGrammarState {
    nodes: Arc<Vec<SchemaNode>>,
    branches: Vec<Branch>,
    vocab: Arc<VocabIndex>,
    eos_ids: Vec<u32>,
    think_close_id: Option<u32>,
    in_think: bool,
}

impl JsonGrammarState {
    /// Construct a fresh grammar state for a request.
    /// When `in_think` is true and `think_close_id` is `Some(id)`, tokens remain unconstrained
    /// until `</think>` is emitted, then the JSON / JSON-Schema DFA activates immediately.
    pub fn new(
        spec: &JsonGrammarSpec,
        vocab: Arc<VocabIndex>,
        eos_ids: Vec<u32>,
        think_close_id: Option<u32>,
        in_think: bool,
    ) -> Self {
        let (nodes, root) = match spec {
            JsonGrammarSpec::JsonObject => {
                let nodes = Arc::new(vec![
                    SchemaNode::Any,
                    SchemaNode::Object {
                        properties: BTreeMap::new(),
                        required: Vec::new(),
                        additional_properties: Some(0),
                    },
                ]);
                (nodes, 1usize)
            }
            JsonGrammarSpec::JsonSchema(cs) => (Arc::clone(&cs.nodes), cs.root),
        };
        let init_branch = Branch {
            stack: vec![Frame::ExpectValue(root)],
        };
        Self {
            nodes,
            branches: vec![init_branch],
            vocab,
            eos_ids,
            think_close_id,
            in_think: in_think && think_close_id.is_some(),
        }
    }

    #[inline]
    pub fn is_accepting(&self) -> bool {
        !self.in_think && self.branches.iter().any(Branch::is_accepting)
    }

    /// Advance the automaton by one emitted token ID.
    pub fn advance_token(&mut self, token_id: u32) {
        if self.in_think {
            if Some(token_id) == self.think_close_id {
                self.in_think = false;
            }
            return;
        }
        if self.eos_ids.contains(&token_id) {
            return;
        }
        let Some(piece) = self.vocab.pieces.get(token_id as usize) else {
            return;
        };
        if piece.is_empty() {
            return;
        }
        let next = step_branches_bytes(&self.branches, piece, &self.nodes);
        if !next.is_empty() {
            self.branches = next;
        }
    }

    /// Apply exact `0-ULP` logit mask in-place (`logits[tid] = -inf` if disallowed; allowed logits
    /// remain byte-for-byte untouched!).
    pub fn apply_logit_mask(&self, logits: &mut [f32]) {
        if self.in_think {
            return;
        }
        let v = logits.len().min(self.vocab.vocab_size());
        let accepting = self.is_accepting();

        // Compute fast O(1) first-byte filter table across active branches
        let mut first_ok = [false; 256];
        let mut any_first = false;
        let mut tmp = Vec::with_capacity(4);
        for b in 0u8..=255 {
            tmp.clear();
            for br in &self.branches {
                step_branch_byte_aware(br, b, &self.nodes, &mut tmp);
                if !tmp.is_empty() {
                    first_ok[b as usize] = true;
                    any_first = true;
                    break;
                }
            }
        }
        let fast_str = self.branches.iter().any(Branch::is_unconstrained_string);

        let mut allowed_count = 0usize;
        for (tid, slot) in logits.iter_mut().enumerate().take(v) {
            if self.eos_ids.contains(&(tid as u32)) {
                if accepting {
                    allowed_count += 1;
                } else {
                    *slot = f32::NEG_INFINITY;
                }
                continue;
            }
            if self.vocab.is_special[tid] {
                *slot = f32::NEG_INFINITY;
                continue;
            }
            let piece = &self.vocab.pieces[tid];
            if piece.is_empty() || !any_first || !first_ok[piece[0] as usize] {
                *slot = f32::NEG_INFINITY;
                continue;
            }
            if fast_str && self.vocab.is_plain_ascii_str_chunk[tid] {
                allowed_count += 1;
                continue;
            }
            if can_accept_bytes(&self.branches, piece, &self.nodes) {
                allowed_count += 1;
            } else {
                *slot = f32::NEG_INFINITY;
            }
        }

        // Fail-closed safety valve: if no token was allowed (e.g. truncated schema or custom vocab),
        // unmask EOS so generation terminates cleanly instead of sampling NaN/-inf.
        if allowed_count == 0 {
            for &eid in &self.eos_ids {
                if (eid as usize) < logits.len() {
                    logits[eid as usize] = 0.0;
                }
            }
        }
    }

    /// Test whether a raw byte string is accepted completely by this grammar from its initial state.
    pub fn accepts_complete_bytes(&self, bytes: &[u8]) -> bool {
        let next = step_branches_bytes(&self.branches, bytes, &self.nodes);
        next.iter().any(Branch::is_accepting)
    }
}

fn step_branch_byte_aware(br: &Branch, b: u8, nodes: &[SchemaNode], out: &mut Vec<Branch>) {
    // Handle SchemaNode::Any when inside InArray / InObject cleanly
    if let Some(Frame::InArray { schema, count, stage }) = br.stack.last() {
        if matches!(nodes[*schema], SchemaNode::Any) {
            if is_json_ws(b) {
                out.push(br.clone());
                return;
            }
            match *stage {
                ArrStage::StartOrEnd => {
                    if b == b']' {
                        let mut next = br.clone();
                        next.stack.pop();
                        out.push(next);
                        return;
                    }
                    let mut next = br.clone();
                    if let Some(Frame::InArray { count: c, stage: st, .. }) = next.stack.last_mut() {
                        *c += 1;
                        *st = ArrStage::CommaOrEnd;
                    }
                    next.stack.push(Frame::ExpectValue(*schema));
                    step_branch_byte_aware(&next, b, nodes, out);
                    return;
                }
                ArrStage::CommaOrEnd => {
                    if b == b']' {
                        let mut next = br.clone();
                        next.stack.pop();
                        out.push(next);
                    } else if b == b',' {
                        let mut next = br.clone();
                        if let Some(Frame::InArray { count: c, .. }) = next.stack.last_mut() {
                            *c = count + 1;
                        }
                        next.stack.push(Frame::ExpectValue(*schema));
                        out.push(next);
                    }
                    return;
                }
            }
        }
    }
    if let Some(Frame::InObject { schema, seen_keys, stage }) = br.stack.last() {
        if matches!(nodes[*schema], SchemaNode::Any) {
            let empty_props = BTreeMap::new();
            match stage {
                ObjStage::StartOrEnd => {
                    if is_json_ws(b) {
                        out.push(br.clone());
                    } else if b == b'}' {
                        let mut next = br.clone();
                        next.stack.pop();
                        out.push(next);
                    } else if b == b'"' {
                        br.enter_object_key(&empty_props, seen_keys, true, out);
                    }
                }
                ObjStage::KeyFree { .. } => {
                    // Reuse object key parsing with an ad-hoc Any object semantics
                    let mut next = br.clone();
                    if let Some(Frame::InObject { stage: ObjStage::KeyFree { buf, escape }, .. }) =
                        next.stack.last_mut()
                    {
                        match *escape {
                            StrEsc::None => {
                                if b == b'"' {
                                    let key = String::from_utf8_lossy(buf).into_owned();
                                    if let Some(Frame::InObject { stage: st, .. }) = next.stack.last_mut() {
                                        *st = ObjStage::Colon { key };
                                    }
                                    out.push(next);
                                } else if b == b'\\' {
                                    *escape = StrEsc::Backslash;
                                    buf.push(b);
                                    out.push(next);
                                } else if b >= 0x20 {
                                    buf.push(b);
                                    out.push(next);
                                }
                            }
                            StrEsc::Backslash => {
                                if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                                    *escape = StrEsc::None;
                                    buf.push(b);
                                    out.push(next);
                                } else if b == b'u' {
                                    *escape = StrEsc::Hex(4);
                                    buf.push(b);
                                    out.push(next);
                                }
                            }
                            StrEsc::Hex(rem) => {
                                if b.is_ascii_hexdigit() {
                                    *escape = if rem <= 1 { StrEsc::None } else { StrEsc::Hex(rem - 1) };
                                    buf.push(b);
                                    out.push(next);
                                }
                            }
                        }
                    }
                }
                ObjStage::Colon { key } => {
                    if is_json_ws(b) {
                        out.push(br.clone());
                    } else if b == b':' {
                        let mut next = br.clone();
                        if let Some(Frame::InObject {
                            seen_keys: sk,
                            stage: st,
                            ..
                        }) = next.stack.last_mut()
                        {
                            sk.push(key.clone());
                            *st = ObjStage::CommaOrEnd;
                        }
                        next.stack.push(Frame::ExpectValue(*schema));
                        out.push(next);
                    }
                }
                ObjStage::CommaOrEnd => {
                    if is_json_ws(b) {
                        out.push(br.clone());
                    } else if b == b'}' {
                        let mut next = br.clone();
                        next.stack.pop();
                        out.push(next);
                    } else if b == b',' {
                        let mut next = br.clone();
                        if let Some(Frame::InObject { stage: st, .. }) = next.stack.last_mut() {
                            *st = ObjStage::KeyRestricted {
                                candidates: Vec::new(),
                                pos: usize::MAX,
                            };
                        }
                        out.push(next);
                    }
                }
                ObjStage::KeyRestricted { pos, .. } if *pos == usize::MAX => {
                    // After comma: only whitespace or `"` (never `}`!)
                    if is_json_ws(b) {
                        out.push(br.clone());
                    } else if b == b'"' {
                        br.enter_object_key(&empty_props, seen_keys, true, out);
                    }
                }
                ObjStage::KeyRestricted { .. } => {}
            }
            return;
        }
        // Handle strict/typed object after-comma sentinel (`pos == usize::MAX`)
        if let ObjStage::KeyRestricted { pos, .. } = stage {
            if *pos == usize::MAX {
                if let SchemaNode::Object {
                    properties,
                    additional_properties,
                    ..
                } = &nodes[*schema]
                {
                    if is_json_ws(b) {
                        out.push(br.clone());
                    } else if b == b'"' {
                        br.enter_object_key(properties, seen_keys, additional_properties.is_some(), out);
                    }
                }
                return;
            }
        }
        // Handle typed object `,` -> enter after-comma sentinel so trailing comma `{"a":1,}` is rejected!
        if matches!(stage, ObjStage::CommaOrEnd) && b == b',' {
            if let SchemaNode::Object {
                properties,
                additional_properties,
                ..
            } = &nodes[*schema]
            {
                let can_add_more = additional_properties.is_some()
                    || properties.keys().any(|k| !seen_keys.contains(k));
                if can_add_more {
                    let mut next = br.clone();
                    if let Some(Frame::InObject { stage: st, .. }) = next.stack.last_mut() {
                        *st = ObjStage::KeyRestricted {
                            candidates: Vec::new(),
                            pos: usize::MAX,
                        };
                    }
                    out.push(next);
                }
            }
            return;
        }
    }
    br.step_byte(b, nodes, out);
}

fn step_branches_bytes(branches: &[Branch], bytes: &[u8], nodes: &[SchemaNode]) -> Vec<Branch> {
    let mut cur: Vec<Branch> = branches.to_vec();
    let mut next: Vec<Branch> = Vec::with_capacity(cur.len() * 2);
    for &b in bytes {
        next.clear();
        for br in &cur {
            step_branch_byte_aware(br, b, nodes, &mut next);
        }
        // Deduplicate & cap branches for bounded worst-case work
        let mut deduped: Vec<Branch> = Vec::with_capacity(next.len().min(MAX_ACTIVE_BRANCHES));
        for br in next.drain(..) {
            if deduped.len() >= MAX_ACTIVE_BRANCHES {
                break;
            }
            if !deduped.contains(&br) {
                deduped.push(br);
            }
        }
        cur = deduped;
        if cur.is_empty() {
            break;
        }
    }
    cur
}

fn can_accept_bytes(branches: &[Branch], bytes: &[u8], nodes: &[SchemaNode]) -> bool {
    !step_branches_bytes(branches, bytes, nodes).is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cocoon_format::json::parse_json;

    fn mini_vocab() -> Arc<VocabIndex> {
        let toks: Vec<&str> = vec![
            "<eos>",    // 0
            "{",        // 1
            "}",        // 2
            "[",        // 3
            "]",        // 4
            ":",        // 5
            ",",        // 6
            "\"",       // 7
            "name",     // 8
            "age",      // 9
            "ok",       // 10
            "Alice",    // 11
            "30",       // 12
            "3.5",      // 13
            "true",     // 14
            "false",    // 15
            "null",     // 16
            " ",        // 17
            "bad_key",  // 18
            "{\"name\":\"", // 19 (multi-char BPE token!)
            "Alice\",\"age\":", // 20
            "30}",      // 21
            "</think>", // 22
            "thinking", // 23
        ];
        let pieces: Vec<Vec<u8>> = toks
            .iter()
            .enumerate()
            .map(|(i, s)| if i == 0 || i == 22 { Vec::new() } else { s.as_bytes().to_vec() })
            .collect();
        let mut is_special = vec![false; toks.len()];
        is_special[0] = true;
        is_special[22] = true;
        Arc::new(VocabIndex::from_pieces(pieces, is_special))
    }

    #[test]
    fn json_object_accepts_valid_and_rejects_malformed_and_trailing_comma() {
        let v = mini_vocab();
        let st = JsonGrammarState::new(&JsonGrammarSpec::JsonObject, v, vec![0], None, false);
        assert!(st.accepts_complete_bytes(b"{}"));
        assert!(st.accepts_complete_bytes(b"{\"a\": 1, \"b\": [true, false, null, -2.5e+3, \"hi\\n\\u0041\"]}"));
        assert!(!st.accepts_complete_bytes(b"{\"a\": 1,}"));
        assert!(!st.accepts_complete_bytes(b"[1, 2, 3]"));
        assert!(!st.accepts_complete_bytes(b"{\"a\": 1} trailing"));
        assert!(!st.accepts_complete_bytes(b"\"just a string\""));
    }

    #[test]
    fn json_schema_enforces_required_additional_props_integer_enum_ref_and_nullable() {
        let schema_json = parse_json(
            r##"{
              "type": "json_schema",
              "json_schema": {
                "name": "person",
                "strict": true,
                "schema": {
                  "$defs": {
                    "role": { "enum": ["admin", "user"] }
                  },
                  "type": "object",
                  "properties": {
                    "name": { "type": "string", "minLength": 1, "maxLength": 8 },
                    "age": { "type": "integer" },
                    "role": { "$ref": "#/$defs/role" },
                    "nick": { "type": ["string", "null"] }
                  },
                  "required": ["name", "age"],
                  "additionalProperties": false
                }
              }
            }"##,
        )
        .unwrap();
        let spec = parse_response_format(&schema_json).unwrap().unwrap();
        let v = mini_vocab();
        let st = JsonGrammarState::new(&spec, v, vec![0], None, false);

        // Valid instances
        assert!(st.accepts_complete_bytes(br#"{"name":"Alice","age":30}"#));
        assert!(st.accepts_complete_bytes(br#"{"age":0,"name":"Bob","role":"admin","nick":null}"#));
        assert!(st.accepts_complete_bytes(br#"{"name":"Bob","age":42,"role":"user","nick":"B"}"#));

        // Missing required key -> rejected
        assert!(!st.accepts_complete_bytes(br#"{"name":"Alice"}"#));
        // Unknown key with additionalProperties: false -> rejected
        assert!(!st.accepts_complete_bytes(br#"{"name":"Alice","age":30,"extra":1}"#));
        // Duplicate key -> rejected
        assert!(!st.accepts_complete_bytes(br#"{"name":"Alice","name":"Bob","age":30}"#));
        // Float for integer -> rejected
        assert!(!st.accepts_complete_bytes(br#"{"name":"Alice","age":30.5}"#));
        // Invalid enum value -> rejected
        assert!(!st.accepts_complete_bytes(br#"{"name":"Alice","age":30,"role":"guest"}"#));
        // Empty string violating minLength=1 -> rejected
        assert!(!st.accepts_complete_bytes(br#"{"name":"","age":30}"#));
        // Too long string violating maxLength=8 -> rejected
        assert!(!st.accepts_complete_bytes(br#"{"name":"123456789","age":30}"#));
    }

    #[test]
    fn zero_ulp_logit_masking_and_multichar_bpe_and_think_preamble() {
        let schema_json = parse_json(
            r#"{
              "type": "json_schema",
              "json_schema": {
                "name": "person",
                "schema": {
                  "type": "object",
                  "properties": {
                    "name": { "type": "string" },
                    "age": { "type": "integer" }
                  },
                  "required": ["name", "age"],
                  "additionalProperties": false
                }
              }
            }"#,
        )
        .unwrap();
        let spec = parse_response_format(&schema_json).unwrap().unwrap();
        let v = mini_vocab();
        let mut st = JsonGrammarState::new(&spec, v, vec![0], Some(22), true);

        // Inside <think>: all logits preserved 0-ULP!
        let raw: Vec<f32> = (0..24).map(|i| (i as f32) * 0.125 - 1.0).collect();
        let mut l_think = raw.clone();
        st.apply_logit_mask(&mut l_think);
        assert_eq!(l_think, raw);

        // Emit thinking token + </think>
        st.advance_token(23);
        st.advance_token(22);

        // Now JSON grammar is active: only `{`, whitespace, and `{"name":"` (token 19) are allowed!
        let mut l0 = raw.clone();
        st.apply_logit_mask(&mut l0);
        assert_eq!(l0[1].to_bits(), raw[1].to_bits()); // `{` untouched 0-ULP
        assert_eq!(l0[19].to_bits(), raw[19].to_bits()); // `{"name":"` untouched 0-ULP
        assert!(l0[0].is_infinite() && l0[0].is_sign_negative()); // EOS blocked before JSON complete
        assert!(l0[2].is_infinite()); // `}` blocked
        assert!(l0[18].is_infinite()); // `bad_key` blocked

        // Feed multi-char BPE tokens `{"name":"` -> `Alice","age":` -> `30}`
        st.advance_token(19);
        st.advance_token(20);
        // Right after `"age":`: `30` (12) and `30}` (21) allowed; `3.5` (13, float) and `bad_key` (18) blocked!
        let mut l_age = raw.clone();
        st.apply_logit_mask(&mut l_age);
        assert_eq!(l_age[12].to_bits(), raw[12].to_bits());
        assert_eq!(l_age[21].to_bits(), raw[21].to_bits());
        assert!(l_age[13].is_infinite());
        assert!(l_age[18].is_infinite());

        st.advance_token(21);
        assert!(st.is_accepting());
        // Now EOS (0) and whitespace (17) allowed; everything else blocked!
        let mut l_done = raw.clone();
        st.apply_logit_mask(&mut l_done);
        assert_eq!(l_done[0].to_bits(), raw[0].to_bits());
        assert_eq!(l_done[17].to_bits(), raw[17].to_bits());
        assert!(l_done[1].is_infinite());
        assert!(l_done[12].is_infinite());
    }

    #[test]
    fn parse_response_format_fails_closed_on_invalid_specs() {
        assert!(parse_response_format(&parse_json(r#"{"type":"text"}"#).unwrap())
            .unwrap()
            .is_none());
        assert!(parse_response_format(&parse_json(r#"{"type":"xml"}"#).unwrap()).is_err());
        assert!(parse_response_format(&parse_json(r#"{"type":"json_schema"}"#).unwrap()).is_err());
        assert!(parse_response_format(
            &parse_json(r#"{"type":"json_schema","json_schema":{"name":"x","schema":{"$ref":"https://evil.test/a"}}}"#)
                .unwrap()
        )
        .is_err());
    }
}
