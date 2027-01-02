//! Zero-dependency pure-Rust HuggingFace `tokenizer.json` Byte-Level BPE Tokenizer (`cocoon-tok`).
//!
//! Features:
//! - Parses HuggingFace `tokenizer.json` (`model.vocab`, `model.merges` in both v0.20 array and
//!   legacy string formats, and `added_tokens`).
//! - Exact GPT-2 ByteLevel regex pre-tokenizer (hand-written UTF-8 scanner, zero regex crate).
//! - Exact 256-byte GPT-2 `bytes_to_unicode` / `unicode_to_bytes` bijection.
//! - UTF-8-safe incremental `StreamDecoder` for SSE token-by-token streaming.
//! - Built-in chat template formatter for OLMoE-1B-7B-Instruct (and ChatML fallback).

use cocoon_format::gguf::{GgufFile, GgufValue};
use cocoon_format::json::{escape_json_str, parse_json, JsonValue};
use cocoon_format::FormatError;
use std::collections::{HashMap, HashSet};

pub mod muse;
pub use muse::{parse_muse_glimmer_output, MuseParsedOutput, MuseStreamDelta, MuseStreamParser};
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::path::Path;

pub mod jinja;

/// Zero-dependency deterministic FxHash for hot BPE merge & per-call piece-cache lookups.
#[derive(Default)]
struct FxHasher(u64);

impl FxHasher {
    const K: u64 = 0x517cc1b727220a95;
    #[inline]
    fn add_word(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            self.add_word(w);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as u64;
            self.add_word(w);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            self.add_word(b as u64);
        }
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_word(i as u64);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_word(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_word(i as u64);
    }
}

#[derive(Default, Clone, Copy)]
struct FxBuildHasher;

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;
    #[inline]
    fn build_hasher(&self) -> FxHasher {
        FxHasher(0)
    }
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone)]
pub struct RichChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ChatToolCall>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

impl From<ChatMessage> for RichChatMessage {
    fn from(m: ChatMessage) -> Self {
        Self {
            role: m.role,
            content: m.content,
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ToolDef {
    pub name: String,
    /// Full OpenAI tool JSON (`{"type":"function","function":{...}}`).
    pub raw_json: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

#[derive(Debug, Clone)]
struct AddedTok {
    content: String,
    id: u32,
}

pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    id_to_piece: Vec<String>,
    merges: HashMap<(String, String), usize>,
    /// Fast zero-alloc integer-ID BPE merge table: `(sym_a, sym_b) -> (rank, sym_ab)`.
    merges_id: HashMap<(u32, u32), (u32, u32), FxBuildHasher>,
    /// Maps each symbol ID (vocab + any synthetic merge intermediate) to its final vocab ID (`u32::MAX` if synthetic).
    sym_to_vocab: Vec<u32>,
    /// Direct byte -> symbol ID table for GPT-2 byte-level BPE (`u32::MAX` if absent).
    byte_to_sym: [u32; 256],
    /// Direct char -> symbol ID table for SentencePiece BPE (`is_sp_bpe`).
    char_to_sym: HashMap<char, u32, FxBuildHasher>,
    added_tokens: Vec<AddedTok>,
    /// Fast O(1) membership set for `added_tokens` IDs during decode.
    added_id_set: HashSet<u32, FxBuildHasher>,
    /// Fast 256-byte lookup table: true iff any non-empty `added_tokens` entry starts with byte `b`.
    added_first_byte: [bool; 256],
    special_ids: HashSet<u32>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    /// Optional raw-byte tiktoken mode (`tiktoken.model`, e.g. Qwen4 / Kvark-Sparkle-2.0)
    /// or Mistral `tekken.json` raw-byte BPE.
    tiktoken_ranks: HashMap<Vec<u8>, u32>,
    tiktoken_raw: Vec<Vec<u8>>,
    is_tiktoken: bool,
    is_tekken: bool,
    /// Qwen4 / Kvark-Sparkle-2.2 GGUF (`general.architecture = "qwen4exp"`) GPT-2 BPE mode.
    is_qwen4_gguf: bool,
    /// SentencePiece-style BPE (`▁` space replacement + `<0xXX>` byte fallback, e.g. Gemma-4).
    is_sp_bpe: bool,
    /// SentencePiece Unigram model (`tokenizer.json` `"type": "Unigram"`, Viterbi DP encoder).
    is_unigram: bool,
    unigram_add_prefix_space: bool,
    unigram_pieces: HashMap<String, (u32, f64), FxBuildHasher>,
    unigram_max_piece_len: usize,
    unk_id: Option<u32>,
    /// Qwen3.8 `chat_template.jinja` detected (default xhigh reasoning system prompt + prior assistant `<think>\n\n</think>\n\n`).
    is_qwen38_template: bool,
    /// OLMoE / Tulu `<|user|>` / `<|assistant|>` template explicitly detected in config/jinja.
    is_olmoe_template: bool,
    /// Optional HF `chat_template.jinja` / `tokenizer_config.json["chat_template"]` evaluated fail-closed.
    chat_template_jinja: Option<String>,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    pub bos_token: String,
    pub eos_token: String,
}

fn json_token_str(v: &JsonValue) -> Option<&str> {
    v.as_str()
        .or_else(|| v.get("content").and_then(|c| c.as_str()))
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut is_direct = [false; 256];
    for b in 33u16..=126 {
        is_direct[b as usize] = true;
    }
    for b in 161u16..=172 {
        is_direct[b as usize] = true;
    }
    for b in 174u16..=255 {
        is_direct[b as usize] = true;
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for b in 0usize..256 {
        let ch = if is_direct[b] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        b2c[b] = ch;
        c2b.insert(ch, b as u8);
    }
    (b2c, c2b)
}

fn find_main_gguf_in_dir(dir: &Path) -> Option<std::path::PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    let mut cands: Vec<std::path::PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let is_gguf = p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        if !is_gguf {
            continue;
        }
        let name_lc = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if name_lc.contains("dflash") || name_lc.contains("drafter") || name_lc.contains("mmproj") {
            continue;
        }
        cands.push(p);
    }
    cands.sort();
    if cands.len() == 1 {
        cands.into_iter().next()
    } else {
        None
    }
}

impl BpeTokenizer {
    /// Load a HuggingFace `tokenizer.json`, `tiktoken.model` (Qwen4 / Kvark-Sparkle-2.0),
    /// Mistral `tekken.json`, or an embedded GGUF tokenizer (`.gguf` file or directory
    /// containing a main `.gguf` without external tokenizer files), plus optional sibling
    /// `tokenizer_config.json` & `chat_template.jinja`.
    pub fn from_dir(dir: &Path) -> Result<Self, FormatError> {
        if dir.is_file()
            && dir
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            return Self::from_gguf_file(dir);
        }
        let tiktoken_path = dir.join("tiktoken.model");
        let tekken_path = dir.join("tekken.json");
        let tok_path = dir.join("tokenizer.json");
        if tiktoken_path.exists() && !tok_path.exists() {
            return Self::from_tiktoken_dir(dir);
        }
        if tekken_path.exists() && !tok_path.exists() {
            return Self::from_tekken_dir(dir);
        }
        if !tok_path.exists() {
            if let Some(gguf_path) = find_main_gguf_in_dir(dir) {
                return Self::from_gguf_file(&gguf_path);
            }
        }
        let mut tok = Self::from_file(&tok_path)?;
        tok.load_dir_chat_metadata(dir);
        Ok(tok)
    }

    /// Load an embedded zero-external-file tokenizer directly from a `.gguf` file header
    /// (`tokenizer.ggml.{tokens,merges,token_type,scores,model,pre,bos_token_id,eos_token_id}`
    /// and `tokenizer.chat_template`). Works on 60+ GiB GGUF files via header-only reads!
    pub fn from_gguf_file(path: &Path) -> Result<Self, FormatError> {
        let gf = GgufFile::open_header_only(path, true)?;
        let tokens = gf
            .get_str_array("tokenizer.ggml.tokens")
            .ok_or(FormatError::InvalidHeader)?;
        if tokens.is_empty() {
            return Err(FormatError::InvalidHeader);
        }
        let arch = gf.get_str("general.architecture").unwrap_or("");
        let ggml_model = gf.get_str("tokenizer.ggml.model").unwrap_or("gpt2");
        let ggml_pre = gf.get_str("tokenizer.ggml.pre").unwrap_or("");
        let is_qwen4_gguf = arch.starts_with("qwen4");

        let token_types: Vec<u64> = gf.get_u64_array("tokenizer.ggml.token_type").unwrap_or_default();
        let merges_arr: &[String] = gf.get_str_array("tokenizer.ggml.merges").unwrap_or(&[]);
        let scores: &[f32] = match gf.metadata.get("tokenizer.ggml.scores") {
            Some(GgufValue::F32Array(v)) => v.as_slice(),
            _ => &[],
        };

        let is_spm_family = matches!(ggml_model, "llama" | "spm" | "t5");
        let is_unigram = is_spm_family && merges_arr.is_empty() && !scores.is_empty();
        let is_sp_bpe = is_spm_family && !is_unigram;

        let n_vocab = tokens.len();
        let mut vocab: HashMap<String, u32> = HashMap::with_capacity(n_vocab + 64);
        let mut id_to_piece: Vec<String> = Vec::with_capacity(n_vocab);
        let mut added_tokens: Vec<AddedTok> = Vec::new();
        let mut special_ids: HashSet<u32> = HashSet::new();
        let mut unigram_pieces: HashMap<String, (u32, f64), FxBuildHasher> =
            HashMap::with_capacity_and_hasher(if is_unigram { n_vocab } else { 0 }, FxBuildHasher);
        let mut unigram_max_piece_len = 0usize;

        for (idx, tok_str) in tokens.iter().enumerate() {
            let id = idx as u32;
            id_to_piece.push(tok_str.clone());
            vocab.entry(tok_str.clone()).or_insert(id);
            let ttype = token_types.get(idx).copied().unwrap_or(1);
            let fallback_special = token_types.is_empty()
                && ((tok_str.starts_with("<|") && tok_str.ends_with("|>"))
                    || tok_str == "<s>"
                    || tok_str == "</s>");
            let fallback_user_def = token_types.is_empty()
                && matches!(tok_str.as_str(), "<think>" | "</think>" | "<tool_call>" | "</tool_call>");
            if ttype == 3 || fallback_special {
                special_ids.insert(id);
                if !tok_str.is_empty() {
                    added_tokens.push(AddedTok {
                        content: tok_str.clone(),
                        id,
                    });
                }
            } else if (ttype == 4 || fallback_user_def) && !tok_str.is_empty() {
                added_tokens.push(AddedTok {
                    content: tok_str.clone(),
                    id,
                });
            }
            if is_unigram
                && !tok_str.is_empty()
                && !(tok_str.len() == 6 && tok_str.starts_with("<0x") && tok_str.ends_with('>'))
            {
                let sc = scores.get(idx).copied().unwrap_or(0.0) as f64;
                unigram_max_piece_len = unigram_max_piece_len.max(tok_str.len());
                unigram_pieces.insert(tok_str.clone(), (id, sc));
            }
        }
        added_tokens.sort_by_key(|a| std::cmp::Reverse(a.content.len()));
        let mut added_first_byte = [false; 256];
        for at in &added_tokens {
            if let Some(&b0) = at.content.as_bytes().first() {
                added_first_byte[b0 as usize] = true;
            }
        }
        let mut added_id_set: HashSet<u32, FxBuildHasher> =
            HashSet::with_capacity_and_hasher(added_tokens.len(), FxBuildHasher);
        for at in &added_tokens {
            added_id_set.insert(at.id);
        }

        let mut merges = HashMap::new();
        let mut piece_to_sym: HashMap<String, u32, FxBuildHasher> =
            HashMap::with_capacity_and_hasher(if is_unigram { 0 } else { n_vocab + 1024 }, FxBuildHasher);
        let mut sym_to_vocab: Vec<u32> = if is_unigram { Vec::new() } else { vec![u32::MAX; n_vocab] };
        let mut merges_id: HashMap<(u32, u32), (u32, u32), FxBuildHasher> =
            HashMap::with_hasher(FxBuildHasher);

        if !is_unigram {
            merges.reserve(merges_arr.len());
            merges_id.reserve(merges_arr.len());
            for (piece, &id) in &vocab {
                piece_to_sym.insert(piece.clone(), id);
                sym_to_vocab[id as usize] = id;
            }
            let intern_sym = |s: &str, p2s: &mut HashMap<String, u32, FxBuildHasher>, s2v: &mut Vec<u32>| -> u32 {
                if let Some(&id) = p2s.get(s) {
                    id
                } else {
                    let id = s2v.len() as u32;
                    s2v.push(u32::MAX);
                    p2s.insert(s.to_string(), id);
                    id
                }
            };
            let mut merged_buf = String::with_capacity(64);
            for (rank, m) in merges_arr.iter().enumerate() {
                if let Some((a, b)) = m.split_once(' ') {
                    merges.insert((a.to_string(), b.to_string()), rank);
                    let id_a = intern_sym(a, &mut piece_to_sym, &mut sym_to_vocab);
                    let id_b = intern_sym(b, &mut piece_to_sym, &mut sym_to_vocab);
                    merged_buf.clear();
                    merged_buf.push_str(a);
                    merged_buf.push_str(b);
                    let id_ab = intern_sym(&merged_buf, &mut piece_to_sym, &mut sym_to_vocab);
                    merges_id.insert((id_a, id_b), (rank as u32, id_ab));
                }
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let mut byte_to_sym = [u32::MAX; 256];
        let mut ch_buf = [0u8; 4];
        for b in 0usize..256 {
            let s = byte_to_char[b].encode_utf8(&mut ch_buf);
            if let Some(&id) = piece_to_sym.get(s) {
                byte_to_sym[b] = id;
            }
        }
        let mut char_to_sym: HashMap<char, u32, FxBuildHasher> =
            HashMap::with_capacity_and_hasher(if is_sp_bpe { 4096 } else { 0 }, FxBuildHasher);
        if is_sp_bpe {
            for (piece, &sym) in &piece_to_sym {
                let mut it = piece.chars();
                if let (Some(ch), None) = (it.next(), it.next()) {
                    char_to_sym.insert(ch, sym);
                }
            }
        }

        let bos_id = gf
            .get_u64("tokenizer.ggml.bos_token_id")
            .and_then(|v| if (v as usize) < n_vocab { Some(v as u32) } else { None });
        let bos_token = bos_id
            .and_then(|id| id_to_piece.get(id as usize).cloned())
            .unwrap_or_default();
        let eos_id = gf
            .get_u64("tokenizer.ggml.eos_token_id")
            .and_then(|v| if (v as usize) < n_vocab { Some(v as u32) } else { None })
            .or_else(|| vocab.get("<|im_end|>").copied())
            .or_else(|| vocab.get("<|endoftext|>").copied());
        let eos_token = eos_id
            .and_then(|id| id_to_piece.get(id as usize).cloned())
            .unwrap_or_default();
        let unk_id = gf
            .get_u64("tokenizer.ggml.unknown_token_id")
            .and_then(|v| if (v as usize) < n_vocab { Some(v as u32) } else { None });
        let unigram_add_prefix_space = is_unigram
            && gf.get_bool("tokenizer.ggml.add_space_prefix").unwrap_or(true);
        let _ = ggml_pre;

        let mut tok = Self {
            vocab,
            id_to_piece,
            merges,
            merges_id,
            sym_to_vocab,
            byte_to_sym,
            char_to_sym,
            added_tokens,
            added_id_set,
            added_first_byte,
            special_ids,
            byte_to_char,
            char_to_byte,
            tiktoken_ranks: HashMap::new(),
            tiktoken_raw: Vec::new(),
            is_tiktoken: false,
            is_tekken: false,
            is_qwen4_gguf,
            is_sp_bpe,
            is_unigram,
            unigram_add_prefix_space,
            unigram_pieces,
            unigram_max_piece_len,
            unk_id,
            is_qwen38_template: false,
            is_olmoe_template: false,
            chat_template_jinja: None,
            bos_id,
            eos_id,
            bos_token,
            eos_token,
        };
        if let Some(tpl) = gf.get_str("tokenizer.chat_template") {
            tok.set_chat_template(tpl.to_string());
        }
        Ok(tok)
    }

    fn load_dir_chat_metadata(&mut self, dir: &Path) {
        let cfg_path = dir.join("tokenizer_config.json");
        if cfg_path.exists() {
            if let Ok(txt) = fs::read_to_string(&cfg_path) {
                if txt.contains("Reasoning effort is set to xhigh. Please think carefully") {
                    self.is_qwen38_template = true;
                }
                if txt.contains("<|user|>") && txt.contains("<|assistant|>") {
                    self.is_olmoe_template = true;
                }
                if let Ok(j) = parse_json(&txt) {
                    if let Some(eos) = j.get("eos_token").and_then(json_token_str) {
                        self.eos_token = eos.to_string();
                        self.eos_id = self.token_to_id(eos);
                    }
                    if let Some(bos) = j.get("bos_token").and_then(json_token_str) {
                        self.bos_token = bos.to_string();
                        self.bos_id = self.token_to_id(bos);
                    }
                    if let Some(tpl) = j.get("chat_template").and_then(|v| v.as_str()) {
                        if !tpl.trim().is_empty() {
                            self.chat_template_jinja = Some(tpl.to_string());
                        }
                    }
                }
            }
        }
        let jinja_path = dir.join("chat_template.jinja");
        if jinja_path.exists() {
            if let Ok(jtxt) = fs::read_to_string(&jinja_path) {
                if jtxt.contains("Reasoning effort is set to xhigh. Please think carefully") {
                    self.is_qwen38_template = true;
                }
                if jtxt.contains("<|user|>") && jtxt.contains("<|assistant|>") {
                    self.is_olmoe_template = true;
                }
                if !jtxt.trim().is_empty() {
                    self.chat_template_jinja = Some(jtxt);
                }
            }
        }
    }

    /// Attach or override the Jinja2 chat template evaluated fail-closed when no built-in formatter matches.
    pub fn set_chat_template(&mut self, tpl: String) {
        if tpl.contains("Reasoning effort is set to xhigh. Please think carefully") {
            self.is_qwen38_template = true;
        }
        if tpl.contains("<|user|>") && tpl.contains("<|assistant|>") {
            self.is_olmoe_template = true;
        }
        self.chat_template_jinja = if tpl.trim().is_empty() { None } else { Some(tpl) };
    }

    /// Load a Mistral / Devstral `tekken.json` raw-byte BPE directory.
    pub fn from_tekken_dir(dir: &Path) -> Result<Self, FormatError> {
        let txt = fs::read_to_string(dir.join("tekken.json"))?;
        let mut tok = Self::from_tekken_str(&txt)?;
        tok.load_dir_chat_metadata(dir);
        Ok(tok)
    }

    /// Parse a Mistral / Devstral `tekken.json` raw-byte BPE tokenizer from JSON text.
    pub fn from_tekken_str(json_str: &str) -> Result<Self, FormatError> {
        let root = parse_json(json_str)?;
        let cfg = root.get("config");
        let default_vocab_size = cfg
            .and_then(|c| c.get("default_vocab_size"))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);
        let spec_arr = root.get("special_tokens").and_then(|v| v.as_arr());
        let num_special = cfg
            .and_then(|c| c.get("default_num_special_tokens"))
            .and_then(|v| v.as_u64())
            .map(|n| n as u32)
            .unwrap_or_else(|| {
                if let Some(arr) = spec_arr {
                    arr.iter()
                        .filter_map(|s| s.get("rank").and_then(|v| v.as_u64()))
                        .max()
                        .map(|m| (m + 1) as u32)
                        .unwrap_or(0)
                } else {
                    0
                }
            });

        let vocab_arr = root
            .get("vocab")
            .and_then(|v| v.as_arr())
            .ok_or(FormatError::InvalidHeader)?;
        let vocab_limit = default_vocab_size
            .and_then(|dv| dv.checked_sub(num_special as usize))
            .unwrap_or(usize::MAX);

        let mut tiktoken_ranks: HashMap<Vec<u8>, u32> =
            HashMap::with_capacity(vocab_arr.len().min(vocab_limit));
        let mut max_id = num_special.saturating_sub(1) as usize;
        for (idx, item) in vocab_arr.iter().enumerate() {
            let rank = item
                .get("rank")
                .and_then(|v| v.as_u64())
                .unwrap_or(idx as u64) as usize;
            if rank >= vocab_limit {
                continue;
            }
            let b64 = item
                .get("token_bytes")
                .and_then(|v| v.as_str())
                .ok_or(FormatError::InvalidHeader)?;
            let bytes = decode_base64(b64.as_bytes()).ok_or(FormatError::InvalidHeader)?;
            let id = num_special.saturating_add(rank as u32);
            max_id = max_id.max(id as usize);
            tiktoken_ranks.entry(bytes).or_insert(id);
        }

        let mut added_tokens: Vec<AddedTok> = Vec::new();
        let mut special_ids: HashSet<u32> = HashSet::new();
        let mut vocab: HashMap<String, u32> = HashMap::new();
        if let Some(arr) = spec_arr {
            for (idx, item) in arr.iter().enumerate() {
                let id = item
                    .get("rank")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(idx as u64) as u32;
                let Some(content) = item.get("token_str").and_then(|v| v.as_str()) else {
                    continue;
                };
                if content.is_empty() {
                    continue;
                }
                let is_ctrl = item
                    .get("is_control")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                max_id = max_id.max(id as usize);
                if is_ctrl {
                    special_ids.insert(id);
                }
                vocab.insert(content.to_string(), id);
                added_tokens.push(AddedTok {
                    content: content.to_string(),
                    id,
                });
            }
        }
        added_tokens.sort_by_key(|a| std::cmp::Reverse(a.content.len()));
        let mut added_first_byte = [false; 256];
        for at in &added_tokens {
            if let Some(&b0) = at.content.as_bytes().first() {
                added_first_byte[b0 as usize] = true;
            }
        }
        let mut added_id_set: HashSet<u32, FxBuildHasher> =
            HashSet::with_capacity_and_hasher(added_tokens.len(), FxBuildHasher);
        for at in &added_tokens {
            added_id_set.insert(at.id);
        }

        let n_vocab = (max_id + 1).max(default_vocab_size.unwrap_or(0));
        let mut tiktoken_raw: Vec<Vec<u8>> = vec![Vec::new(); n_vocab];
        let mut id_to_piece = vec![String::new(); n_vocab];
        for (bytes, &id) in &tiktoken_ranks {
            if (id as usize) < n_vocab {
                tiktoken_raw[id as usize] = bytes.clone();
                id_to_piece[id as usize] = String::from_utf8_lossy(bytes).into_owned();
            }
        }
        for at in &added_tokens {
            if (at.id as usize) < n_vocab {
                tiktoken_raw[at.id as usize] = at.content.as_bytes().to_vec();
                id_to_piece[at.id as usize] = at.content.clone();
            }
        }
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let bos_token = if vocab.contains_key("<s>") {
            "<s>".to_string()
        } else {
            String::new()
        };
        let bos_id = if bos_token.is_empty() {
            None
        } else {
            vocab.get(&bos_token).copied()
        };
        let eos_token = if vocab.contains_key("</s>") {
            "</s>".to_string()
        } else {
            String::new()
        };
        let eos_id = if eos_token.is_empty() {
            None
        } else {
            vocab.get(&eos_token).copied()
        };

        Ok(Self {
            vocab,
            id_to_piece,
            merges: HashMap::new(),
            merges_id: HashMap::with_hasher(FxBuildHasher),
            sym_to_vocab: Vec::new(),
            byte_to_sym: [u32::MAX; 256],
            char_to_sym: HashMap::with_hasher(FxBuildHasher),
            added_tokens,
            added_id_set,
            added_first_byte,
            special_ids,
            byte_to_char,
            char_to_byte,
            tiktoken_ranks,
            tiktoken_raw,
            is_tiktoken: true,
            is_tekken: true,
            is_qwen4_gguf: false,
            is_sp_bpe: false,
            is_unigram: false,
            unigram_add_prefix_space: false,
            unigram_pieces: HashMap::with_hasher(FxBuildHasher),
            unigram_max_piece_len: 0,
            unk_id: None,
            is_qwen38_template: false,
            is_olmoe_template: false,
            chat_template_jinja: None,
            bos_id,
            eos_id,
            bos_token,
            eos_token,
        })
    }

    /// Load a Qwen4 / tiktoken byte-BPE directory (`tiktoken.model` + optional `tokenizer_config.json`).
    pub fn from_tiktoken_dir(dir: &Path) -> Result<Self, FormatError> {
        let model_txt = fs::read_to_string(dir.join("tiktoken.model"))?;
        let mut tiktoken_ranks: HashMap<Vec<u8>, u32> = HashMap::with_capacity(260_000);
        let mut max_id = 0usize;
        for line in model_txt.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Some((b64, rank_s)) = line.split_once(' ') else {
                continue;
            };
            let Ok(rank) = rank_s.trim().parse::<u32>() else {
                continue;
            };
            let bytes = decode_base64(b64.as_bytes()).ok_or(FormatError::InvalidHeader)?;
            max_id = max_id.max(rank as usize);
            tiktoken_ranks.insert(bytes, rank);
        }

        let mut added_tokens: Vec<AddedTok> = Vec::new();
        let mut special_ids: HashSet<u32> = HashSet::new();
        let mut vocab: HashMap<String, u32> = HashMap::with_capacity(512);
        let mut eos_token = "<|im_end|>".to_string();
        let mut bos_token = String::new();

        let cfg_path = dir.join("tokenizer_config.json");
        if cfg_path.exists() {
            if let Ok(txt) = fs::read_to_string(&cfg_path) {
                if let Ok(j) = parse_json(&txt) {
                    if let Some(eos) = j.get("eos_token").and_then(|v| v.as_str()) {
                        eos_token = eos.to_string();
                    }
                    if let Some(bos) = j.get("bos_token").and_then(|v| v.as_str()) {
                        bos_token = bos.to_string();
                    }
                    if let Some(dec) = j.get("added_tokens_decoder").and_then(|v| v.as_obj()) {
                        for (id_str, obj) in dec {
                            let Ok(id) = id_str.parse::<u32>() else {
                                continue;
                            };
                            let Some(content) = obj.get("content").and_then(|v| v.as_str()) else {
                                continue;
                            };
                            let special = obj.get("special").and_then(|v| v.as_bool()).unwrap_or(true);
                            max_id = max_id.max(id as usize);
                            if special {
                                special_ids.insert(id);
                            }
                            vocab.insert(content.to_string(), id);
                            added_tokens.push(AddedTok {
                                content: content.to_string(),
                                id,
                            });
                        }
                    }
                }
            }
        }
        // Fallback default Qwen4 special tokens if tokenizer_config.json absent
        if added_tokens.is_empty() {
            for (id, s) in [
                (248044u32, "<|endoftext|>"),
                (248045, "<|im_start|>"),
                (248046, "<|im_end|>"),
                (248068, "<think>"),
                (248069, "</think>"),
            ] {
                max_id = max_id.max(id as usize);
                special_ids.insert(id);
                vocab.insert(s.to_string(), id);
                added_tokens.push(AddedTok {
                    content: s.to_string(),
                    id,
                });
            }
        }
        added_tokens.sort_by_key(|a| std::cmp::Reverse(a.content.len()));
        let mut added_first_byte = [false; 256];
        for at in &added_tokens {
            if let Some(&b0) = at.content.as_bytes().first() {
                added_first_byte[b0 as usize] = true;
            }
        }

        let n_vocab = (max_id + 1).max(248320);
        let mut tiktoken_raw: Vec<Vec<u8>> = vec![Vec::new(); n_vocab];
        for (bytes, &id) in &tiktoken_ranks {
            if (id as usize) < tiktoken_raw.len() {
                tiktoken_raw[id as usize] = bytes.clone();
            }
        }
        let mut id_to_piece = vec![String::new(); n_vocab];
        for at in &added_tokens {
            if (at.id as usize) < n_vocab {
                tiktoken_raw[at.id as usize] = at.content.as_bytes().to_vec();
                id_to_piece[at.id as usize] = at.content.clone();
            }
        }
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let eos_id = vocab.get(&eos_token).copied().or(Some(248046));
        let bos_id = if bos_token.is_empty() {
            None
        } else {
            vocab.get(&bos_token).copied()
        };

        let mut added_id_set: HashSet<u32, FxBuildHasher> =
            HashSet::with_capacity_and_hasher(added_tokens.len(), FxBuildHasher);
        for at in &added_tokens {
            added_id_set.insert(at.id);
        }

        let mut tok = Self {
            vocab,
            id_to_piece,
            merges: HashMap::new(),
            merges_id: HashMap::with_hasher(FxBuildHasher),
            sym_to_vocab: Vec::new(),
            byte_to_sym: [u32::MAX; 256],
            char_to_sym: HashMap::with_hasher(FxBuildHasher),
            added_tokens,
            added_id_set,
            added_first_byte,
            special_ids,
            byte_to_char,
            char_to_byte,
            tiktoken_ranks,
            tiktoken_raw,
            is_tiktoken: true,
            is_tekken: false,
            is_qwen4_gguf: false,
            is_sp_bpe: false,
            is_unigram: false,
            unigram_add_prefix_space: false,
            unigram_pieces: HashMap::with_hasher(FxBuildHasher),
            unigram_max_piece_len: 0,
            unk_id: None,
            is_qwen38_template: false,
            is_olmoe_template: false,
            chat_template_jinja: None,
            bos_id,
            eos_id,
            bos_token,
            eos_token,
        };
        tok.load_dir_chat_metadata(dir);
        Ok(tok)
    }

    pub fn from_file(path: &Path) -> Result<Self, FormatError> {
        let txt = fs::read_to_string(path)?;
        Self::from_json_str(&txt)
    }

    pub fn from_json_str(json_str: &str) -> Result<Self, FormatError> {
        let root = parse_json(json_str)?;
        let model = root.get("model").ok_or(FormatError::InvalidHeader)?;
        let model_type = model.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let is_unigram = model_type.eq_ignore_ascii_case("Unigram")
            || model.get("vocab").and_then(|v| v.as_arr()).is_some();

        let mut vocab: HashMap<String, u32>;
        let mut unigram_pieces: HashMap<String, (u32, f64), FxBuildHasher> =
            HashMap::with_hasher(FxBuildHasher);
        let mut unigram_max_piece_len = 0usize;
        let mut unk_id: Option<u32> = None;
        let mut max_id = 0usize;

        if is_unigram {
            let vocab_arr = model
                .get("vocab")
                .and_then(|v| v.as_arr())
                .ok_or(FormatError::InvalidHeader)?;
            vocab = HashMap::with_capacity(vocab_arr.len() + 64);
            unigram_pieces.reserve(vocab_arr.len());
            unk_id = model
                .get("unk_id")
                .and_then(|v| v.as_u64())
                .map(|u| u as u32);
            for (idx, entry) in vocab_arr.iter().enumerate() {
                let pair = entry.as_arr().ok_or(FormatError::InvalidHeader)?;
                if pair.len() < 2 {
                    return Err(FormatError::InvalidHeader);
                }
                let piece = pair[0].as_str().ok_or(FormatError::InvalidHeader)?;
                let score = pair[1].as_f64().ok_or(FormatError::InvalidHeader)?;
                let id = idx as u32;
                vocab.insert(piece.to_string(), id);
                if !piece.is_empty() && !(piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>')) {
                    unigram_max_piece_len = unigram_max_piece_len.max(piece.len());
                    unigram_pieces.insert(piece.to_string(), (id, score));
                }
                max_id = max_id.max(idx);
            }
        } else {
            let vocab_obj = model
                .get("vocab")
                .and_then(|v| v.as_obj())
                .ok_or(FormatError::InvalidHeader)?;
            vocab = HashMap::with_capacity(vocab_obj.len() + 64);
            for (piece, id_val) in vocab_obj {
                let id = id_val.as_u64().ok_or(FormatError::InvalidHeader)? as u32;
                vocab.insert(piece.clone(), id);
                max_id = max_id.max(id as usize);
            }
        }

        let mut added_tokens = Vec::new();
        let mut special_ids = HashSet::new();
        if let Some(arr) = root.get("added_tokens").and_then(|v| v.as_arr()) {
            for item in arr {
                let Some(id) = item.get("id").and_then(|v| v.as_u64()) else {
                    continue;
                };
                let Some(content) = item.get("content").and_then(|v| v.as_str()) else {
                    continue;
                };
                let special = item.get("special").and_then(|v| v.as_bool()).unwrap_or(false);
                let id = id as u32;
                max_id = max_id.max(id as usize);
                if special {
                    special_ids.insert(id);
                }
                added_tokens.push(AddedTok {
                    content: content.to_string(),
                    id,
                });
            }
        }
        // Sort longest-first so e.g. 24-space or full special tags match greedily!
        added_tokens.sort_by_key(|a| std::cmp::Reverse(a.content.len()));
        let mut added_first_byte = [false; 256];
        for at in &added_tokens {
            if let Some(&b0) = at.content.as_bytes().first() {
                added_first_byte[b0 as usize] = true;
            }
        }

        let mut id_to_piece = vec![String::new(); max_id + 1];
        for (piece, &id) in &vocab {
            id_to_piece[id as usize] = piece.clone();
        }
        for at in &added_tokens {
            id_to_piece[at.id as usize] = at.content.clone();
            vocab.entry(at.content.clone()).or_insert(at.id);
        }

        let mut added_id_set: HashSet<u32, FxBuildHasher> =
            HashSet::with_capacity_and_hasher(added_tokens.len(), FxBuildHasher);
        for at in &added_tokens {
            added_id_set.insert(at.id);
        }

        let mut merges = HashMap::new();
        let mut piece_to_sym: HashMap<String, u32, FxBuildHasher> =
            HashMap::with_capacity_and_hasher(if is_unigram { 0 } else { vocab.len() + 1024 }, FxBuildHasher);
        let mut sym_to_vocab: Vec<u32> = if is_unigram { Vec::new() } else { vec![u32::MAX; max_id + 1] };
        let mut merges_id: HashMap<(u32, u32), (u32, u32), FxBuildHasher> =
            HashMap::with_hasher(FxBuildHasher);

        if !is_unigram {
            let merges_arr = model
                .get("merges")
                .and_then(|v| v.as_arr())
                .ok_or(FormatError::InvalidHeader)?;
            merges.reserve(merges_arr.len());
            merges_id.reserve(merges_arr.len());
            // Build integer-ID BPE tables guaranteeing 100% bit-exact parity with string `bpe()`.
            for (piece, &id) in &vocab {
                piece_to_sym.insert(piece.clone(), id);
                sym_to_vocab[id as usize] = id;
            }
            let intern_sym = |s: &str, p2s: &mut HashMap<String, u32, FxBuildHasher>, s2v: &mut Vec<u32>| -> u32 {
                if let Some(&id) = p2s.get(s) {
                    id
                } else {
                    let id = s2v.len() as u32;
                    s2v.push(u32::MAX);
                    p2s.insert(s.to_string(), id);
                    id
                }
            };
            let mut merged_buf = String::with_capacity(64);
            for (rank, m) in merges_arr.iter().enumerate() {
                let pair_strs: Option<(&str, &str)> = if let Some(pair) = m.as_arr() {
                    if pair.len() == 2 {
                        match (pair[0].as_str(), pair[1].as_str()) {
                            (Some(a), Some(b)) => Some((a, b)),
                            _ => None,
                        }
                    } else {
                        None
                    }
                } else if let Some(s) = m.as_str() {
                    s.split_once(' ')
                } else {
                    None
                };
                if let Some((a, b)) = pair_strs {
                    merges.insert((a.to_string(), b.to_string()), rank);
                    let id_a = intern_sym(a, &mut piece_to_sym, &mut sym_to_vocab);
                    let id_b = intern_sym(b, &mut piece_to_sym, &mut sym_to_vocab);
                    merged_buf.clear();
                    merged_buf.push_str(a);
                    merged_buf.push_str(b);
                    let id_ab = intern_sym(&merged_buf, &mut piece_to_sym, &mut sym_to_vocab);
                    merges_id.insert((id_a, id_b), (rank as u32, id_ab));
                }
            }
        }

        let unigram_add_prefix_space = if is_unigram {
            let pt = root.get("pre_tokenizer");
            let explicit_false = pt
                .and_then(|p| p.get("add_prefix_space"))
                .and_then(|v| v.as_bool())
                == Some(false)
                || pt
                    .and_then(|p| p.get("prepend_scheme"))
                    .and_then(|v| v.as_str())
                    == Some("never");
            !explicit_false
        } else {
            false
        };

        let is_sp_bpe = !is_unigram
            && (model
                .get("byte_fallback")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
                || root
                    .get("normalizer")
                    .and_then(|n| n.get("content"))
                    .and_then(|c| c.as_str())
                    == Some("\u{2581}"));

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let mut byte_to_sym = [u32::MAX; 256];
        let mut ch_buf = [0u8; 4];
        for b in 0usize..256 {
            let s = byte_to_char[b].encode_utf8(&mut ch_buf);
            if let Some(&id) = piece_to_sym.get(s) {
                byte_to_sym[b] = id;
            }
        }
        let mut char_to_sym: HashMap<char, u32, FxBuildHasher> =
            HashMap::with_capacity_and_hasher(if is_sp_bpe { 4096 } else { 0 }, FxBuildHasher);
        if is_sp_bpe {
            for (piece, &sym) in &piece_to_sym {
                let mut it = piece.chars();
                if let (Some(ch), None) = (it.next(), it.next()) {
                    char_to_sym.insert(ch, sym);
                }
            }
        }
        let (bos_token, bos_id, eos_token, eos_id) =
            if let Some(&ds_bos) = vocab.get("<｜begin▁of▁sentence｜>") {
                let ds_eos = vocab.get("<｜end▁of▁sentence｜>").copied();
                (
                    "<｜begin▁of▁sentence｜>".to_string(),
                    Some(ds_bos),
                    "<｜end▁of▁sentence｜>".to_string(),
                    ds_eos,
                )
            } else if vocab.contains_key("<|turn>") && vocab.contains_key("<turn|>") {
                let g_bos = vocab.get("<bos>").copied();
                let g_eos = vocab.get("<turn|>").copied().or_else(|| vocab.get("<eos>").copied());
                (
                    "<bos>".to_string(),
                    g_bos,
                    "<turn|>".to_string(),
                    g_eos,
                )
            } else if vocab.contains_key("<|message_user|>")
                && vocab.contains_key("<|content_model_end_sampling|>")
            {
                let i_eos = vocab.get("<|content_model_end_sampling|>").copied();
                (
                    String::new(),
                    None,
                    "<|content_model_end_sampling|>".to_string(),
                    i_eos,
                )
            } else {
                let e = vocab.get("<|endoftext|>").copied();
                (
                    "<|endoftext|>".to_string(),
                    e,
                    "<|endoftext|>".to_string(),
                    e,
                )
            };
        Ok(Self {
            vocab,
            id_to_piece,
            merges,
            merges_id,
            sym_to_vocab,
            byte_to_sym,
            char_to_sym,
            added_tokens,
            added_id_set,
            added_first_byte,
            special_ids,
            byte_to_char,
            char_to_byte,
            tiktoken_ranks: HashMap::new(),
            tiktoken_raw: Vec::new(),
            is_tiktoken: false,
            is_tekken: false,
            is_qwen4_gguf: false,
            is_sp_bpe,
            is_unigram,
            unigram_add_prefix_space,
            unigram_pieces,
            unigram_max_piece_len,
            unk_id,
            is_qwen38_template: false,
            is_olmoe_template: false,
            chat_template_jinja: None,
            bos_id,
            eos_id,
            bos_token,
            eos_token,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_piece.len()
    }

    pub fn id_to_piece(&self, id: u32) -> Option<&str> {
        self.id_to_piece.get(id as usize).map(|s| s.as_str())
    }

    pub fn token_to_id(&self, tok: &str) -> Option<u32> {
        self.vocab.get(tok).copied()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_ids.contains(&id)
    }

    pub fn is_deepseek_v41(&self) -> bool {
        self.vocab.contains_key("<｜User｜>") && self.vocab.contains_key("<｜Assistant｜>")
    }

    pub fn is_qwen4(&self) -> bool {
        (self.is_tiktoken || self.is_qwen4_gguf)
            && self.vocab.contains_key("<|im_start|>")
            && self.vocab.contains_key("<think>")
    }

    pub fn is_qwen38_chatml(&self) -> bool {
        self.is_qwen38_template && self.is_qwen35_chatml()
    }

    pub fn is_qwen35_chatml(&self) -> bool {
        !self.is_tiktoken
            && !self.is_qwen4_gguf
            && self.vocab.contains_key("<|im_start|>")
            && self.vocab.contains_key("<|im_end|>")
    }

    pub fn is_gemma4(&self) -> bool {
        self.vocab.contains_key("<|turn>") && self.vocab.contains_key("<turn|>")
    }

    pub fn is_muse_glimmer(&self) -> bool {
        self.vocab.contains_key("<|begin_of_text|>")
            && self.vocab.contains_key("<|start|>")
            && self.vocab.contains_key("<|message|>")
            && self.vocab.contains_key("<|eom|>")
            && self.vocab.contains_key("<|eot|>")
    }

    pub fn is_inkling2(&self) -> bool {
        self.vocab.contains_key("<|message_user|>")
            && self.vocab.contains_key("<|content_model_end_sampling|>")
    }

    pub fn is_kimi(&self) -> bool {
        self.vocab.contains_key("<|im_system|>")
            && self.vocab.contains_key("<|im_user|>")
            && self.vocab.contains_key("<|im_assistant|>")
            && self.vocab.contains_key("<|im_middle|>")
            && self.vocab.contains_key("<|im_end|>")
    }

    /// True iff this tokenizer explicitly identifies as OLMoE / Tulu (`|||IP_ADDRESS|||` or
    /// `<|user|>` + `<|assistant|>` tokens/template). Never used as a silent fallback.
    pub fn is_olmoe(&self) -> bool {
        self.is_olmoe_template
            || self.vocab.contains_key("|||IP_ADDRESS|||")
            || (self.vocab.contains_key("<|user|>") && self.vocab.contains_key("<|assistant|>"))
    }

    /// Return the recognized chat-template family name, or `None` if unrecognized (fail-closed).
    pub fn detected_chat_template(&self) -> Option<&'static str> {
        if self.is_qwen4() {
            Some("qwen4")
        } else if self.is_gemma4() {
            Some("gemma4")
        } else if self.is_muse_glimmer() {
            Some("muse_glimmer")
        } else if self.is_inkling2() {
            Some("inkling2")
        } else if self.is_qwen38_chatml() {
            Some("qwen38_chatml")
        } else if self.is_qwen35_chatml() {
            Some("qwen35_chatml")
        } else if self.is_deepseek_v41() {
            Some("deepseek_v41")
        } else if self.is_kimi() {
            Some("kimi")
        } else if self.is_olmoe() {
            Some("olmoe")
        } else if self.chat_template_jinja.is_some() {
            Some("jinja")
        } else {
            None
        }
    }

    /// Build a compressed Engram token-equivalence map (`id -> normalized_id`) in pure Rust.
    /// If a precomputed `dsv41_token_map.json` exists alongside the model, load that exact map instead.
    pub fn build_engram_token_map(&self, optional_json: Option<&Path>) -> Vec<i32> {
        if let Some(p) = optional_json {
            if let Ok(txt) = fs::read_to_string(p) {
                if let Ok(j) = parse_json(&txt) {
                    if let Some(arr) = j.as_arr() {
                        let map: Vec<i32> = arr
                            .iter()
                            .filter_map(|v| v.as_u64().map(|n| n as i32))
                            .collect();
                        if map.len() >= self.id_to_piece.len().min(1000) {
                            return map;
                        }
                    }
                }
            }
        }
        let n = self.id_to_piece.len();
        let mut key_to_new: HashMap<String, i32> = HashMap::with_capacity(n);
        let mut lookup = vec![0i32; n];
        for (tid, slot) in lookup.iter_mut().enumerate() {
            let text = self.decode(&[tid as u32], false);
            let key = if text.contains('\u{FFFD}') {
                self.id_to_piece[tid].clone()
            } else {
                cocoon_format::exl3::engram_normalize_token(&text)
            };
            let next_id = key_to_new.len() as i32;
            let cid = *key_to_new.entry(key).or_insert(next_id);
            *slot = cid;
        }
        lookup
    }

    /// Format OpenAI-style chat messages using a recognized model chat template
    /// (Qwen4, Gemma-4, Inkling-2, Qwen3.8/3.5 ChatML, DeepSeek-V4.1, or explicitly detected OLMoE).
    ///
    /// **Fail-closed:** returns `Err(...)` for any unrecognized tokenizer/chat template rather
    /// than silently formatting prompts with an unrelated OLMoE `<|user|>` fallback.
    pub fn format_chat_prompt(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> Result<String, String> {
        if self.is_qwen4() {
            return Ok(self.format_qwen4_prompt(messages, add_generation_prompt, "high"));
        }
        if self.is_gemma4() {
            return Ok(self.format_gemma4_prompt(messages, add_generation_prompt, false));
        }
        if self.is_muse_glimmer() {
            return Ok(muse::format_muse_glimmer_prompt(messages, add_generation_prompt, None));
        }
        if self.is_inkling2() {
            return Ok(self.format_inkling2_prompt(messages, add_generation_prompt, None));
        }
        if self.is_qwen38_chatml() {
            return Ok(self.format_qwen38_prompt(messages, add_generation_prompt, None));
        }
        if self.is_qwen35_chatml() {
            return Ok(self.format_qwen35_prompt(messages, add_generation_prompt));
        }
        if self.is_deepseek_v41() {
            return Ok(self.format_dsv41_prompt(messages, add_generation_prompt, true, 75));
        }
        if self.is_kimi() {
            return Ok(self.format_kimi_prompt(messages, add_generation_prompt));
        }
        if !self.is_olmoe() {
            if let Some(ref tpl) = self.chat_template_jinja {
                let rich: Vec<RichChatMessage> =
                    messages.iter().cloned().map(RichChatMessage::from).collect();
                return jinja::render_chat_template(
                    tpl,
                    &rich,
                    &[],
                    &self.bos_token,
                    &self.eos_token,
                    add_generation_prompt,
                );
            }
            return Err(
                "unsupported or unrecognized chat template for loaded tokenizer \
                 (supported: qwen4, gemma4, inkling2, qwen38_chatml, qwen35_chatml, deepseek_v41, olmoe, or explicit chat_template.jinja); \
                 refusing silent fallback to OLMoE <|user|> format"
                    .to_string(),
            );
        }
        let mut out = String::new();
        if !self.bos_token.is_empty() {
            out.push_str(&self.bos_token);
        }
        for (idx, m) in messages.iter().enumerate() {
            let is_last = idx + 1 == messages.len();
            match m.role.as_str() {
                "system" => {
                    out.push_str("<|system|>\n");
                    out.push_str(&m.content);
                    out.push('\n');
                }
                "user" => {
                    out.push_str("<|user|>\n");
                    out.push_str(&m.content);
                    out.push('\n');
                }
                "assistant" => {
                    out.push_str("<|assistant|>\n");
                    out.push_str(&m.content);
                    out.push_str(&self.eos_token);
                    if !is_last {
                        out.push('\n');
                    }
                }
                _ => {
                    out.push_str("<|user|>\n");
                    out.push_str(&m.content);
                    out.push('\n');
                }
            }
        }
        if add_generation_prompt {
            out.push_str("<|assistant|>\n");
        }
        Ok(out)
    }

    /// Format rich OpenAI chat messages with optional `tools`, `tool_choice`, multi-turn
    /// `tool_calls` / `role: "tool"` messages, and optional `reasoning_effort` (`"xhigh"|"high"|"low"|"off"`).
    /// Matches `encoding_qwen4.py` byte-for-byte on Qwen4/Sparkle-2.0 and Qwen3/Hermes ChatML on Sparkle-1.x.
    ///
    /// **Fail-closed:** returns `Err(...)` for any unrecognized tokenizer/chat template.
    pub fn format_chat_prompt_with_tools(
        &self,
        messages: &[RichChatMessage],
        tools: &[ToolDef],
        tool_choice: &ToolChoice,
        reasoning_effort: Option<&str>,
        add_generation_prompt: bool,
    ) -> Result<String, String> {
        let include_tools = !tools.is_empty() && *tool_choice != ToolChoice::None;
        let qwen4_tools_block = || -> String {
            let mut tb = String::from(
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
                 You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            );
            for t in tools {
                tb.push_str(&t.raw_json);
                tb.push('\n');
            }
            tb.push_str(
                "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
                 <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n\
                 {parameter-value}\n</parameter>\n</function>\n</tool_call>",
            );
            match tool_choice {
                ToolChoice::Required => {
                    tb.push_str("\n\nYou MUST call at least one function from <tools> to respond.");
                }
                ToolChoice::Named(fname) => {
                    tb.push_str(&format!("\n\nYou MUST call the function `{fname}` from <tools> to respond."));
                }
                _ => {}
            }
            tb
        };
        let hermes_tools_block = || -> String {
            let mut tb = String::from(
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
                 You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            );
            for t in tools {
                tb.push_str(&t.raw_json);
                tb.push('\n');
            }
            tb.push_str(
                "</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
                 <tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
            );
            match tool_choice {
                ToolChoice::Required => {
                    tb.push_str("\n\nYou MUST call at least one function from <tools> to respond.");
                }
                ToolChoice::Named(fname) => {
                    tb.push_str(&format!("\n\nYou MUST call the function `{fname}` from <tools> to respond."));
                }
                _ => {}
            }
            tb
        };

        if self.is_qwen4() {
            let mut out = String::new();
            let effort = match reasoning_effort.unwrap_or("high") {
                "xhigh" | "high" | "low" | "off" => reasoning_effort.unwrap_or("high"),
                "none" => "off",
                _ => "high",
            };
            // Merge any leading system/developer messages into the single initial system turn
            // alongside reasoning effort and tool declarations (matches Qwen4 / vLLM chat_template).
            let mut msg_start = 0usize;
            let mut leading_sys = String::new();
            while msg_start < messages.len()
                && matches!(messages[msg_start].role.as_str(), "system" | "developer")
            {
                let c = messages[msg_start].content.trim();
                if !c.is_empty() {
                    if !leading_sys.is_empty() {
                        leading_sys.push_str("\n\n");
                    }
                    leading_sys.push_str(c);
                }
                msg_start += 1;
            }
            out.push_str("<|im_start|>system\nReasoning effort is set to ");
            out.push_str(effort);
            out.push('.');
            if !leading_sys.is_empty() {
                out.push_str("\n\n");
                out.push_str(&leading_sys);
            }
            if include_tools {
                out.push_str("\n\n");
                out.push_str(&qwen4_tools_block());
            }
            out.push_str("<|im_end|>\n");

            // Preserve interleaved reasoning_content on assistant turns occurring AFTER the last
            // user message (multi-turn tool-call loops), while keeping older historical turns compact.
            let last_user_idx = messages.iter().rposition(|m| m.role == "user");

            for (idx, m) in messages.iter().enumerate().skip(msg_start) {
                match m.role.as_str() {
                    "system" | "developer" => {
                        out.push_str("<|im_start|>system\n");
                        out.push_str(&m.content);
                        out.push_str("<|im_end|>\n");
                    }
                    "assistant" => {
                        let preserve_thinking = last_user_idx.map(|u| idx > u).unwrap_or(false);
                        let trimmed = m.content.trim();
                        let explicit_rc = m
                            .reasoning_content
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty());
                        if preserve_thinking {
                            if let Some(rc) = explicit_rc {
                                out.push_str("<|im_start|>assistant\n<think>\n");
                                out.push_str(rc);
                                out.push_str("\n</think>");
                                if !trimmed.is_empty() {
                                    out.push('\n');
                                    out.push_str(trimmed);
                                }
                            } else if trimmed.starts_with("<think>") && trimmed.contains("</think>") {
                                out.push_str("<|im_start|>assistant\n");
                                out.push_str(trimmed);
                            } else {
                                out.push_str("<|im_start|>assistant\n<think></think>");
                                if !trimmed.is_empty() {
                                    out.push_str(trimmed);
                                }
                            }
                        } else {
                            out.push_str("<|im_start|>assistant\n<think></think>");
                            if !trimmed.is_empty() {
                                out.push_str(trimmed);
                            }
                        }
                        for (ti, tc) in m.tool_calls.iter().enumerate() {
                            if !trimmed.is_empty() || ti > 0 {
                                out.push('\n');
                            }
                            out.push_str(&format_qwen4_tool_call(tc));
                        }
                        out.push_str("<|im_end|>\n");
                    }
                    "tool" => {
                        out.push_str("<|im_start|>tool\n");
                        out.push_str(&m.content);
                        out.push_str("\n<|im_end|>\n");
                    }
                    _ => {
                        out.push_str("<|im_start|>user\n");
                        out.push_str(&m.content);
                        out.push_str("<|im_end|>\n");
                    }
                }
            }
            if add_generation_prompt {
                out.push_str("<|im_start|>assistant\n<think>");
                if effort == "off" {
                    out.push_str("</think>");
                }
            }
            return Ok(out);
        }

        if self.is_muse_glimmer() {
            return Ok(muse::format_muse_glimmer_prompt_with_tools(
                messages,
                tools,
                tool_choice,
                reasoning_effort,
                add_generation_prompt,
            ));
        }
        if self.is_inkling2() {
            let mut out = String::new();
            let effort_val = inkling2_effort_str(reasoning_effort);
            if include_tools {
                out.push_str("<|message_system|>tool_declare<|content_xml|>[");
                for (ti, t) in tools.iter().enumerate() {
                    if ti > 0 {
                        out.push(',');
                    }
                    if let Ok(j) = parse_json(&t.raw_json) {
                        let fn_obj = j.get("function").unwrap_or(&j);
                        let desc = fn_obj.get("description").and_then(|v| v.as_str()).unwrap_or("");
                        let name = fn_obj
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or(&t.name);
                        let params = fn_obj
                            .get("parameters")
                            .map(|v| v.to_json_string())
                            .unwrap_or_else(|| "{}".to_string());
                        let ty = j.get("type").and_then(|v| v.as_str()).unwrap_or("function");
                        out.push_str(&format!(
                            "{{\"description\":{},\"name\":{},\"parameters\":{},\"type\":{}}}",
                            escape_json_str(desc),
                            escape_json_str(name),
                            params,
                            escape_json_str(ty)
                        ));
                    } else {
                        out.push_str(&t.raw_json);
                    }
                }
                out.push_str("]<|end_message|>");
            }
            let mut effort_emitted = false;
            for m in messages {
                let role = match m.role.as_str() {
                    "system" | "developer" => "system",
                    "assistant" | "model" => "assistant",
                    "tool" => "tool",
                    _ => "user",
                };
                if !effort_emitted && role != "system" {
                    out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
                    out.push_str(&effort_val);
                    out.push_str("<|end_message|>");
                    effort_emitted = true;
                }
                let mut rtok = match role {
                    "system" => "<|message_system|>".to_string(),
                    "assistant" => "<|message_model|>".to_string(),
                    "tool" => "<|message_tool|>".to_string(),
                    _ => "<|message_user|>".to_string(),
                };
                if role == "tool" {
                    if let Some(n) = &m.name {
                        rtok.push_str(n);
                    } else if let Some(tid) = &m.tool_call_id {
                        'find_tc: for prev in messages {
                            if prev.role == "assistant" {
                                for tc in &prev.tool_calls {
                                    if &tc.id == tid {
                                        rtok.push_str(&tc.name);
                                        break 'find_tc;
                                    }
                                }
                            }
                        }
                    }
                } else if role == "assistant" {
                    if let Some(n) = &m.name {
                        rtok.push_str(n);
                    }
                }
                if !m.content.is_empty() || (role != "assistant" || m.tool_calls.is_empty()) {
                    out.push_str(&rtok);
                    out.push_str("<|content_text|>");
                    out.push_str(&m.content);
                    out.push_str("<|end_message|>");
                }
                if role == "assistant" {
                    for tc in &m.tool_calls {
                        let args_json = if parse_json(&tc.arguments).is_ok() {
                            tc.arguments.trim().to_string()
                        } else {
                            "{}".to_string()
                        };
                        out.push_str("<|message_model|>");
                        out.push_str(&tc.name);
                        out.push_str("<|content_invoke_tool_json|>{\"name\":");
                        out.push_str(&escape_json_str(&tc.name));
                        out.push_str(",\"args\":");
                        out.push_str(&args_json);
                        out.push_str("}<|end_message|>");
                    }
                    out.push_str("<|content_model_end_sampling|>");
                }
            }
            if !effort_emitted {
                out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
                out.push_str(&effort_val);
                out.push_str("<|end_message|>");
            }
            let _ = add_generation_prompt;
            return Ok(out);
        }

        if self.is_qwen38_chatml() {
            let mut out = String::new();
            let enable_thinking = !matches!(reasoning_effort, Some("off") | Some("none"));
            let resolved_effort = match reasoning_effort {
                Some("low") => "low",
                Some("medium") => "medium",
                _ => "xhigh",
            };
            let reasoning_instructions = if enable_thinking {
                match resolved_effort {
                    "xhigh" => "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
                    "low" => "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
                    _ => "",
                }
            } else {
                ""
            };
            let first_sys = messages
                .first()
                .filter(|m| matches!(m.role.as_str(), "system" | "developer"))
                .map(|m| m.content.trim());
            if include_tools {
                out.push_str("<|im_start|>system\n");
                if !reasoning_instructions.is_empty() {
                    out.push_str(reasoning_instructions);
                    out.push_str("\n\n");
                }
                out.push_str(&qwen4_tools_block());
                if let Some(sc) = first_sys {
                    if !sc.is_empty() {
                        out.push_str("\n\n");
                        out.push_str(sc);
                    }
                }
                out.push_str("<|im_end|>\n");
            } else if let Some(sc) = first_sys {
                if !sc.is_empty() {
                    out.push_str("<|im_start|>system\n");
                    if !reasoning_instructions.is_empty() {
                        out.push_str(reasoning_instructions);
                        out.push_str("\n\n");
                    }
                    out.push_str(sc);
                    out.push_str("<|im_end|>\n");
                } else if !reasoning_instructions.is_empty() {
                    out.push_str("<|im_start|>system\n");
                    out.push_str(reasoning_instructions);
                    out.push_str("<|im_end|>\n");
                }
            } else if !reasoning_instructions.is_empty() {
                out.push_str("<|im_start|>system\n");
                out.push_str(reasoning_instructions);
                out.push_str("<|im_end|>\n");
            }
            for (idx, m) in messages.iter().enumerate() {
                let content = m.content.trim();
                match m.role.as_str() {
                    "system" | "developer" => {
                        if idx == 0 {
                            continue;
                        }
                    }
                    "assistant" => {
                        out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
                        out.push_str(content);
                        for (ti, tc) in m.tool_calls.iter().enumerate() {
                            if !content.is_empty() || ti > 0 {
                                out.push('\n');
                            }
                            out.push_str(&format_hermes_tool_call(tc));
                        }
                        out.push_str("<|im_end|>\n");
                    }
                    "tool" => {
                        out.push_str("<|im_start|>user\n<tool_response>\n");
                        out.push_str(content);
                        out.push_str("\n</tool_response><|im_end|>\n");
                    }
                    _ => {
                        out.push_str("<|im_start|>user\n");
                        out.push_str(content);
                        out.push_str("<|im_end|>\n");
                    }
                }
            }
            if add_generation_prompt {
                out.push_str("<|im_start|>assistant\n");
                if enable_thinking {
                    out.push_str("<think>\n");
                } else {
                    out.push_str("<think>\n\n</think>\n\n");
                }
            }
            return Ok(out);
        }

        if self.is_qwen35_chatml() {
            let mut out = String::new();
            let has_sys = messages
                .first()
                .map(|m| matches!(m.role.as_str(), "system" | "developer"))
                .unwrap_or(false);
            let mut tools_injected = false;
            if include_tools && !has_sys {
                out.push_str("<|im_start|>system\n");
                out.push_str(&hermes_tools_block());
                out.push_str("<|im_end|>\n");
                tools_injected = true;
            }
            for m in messages {
                match m.role.as_str() {
                    "system" | "developer" => {
                        out.push_str("<|im_start|>system\n");
                        out.push_str(&m.content);
                        if include_tools && !tools_injected {
                            if !m.content.is_empty() {
                                out.push_str("\n\n");
                            }
                            out.push_str(&hermes_tools_block());
                            tools_injected = true;
                        }
                        out.push_str("<|im_end|>\n");
                    }
                    "assistant" => {
                        out.push_str("<|im_start|>assistant\n");
                        if !m.content.is_empty() {
                            out.push_str(&m.content);
                        }
                        for (ti, tc) in m.tool_calls.iter().enumerate() {
                            if !m.content.is_empty() || ti > 0 {
                                out.push('\n');
                            }
                            out.push_str(&format_hermes_tool_call(tc));
                        }
                        out.push_str("<|im_end|>\n");
                    }
                    "tool" => {
                        out.push_str("<|im_start|>user\n<tool_response>\n");
                        out.push_str(&m.content);
                        out.push_str("\n</tool_response><|im_end|>\n");
                    }
                    _ => {
                        out.push_str("<|im_start|>user\n");
                        out.push_str(&m.content);
                        out.push_str("<|im_end|>\n");
                    }
                }
            }
            if add_generation_prompt {
                let effort_off = reasoning_effort == Some("off");
                if self.vocab.contains_key("<think>") && !effort_off {
                    out.push_str("<|im_start|>assistant\n<think>\n");
                } else {
                    out.push_str("<|im_start|>assistant\n");
                }
            }
            return Ok(out);
        }

        if self.is_deepseek_v41() {
            let thinking = !matches!(reasoning_effort, Some("off") | Some("none"));
            let effort_val: u32 = match reasoning_effort {
                Some("low") | Some("minimal") => 50,
                Some("medium") => 75,
                Some("high") | Some("xhigh") => 75,
                Some("max") => 100,
                _ => 75,
            };
            let dsv41_tools_block = || -> String {
                let mut s = String::from(
                    "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n",
                );
                for (ti, td) in tools.iter().enumerate() {
                    if ti > 0 {
                        s.push('\n');
                    }
                    if let Ok(jv) = parse_json(&td.raw_json) {
                        if let Some(func) = jv.get("function") {
                            s.push_str(&func.to_json_string());
                        } else {
                            s.push_str(&jv.to_json_string());
                        }
                    } else {
                        s.push_str(&td.raw_json);
                    }
                }
                s.push_str("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
                match tool_choice {
                    ToolChoice::Required => {
                        s.push_str("\nYou MUST invoke at least one tool in your next response.");
                    }
                    ToolChoice::Named(name) => {
                        s.push_str(&format!("\nYou MUST call the `{name}` tool in your next response."));
                    }
                    _ => {}
                }
                s
            };
            let mut flat: Vec<ChatMessage> = Vec::with_capacity(messages.len() + 1);
            let has_sys = messages
                .first()
                .map(|m| matches!(m.role.as_str(), "system" | "developer"))
                .unwrap_or(false);
            let mut tools_injected = false;
            if include_tools && !has_sys {
                flat.push(ChatMessage {
                    role: "system".into(),
                    content: dsv41_tools_block(),
                });
                tools_injected = true;
            }
            for m in messages {
                let mut content = m.content.clone();
                if matches!(m.role.as_str(), "system" | "developer") && include_tools && !tools_injected {
                    if !content.is_empty() {
                        content.push_str("\n\n");
                    }
                    content.push_str(&dsv41_tools_block());
                    tools_injected = true;
                } else if m.role == "assistant" && !m.tool_calls.is_empty() {
                    let mut dsml = String::from("\n\n<｜DSML｜ calls>\n");
                    for tc in &m.tool_calls {
                        dsml.push_str(&format!("<｜DSML｜ invoke name=\"{}\">\n", tc.name));
                        if let Ok(JsonValue::Object(map)) = parse_json(&tc.arguments) {
                            for (k, v) in map {
                                let (is_str, rendered) = match v {
                                    JsonValue::String(sv) => ("true", sv),
                                    other => ("false", other.to_json_string()),
                                };
                                dsml.push_str(&format!(
                                    "<｜DSML｜ parameter name=\"{k}\" string=\"{is_str}\">{rendered}</｜DSML｜ parameter>\n"
                                ));
                            }
                        }
                        dsml.push_str("</｜DSML｜ invoke>\n");
                    }
                    dsml.push_str("</｜DSML｜ calls>");
                    content.push_str(&dsml);
                } else if m.role == "tool" {
                    content = format!("<tool_result>{content}</tool_result>");
                    if let Some(prev) = flat.last_mut() {
                        if prev.role == "user" {
                            if !prev.content.is_empty() {
                                prev.content.push_str("\n\n");
                            }
                            prev.content.push_str(&content);
                            continue;
                        }
                    }
                }
                flat.push(ChatMessage {
                    role: if m.role == "tool" { "user".into() } else { m.role.clone() },
                    content,
                });
            }
            return Ok(self.format_dsv41_prompt(&flat, add_generation_prompt, thinking, effort_val));
        }

        // Only explicitly recognized remaining templates (Gemma-4, Kimi, OLMoE, or explicit Jinja2 chat_template)
        // are allowed; unrecognized tokenizers fail closed.
        if self.is_kimi() {
            let mut flat: Vec<ChatMessage> = Vec::with_capacity(messages.len());
            for m in messages {
                flat.push(ChatMessage {
                    role: m.role.clone(),
                    content: m.content.clone(),
                });
            }
            return Ok(self.format_kimi_prompt(&flat, add_generation_prompt));
        }
        if !self.is_gemma4() && !self.is_olmoe() {
            if let Some(ref tpl) = self.chat_template_jinja {
                let pass_tools = if include_tools { tools } else { &[] };
                return jinja::render_chat_template(
                    tpl,
                    messages,
                    pass_tools,
                    &self.bos_token,
                    &self.eos_token,
                    add_generation_prompt,
                );
            }
            return Err(
                "unsupported or unrecognized chat template for loaded tokenizer \
                 (supported: qwen4, gemma4, inkling2, qwen38_chatml, qwen35_chatml, deepseek_v41, olmoe, or explicit chat_template.jinja); \
                 refusing silent fallback to OLMoE <|user|> format"
                    .to_string(),
            );
        }
        let mut flat: Vec<ChatMessage> = Vec::with_capacity(messages.len() + 1);
        let has_sys = messages
            .first()
            .map(|m| matches!(m.role.as_str(), "system" | "developer"))
            .unwrap_or(false);
        let mut tools_injected = false;
        if include_tools && !has_sys {
            flat.push(ChatMessage {
                role: "system".into(),
                content: hermes_tools_block(),
            });
            tools_injected = true;
        }
        for m in messages {
            let mut content = m.content.clone();
            if matches!(m.role.as_str(), "system" | "developer") && include_tools && !tools_injected {
                if !content.is_empty() {
                    content.push_str("\n\n");
                }
                content.push_str(&hermes_tools_block());
                tools_injected = true;
            } else if m.role == "assistant" && !m.tool_calls.is_empty() {
                for tc in &m.tool_calls {
                    if !content.is_empty() {
                        content.push('\n');
                    }
                    content.push_str(&format_hermes_tool_call(tc));
                }
            } else if m.role == "tool" {
                content = format!("<tool_response>\n{content}\n</tool_response>");
            }
            flat.push(ChatMessage {
                role: if m.role == "tool" { "user".into() } else { m.role.clone() },
                content,
            });
        }
        if self.is_deepseek_v41() {
            let thinking = !matches!(reasoning_effort, Some("off") | Some("none"));
            let effort_val: u32 = match reasoning_effort {
                Some("low") => 50,
                Some("medium") => 62,
                Some("high") | Some("xhigh") => 75,
                Some("max") => 100,
                _ => 75,
            };
            return Ok(self.format_dsv41_prompt(&flat, add_generation_prompt, thinking, effort_val));
        }
        self.format_chat_prompt(&flat, add_generation_prompt)
    }

    /// Exact Qwen4 / Kvark-Sparkle-2.0 chat protocol formatter (matches `encoding_qwen4.py`).
    /// `reasoning_effort`: `"xhigh" | "high" | "low" | "off"`.
    pub fn format_qwen4_prompt(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        reasoning_effort: &str,
    ) -> String {
        let mut out = String::new();
        let effort = match reasoning_effort {
            "xhigh" | "high" | "low" | "off" => reasoning_effort,
            _ => "high",
        };
        out.push_str("<|im_start|>system\nReasoning effort is set to ");
        out.push_str(effort);
        out.push_str(".<|im_end|>\n");
        for m in messages {
            match m.role.as_str() {
                "system" | "developer" => {
                    out.push_str("<|im_start|>system\n");
                    out.push_str(&m.content);
                    out.push_str("<|im_end|>\n");
                }
                "assistant" => {
                    out.push_str("<|im_start|>assistant\n<think></think>");
                    out.push_str(m.content.trim());
                    out.push_str("<|im_end|>\n");
                }
                "tool" => {
                    out.push_str("<|im_start|>tool\n");
                    out.push_str(&m.content);
                    out.push_str("\n<|im_end|>\n");
                }
                _ => {
                    out.push_str("<|im_start|>user\n");
                    out.push_str(&m.content);
                    out.push_str("<|im_end|>\n");
                }
            }
        }
        if add_generation_prompt {
            out.push_str("<|im_start|>assistant\n<think>");
            if effort == "off" {
                out.push_str("</think>");
            }
        }
        out
    }

    /// Exact Google Gemma 4 Canonical Chat Template (`<bos><|turn>user\n...<turn|>\n<|turn>model\n`).
    pub fn format_gemma4_prompt(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> String {
        let mut out = String::new();
        out.push_str("<bos>");
        let has_sys = messages
            .first()
            .map(|m| matches!(m.role.as_str(), "system" | "developer"))
            .unwrap_or(false);
        let mut start_idx = 0usize;
        if enable_thinking || has_sys {
            out.push_str("<|turn>system\n");
            if enable_thinking {
                out.push_str("<|think|>\n");
            }
            if has_sys {
                out.push_str(messages[0].content.trim());
                start_idx = 1;
            }
            out.push_str("<turn|>\n");
        }
        for m in &messages[start_idx..] {
            let role = match m.role.as_str() {
                "assistant" | "model" => "model",
                "system" | "developer" => "system",
                _ => "user",
            };
            out.push_str("<|turn>");
            out.push_str(role);
            out.push('\n');
            out.push_str(m.content.trim());
            out.push_str("<turn|>\n");
        }
        if add_generation_prompt {
            out.push_str("<|turn>model\n");
            if !enable_thinking {
                out.push_str("<|channel>thought\n<channel|>");
            }
        }
        out
    }

    /// Moonshot Kimi (`Kimi-Linear-48B-A3B-Instruct`, `Kimi-K2`/`K3`) canonical chat template.
    pub fn format_kimi_prompt(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> String {
        let mut out = String::new();
        for m in messages {
            match m.role.as_str() {
                "user" => {
                    out.push_str("<|im_user|>user<|im_middle|>");
                    out.push_str(&m.content);
                    out.push_str("<|im_end|>");
                }
                "assistant" => {
                    out.push_str("<|im_assistant|>assistant<|im_middle|>");
                    out.push_str(&m.content);
                    out.push_str("<|im_end|>");
                }
                "system" | "developer" => {
                    out.push_str("<|im_system|>system<|im_middle|>");
                    out.push_str(&m.content);
                    out.push_str("<|im_end|>");
                }
                other => {
                    out.push_str("<|im_system|>");
                    out.push_str(other);
                    out.push_str("<|im_middle|>");
                    out.push_str(&m.content);
                    out.push_str("<|im_end|>");
                }
            }
        }
        if add_generation_prompt {
            out.push_str("<|im_assistant|>assistant<|im_middle|>");
        }
        out
    }

    /// Exact Thinking Machines Inkling-2-Mini canonical chat template (`chat_template.jinja`).
    pub fn format_inkling2_prompt(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        reasoning_effort: Option<&str>,
    ) -> String {
        let mut out = String::new();
        let effort_val = inkling2_effort_str(reasoning_effort);
        let mut effort_emitted = false;
        for m in messages {
            let role = match m.role.as_str() {
                "system" | "developer" => "system",
                "assistant" | "model" => "assistant",
                "tool" => "tool",
                _ => "user",
            };
            if !effort_emitted && role != "system" {
                out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
                out.push_str(&effort_val);
                out.push_str("<|end_message|>");
                effort_emitted = true;
            }
            let rtok = match role {
                "system" => "<|message_system|>",
                "assistant" => "<|message_model|>",
                "tool" => "<|message_tool|>",
                _ => "<|message_user|>",
            };
            out.push_str(rtok);
            out.push_str("<|content_text|>");
            out.push_str(&m.content);
            out.push_str("<|end_message|>");
            if role == "assistant" {
                out.push_str("<|content_model_end_sampling|>");
            }
        }
        if !effort_emitted {
            out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
            out.push_str(&effort_val);
            out.push_str("<|end_message|>");
        }
        let _ = add_generation_prompt;
        out
    }

    /// Exact Qwen3.8 official `chat_template.jinja` formatter.
    pub fn format_qwen38_prompt(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        reasoning_effort: Option<&str>,
    ) -> String {
        let mut out = String::new();
        let enable_thinking = !matches!(reasoning_effort, Some("off") | Some("none"));
        let resolved_effort = match reasoning_effort {
            Some("low") => "low",
            Some("medium") => "medium",
            _ => "xhigh",
        };
        let reasoning_instructions = if enable_thinking {
            match resolved_effort {
                "xhigh" => "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
                "low" => "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
                _ => "",
            }
        } else {
            ""
        };
        let first_sys = messages
            .first()
            .filter(|m| matches!(m.role.as_str(), "system" | "developer"))
            .map(|m| m.content.trim());
        if let Some(sc) = first_sys {
            if !sc.is_empty() {
                out.push_str("<|im_start|>system\n");
                if !reasoning_instructions.is_empty() {
                    out.push_str(reasoning_instructions);
                    out.push_str("\n\n");
                }
                out.push_str(sc);
                out.push_str("<|im_end|>\n");
            } else if !reasoning_instructions.is_empty() {
                out.push_str("<|im_start|>system\n");
                out.push_str(reasoning_instructions);
                out.push_str("<|im_end|>\n");
            }
        } else if !reasoning_instructions.is_empty() {
            out.push_str("<|im_start|>system\n");
            out.push_str(reasoning_instructions);
            out.push_str("<|im_end|>\n");
        }
        for (idx, m) in messages.iter().enumerate() {
            let content = m.content.trim();
            match m.role.as_str() {
                "system" | "developer" => {
                    if idx == 0 {
                        continue;
                    }
                }
                "assistant" => {
                    out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
                    out.push_str(content);
                    out.push_str("<|im_end|>\n");
                }
                "tool" => {
                    out.push_str("<|im_start|>user\n<tool_response>\n");
                    out.push_str(content);
                    out.push_str("\n</tool_response><|im_end|>\n");
                }
                _ => {
                    out.push_str("<|im_start|>user\n");
                    out.push_str(content);
                    out.push_str("<|im_end|>\n");
                }
            }
        }
        if add_generation_prompt {
            out.push_str("<|im_start|>assistant\n");
            if enable_thinking {
                out.push_str("<think>\n");
            } else {
                out.push_str("<think>\n\n</think>\n\n");
            }
        }
        out
    }

    /// Standard Qwen3.5 / Kvark-Sparkle-1.x ChatML formatter (`tokenizer.json`).
    pub fn format_qwen35_prompt(&self, messages: &[ChatMessage], add_generation_prompt: bool) -> String {
        let mut out = String::new();
        for m in messages {
            let role = match m.role.as_str() {
                "system" | "developer" => "system",
                "assistant" => "assistant",
                "tool" => "tool",
                _ => "user",
            };
            out.push_str("<|im_start|>");
            out.push_str(role);
            out.push('\n');
            out.push_str(&m.content);
            out.push_str("<|im_end|>\n");
        }
        if add_generation_prompt {
            if self.vocab.contains_key("<think>") {
                out.push_str("<|im_start|>assistant\n<think>\n");
            } else {
                out.push_str("<|im_start|>assistant\n");
            }
        }
        out
    }

    /// Exact DeepSeek-V4.1 chat / thinking prompt formatter (matches `encoding/encoding.py`).
    pub fn format_dsv41_prompt(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        thinking: bool,
        reasoning_effort: u32,
    ) -> String {
        let mut out = String::new();
        out.push_str("<｜begin▁of▁sentence｜>");
        if thinking {
            out.push_str(&format!(
                "<｜System｜>Reasoning Effort: {} (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
                reasoning_effort.clamp(1, 100)
            ));
        }
        for (idx, m) in messages.iter().enumerate() {
            match m.role.as_str() {
                "system" => {
                    if thinking && idx == 0 {
                        out.push_str(&m.content);
                    } else {
                        out.push_str("<｜System｜>");
                        out.push_str(&m.content);
                    }
                }
                "assistant" => {
                    out.push_str("<｜Assistant｜></think>");
                    out.push_str(&m.content);
                    out.push_str("<｜end▁of▁sentence｜>");
                }
                _ => {
                    out.push_str("<｜User｜>");
                    out.push_str(&m.content);
                }
            }
        }
        if add_generation_prompt {
            if thinking {
                out.push_str("<｜Assistant｜><think>");
            } else {
                out.push_str("<｜Assistant｜></think>");
            }
        }
        out
    }

    /// Encode UTF-8 text into exact BPE token IDs (splitting added/special tokens first).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 8);
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut plain_start = 0usize;

        while pos < bytes.len() {
            if !self.added_first_byte[bytes[pos] as usize] {
                pos += 1;
                continue;
            }
            let rest = &text[pos..];
            let mut matched: Option<&AddedTok> = None;
            for at in &self.added_tokens {
                if !at.content.is_empty() && rest.starts_with(&at.content) {
                    matched = Some(at);
                    break;
                }
            }
            if let Some(at) = matched {
                if pos > plain_start {
                    self.encode_plain(&text[plain_start..pos], &mut ids);
                }
                ids.push(at.id);
                pos += at.content.len();
                plain_start = pos;
            } else {
                let ch_len = rest.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                pos += ch_len;
            }
        }
        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], &mut ids);
        }
        ids
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if self.is_unigram {
            self.encode_unigram_plain(text, out);
            return;
        }
        if self.is_tiktoken {
            let pieces = if self.is_tekken {
                tekken_pretokenize(text)
            } else {
                qwen4_pretokenize(text)
            };
            if pieces.len() >= 16 {
                let mut cache: HashMap<&str, (u32, u16), FxBuildHasher> =
                    HashMap::with_capacity_and_hasher(pieces.len().min(4096), FxBuildHasher);
                let mut arena: Vec<u32> = Vec::with_capacity(pieces.len().min(4096) * 2);
                for piece in pieces {
                    if let Some(&(off, len)) = cache.get(piece) {
                        let s = off as usize;
                        out.extend_from_slice(&arena[s..s + len as usize]);
                    } else {
                        let before = out.len();
                        self.tiktoken_bpe_encode(piece.as_bytes(), out);
                        let produced = &out[before..];
                        if produced.len() <= u16::MAX as usize && arena.len() < (1 << 20) {
                            let off = arena.len() as u32;
                            arena.extend_from_slice(produced);
                            cache.insert(piece, (off, produced.len() as u16));
                        }
                    }
                }
            } else {
                for piece in pieces {
                    self.tiktoken_bpe_encode(piece.as_bytes(), out);
                }
            }
            return;
        }
        if self.is_sp_bpe {
            let norm = text.replace(' ', "\u{2581}");
            let mut work: Vec<u32> = Vec::with_capacity(256);
            let mut start = 0usize;
            while start < norm.len() {
                let end = if norm.len() - start <= 2048 {
                    norm.len()
                } else {
                    // Split cleanly on a non-repeated `▁` boundary for very long prompts
                    let mut cut = start + 2048;
                    while cut > start && !norm.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    if let Some(rel) = norm[start..cut].rfind('\u{2581}') {
                        if rel > 0 { start + rel } else { cut }
                    } else {
                        cut
                    }
                };
                let slice = &norm[start..end];
                if !self.bpe_sp_ids_into(slice, &mut work, out) {
                    for sym in self.bpe(slice) {
                        if let Some(&id) = self.vocab.get(&sym) {
                            out.push(id);
                        } else {
                            for b in sym.as_bytes() {
                                let hex = format!("<0x{b:02X}>");
                                if let Some(&id) = self.vocab.get(&hex) {
                                    out.push(id);
                                }
                            }
                        }
                    }
                }
                start = end;
            }
            return;
        }
        let pieces = if self.is_deepseek_v41() {
            deepseek_pretokenize(text)
        } else if self.is_inkling2() || self.is_muse_glimmer() {
            o200k_pretokenize(text)
        } else if self.is_qwen35_chatml() || self.is_qwen4_gguf {
            qwen4_pretokenize(text)
        } else {
            gpt2_pretokenize(text)
        };
        let mut work: Vec<u32> = Vec::with_capacity(64);
        if pieces.len() >= 16 {
            let mut cache: HashMap<&str, (u32, u16), FxBuildHasher> =
                HashMap::with_capacity_and_hasher(pieces.len().min(8192), FxBuildHasher);
            let mut arena: Vec<u32> = Vec::with_capacity(pieces.len().min(8192) * 2);
            for piece in pieces {
                if let Some(&(off, len)) = cache.get(piece) {
                    let s = off as usize;
                    out.extend_from_slice(&arena[s..s + len as usize]);
                    continue;
                }
                let before = out.len();
                if !self.bpe_bytes_ids_into(piece.as_bytes(), &mut work, out) {
                    self.encode_piece_slow_fallback(piece, out);
                }
                let produced = &out[before..];
                if produced.len() <= u16::MAX as usize && arena.len() < (1 << 20) {
                    let off = arena.len() as u32;
                    arena.extend_from_slice(produced);
                    cache.insert(piece, (off, produced.len() as u16));
                }
            }
        } else {
            for piece in pieces {
                if !self.bpe_bytes_ids_into(piece.as_bytes(), &mut work, out) {
                    self.encode_piece_slow_fallback(piece, out);
                }
            }
        }
    }

    #[inline]
    fn run_bpe_ids_inplace(&self, work: &mut Vec<u32>) {
        while work.len() > 1 {
            let mut best_rank = u32::MAX;
            let mut best_a = 0u32;
            let mut best_b = 0u32;
            let mut best_merged = 0u32;
            let n = work.len() - 1;
            for i in 0..n {
                let a = work[i];
                let b = work[i + 1];
                if let Some(&(rank, merged)) = self.merges_id.get(&(a, b)) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_a = a;
                        best_b = b;
                        best_merged = merged;
                    }
                }
            }
            if best_rank == u32::MAX {
                break;
            }
            let len = work.len();
            let mut i = 0usize;
            let mut w = 0usize;
            while i < len {
                if i + 1 < len && work[i] == best_a && work[i + 1] == best_b {
                    work[w] = best_merged;
                    w += 1;
                    i += 2;
                } else {
                    work[w] = work[i];
                    w += 1;
                    i += 1;
                }
            }
            work.truncate(w);
        }
    }

    #[inline]
    fn bpe_bytes_ids_into(&self, bytes: &[u8], work: &mut Vec<u32>, out: &mut Vec<u32>) -> bool {
        if bytes.is_empty() {
            return true;
        }
        work.clear();
        for &b in bytes {
            let s = self.byte_to_sym[b as usize];
            if s == u32::MAX {
                return false;
            }
            work.push(s);
        }
        if work.len() > 1 {
            self.run_bpe_ids_inplace(work);
        }
        for &s in work.iter() {
            if self.sym_to_vocab[s as usize] == u32::MAX {
                return false;
            }
        }
        for &s in work.iter() {
            out.push(self.sym_to_vocab[s as usize]);
        }
        true
    }

    #[inline]
    fn bpe_sp_ids_into(&self, slice: &str, work: &mut Vec<u32>, out: &mut Vec<u32>) -> bool {
        if slice.is_empty() {
            return true;
        }
        work.clear();
        for ch in slice.chars() {
            let Some(&s) = self.char_to_sym.get(&ch) else {
                return false;
            };
            work.push(s);
        }
        if work.len() > 1 {
            self.run_bpe_ids_inplace(work);
        }
        for &s in work.iter() {
            if self.sym_to_vocab[s as usize] == u32::MAX {
                return false;
            }
        }
        for &s in work.iter() {
            out.push(self.sym_to_vocab[s as usize]);
        }
        true
    }

    fn encode_unigram_plain(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let mut norm = String::with_capacity(text.len() + 8);
        if self.unigram_add_prefix_space && !text.starts_with('\u{2581}') {
            norm.push('\u{2581}');
        }
        for ch in text.chars() {
            if ch == ' ' {
                norm.push('\u{2581}');
            } else {
                norm.push(ch);
            }
        }
        let n = norm.len();
        let mut best_score = vec![f64::NEG_INFINITY; n + 1];
        let mut best_prev: Vec<(usize, u32)> = vec![(0, u32::MAX); n + 1];
        best_score[0] = 0.0;

        let max_len = self.unigram_max_piece_len.max(4);
        for (i, ch) in norm.char_indices() {
            let base = best_score[i];
            if !base.is_finite() {
                continue;
            }
            let lim = (i + max_len).min(n);
            let mut j = i + ch.len_utf8();
            while j <= lim {
                if norm.is_char_boundary(j) {
                    if let Some(&(id, sc)) = self.unigram_pieces.get(&norm[i..j]) {
                        let cand = base + sc;
                        if cand > best_score[j] {
                            best_score[j] = cand;
                            best_prev[j] = (i, id);
                        }
                    }
                }
                if j == lim {
                    break;
                }
                let next_c = norm[j..].chars().next().unwrap();
                j += next_c.len_utf8();
            }
            // Guaranteed forward progress via single-char byte-fallback / unk
            let j_ch = i + ch.len_utf8();
            let fb_sc = base - 1e9;
            if fb_sc > best_score[j_ch] {
                best_score[j_ch] = fb_sc;
                best_prev[j_ch] = (i, u32::MAX);
            }
        }

        let mut segs: Vec<(usize, usize, u32)> = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let (prev, tid) = best_prev[cur];
            segs.push((prev, cur, tid));
            if prev == cur {
                break;
            }
            cur = prev;
        }
        segs.reverse();
        for (s, e, tid) in segs {
            if tid != u32::MAX {
                out.push(tid);
            } else {
                let mut all_bytes = true;
                let mut byte_ids = Vec::new();
                for b in &norm.as_bytes()[s..e] {
                    let hex = format!("<0x{b:02X}>");
                    if let Some(&bid) = self.vocab.get(&hex) {
                        byte_ids.push(bid);
                    } else {
                        all_bytes = false;
                        break;
                    }
                }
                if all_bytes && !byte_ids.is_empty() {
                    out.extend(byte_ids);
                } else if let Some(u) = self.unk_id {
                    out.push(u);
                }
            }
        }
    }

    fn encode_piece_slow_fallback(&self, piece: &str, out: &mut Vec<u32>) {
        let mapped: String = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize])
            .collect();
        for sym in self.bpe(&mapped) {
            if let Some(&id) = self.vocab.get(&sym) {
                out.push(id);
            } else {
                for ch in sym.chars() {
                    let s = ch.to_string();
                    if let Some(&id) = self.vocab.get(&s) {
                        out.push(id);
                    }
                }
            }
        }
    }

    fn tiktoken_bpe_encode(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if let Some(&id) = self.tiktoken_ranks.get(piece) {
            out.push(id);
            return;
        }
        // Standard tiktoken byte-pair merge: start with single-byte spans and greedily merge min-rank pair.
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        for i in 0..piece.len() {
            let r = if i + 1 < piece.len() {
                self.tiktoken_ranks
                    .get(&piece[i..i + 2])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            parts.push((i, r));
        }
        parts.push((piece.len(), u32::MAX));

        while parts.len() > 2 {
            let mut min_rank = u32::MAX;
            let mut min_idx = usize::MAX;
            for (i, part) in parts.iter().enumerate().take(parts.len() - 2) {
                if part.1 < min_rank {
                    min_rank = part.1;
                    min_idx = i;
                }
            }
            if min_rank == u32::MAX {
                break;
            }
            // Merge parts[min_idx] and parts[min_idx + 1]
            parts.remove(min_idx + 1);
            // Recompute rank at min_idx (merging new [min_idx..min_idx+2])
            parts[min_idx].1 = if min_idx + 2 < parts.len() {
                self.tiktoken_ranks
                    .get(&piece[parts[min_idx].0..parts[min_idx + 2].0])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            // Recompute rank at min_idx - 1
            if min_idx > 0 {
                parts[min_idx - 1].1 = if min_idx + 1 < parts.len() {
                    self.tiktoken_ranks
                        .get(&piece[parts[min_idx - 1].0..parts[min_idx + 1].0])
                        .copied()
                        .unwrap_or(u32::MAX)
                } else {
                    u32::MAX
                };
            }
        }
        for i in 0..parts.len() - 1 {
            let slice = &piece[parts[i].0..parts[i + 1].0];
            if let Some(&id) = self.tiktoken_ranks.get(slice) {
                out.push(id);
            } else {
                for &b in slice {
                    if let Some(&id) = self.tiktoken_ranks.get(&[b][..]) {
                        out.push(id);
                    }
                }
            }
        }
    }

    fn bpe(&self, token: &str) -> Vec<String> {
        let mut word: Vec<String> = token.chars().map(|c| c.to_string()).collect();
        if word.len() <= 1 {
            return word;
        }
        loop {
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;
            for i in 0..word.len() - 1 {
                let key = (word[i].clone(), word[i + 1].clone());
                if let Some(&rank) = self.merges.get(&key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some(key);
                    }
                }
            }
            let Some((first, second)) = best_pair else {
                break;
            };
            let mut new_word = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    let mut merged = String::with_capacity(first.len() + second.len());
                    merged.push_str(&first);
                    merged.push_str(&second);
                    new_word.push(merged);
                    i += 2;
                } else {
                    new_word.push(word[i].clone());
                    i += 1;
                }
            }
            word = new_word;
            if word.len() <= 1 {
                break;
            }
        }
        word
    }

    /// Decode a single token ID into raw UTF-8 bytes (empty if special and `skip_special` is true).
    pub fn token_bytes(&self, id: u32, skip_special: bool) -> Vec<u8> {
        let idx = id as usize;
        if idx >= self.id_to_piece.len() {
            return Vec::new();
        }
        if skip_special && self.special_ids.contains(&id) {
            return Vec::new();
        }
        if self.is_tiktoken {
            return self.tiktoken_raw.get(idx).cloned().unwrap_or_default();
        }
        if self.is_sp_bpe || self.is_unigram {
            let piece = &self.id_to_piece[idx];
            // `<0xXX>` SentencePiece byte-fallback token
            if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                    return vec![b];
                }
            }
            return piece.replace('\u{2581}', " ").into_bytes();
        }
        // Non-special added tokens (like multi-space tokens 50254..50276) are stored as raw strings!
        if self.added_id_set.contains(&id) {
            return self.id_to_piece[idx].as_bytes().to_vec();
        }
        let piece = &self.id_to_piece[idx];
        let mut bytes = Vec::with_capacity(piece.len());
        for ch in piece.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                bytes.push(b);
            } else {
                let mut buf = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        bytes
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(&self.token_bytes(id, skip_special));
        }
        let s = String::from_utf8_lossy(&bytes).into_owned();
        if self.is_unigram && self.unigram_add_prefix_space {
            if let Some(rest) = s.strip_prefix(' ') {
                return rest.to_string();
            }
        }
        s
    }
}

/// Incremental UTF-8-safe streaming token decoder (never splits multi-byte emojis across SSE chunks).
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, tok: &BpeTokenizer, id: u32, skip_special: bool) -> String {
        self.push_preserving_tool_tags(tok, id, skip_special, false)
    }

    /// Streaming UTF-8 decoder that optionally preserves `<tool_call>` / `</tool_call>`
    /// even when the tokenizer marks them `special: true` (as Qwen4 & Qwen3.8 do!).
    pub fn push_preserving_tool_tags(
        &mut self,
        tok: &BpeTokenizer,
        id: u32,
        skip_special: bool,
        preserve_tool_tags: bool,
    ) -> String {
        let keep_this = preserve_tool_tags
            && matches!(
                tok.id_to_piece.get(id as usize).map(|s| s.as_str()),
                Some("<tool_call>")
                    | Some("</tool_call>")
                    | Some("<|content_thinking|>")
                    | Some("<|content_text|>")
                    | Some("<|content_invoke_tool_json|>")
                    | Some("<|end_message|>")
                    | Some("<|message_model|>")
                    | Some("<|start|>")
                    | Some("<|message|>")
                    | Some("<|eom|>")
                    | Some("<|eot|>")
            );
        self.pending
            .extend_from_slice(&tok.token_bytes(id, skip_special && !keep_this));
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_string();
                self.pending.clear();
                out
            }
            Err(e) => {
                let valid = e.valid_up_to();
                let out = if valid > 0 {
                    std::str::from_utf8(&self.pending[..valid]).unwrap().to_string()
                } else {
                    String::new()
                };
                if e.error_len().is_some() {
                    // Truly invalid byte sequence: flush lossily
                    let rest = String::from_utf8_lossy(&self.pending[valid..]).into_owned();
                    self.pending.clear();
                    return out + &rest;
                }
                self.pending.drain(..valid);
                out
            }
        }
    }

    pub fn flush(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

/// Exact hand-written GPT-2 ByteLevel pre-tokenizer:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
fn gpt2_pretokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;

    while i < text.len() {
        let rest = &text[i..];

        // 1. Contractions
        if let Some(len) = match_contraction(rest) {
            out.push(&text[i..i + len]);
            i += len;
            continue;
        }

        let mut chars = rest.char_indices();
        let (_, c0) = chars.next().unwrap();

        // 2-4. Optional single ASCII space followed by letter / number / symbol run
        if c0 == ' ' {
            if let Some((n_off, c1)) = chars.next() {
                if c1.is_alphabetic() {
                    let end = i + n_off + scan_while(&rest[n_off..], char::is_alphabetic);
                    out.push(&text[i..end]);
                    i = end;
                    continue;
                } else if c1.is_numeric() {
                    let end = i + n_off + scan_while(&rest[n_off..], char::is_numeric);
                    out.push(&text[i..end]);
                    i = end;
                    continue;
                } else if !c1.is_whitespace() {
                    let end = i + n_off + scan_while(&rest[n_off..], is_symbol);
                    out.push(&text[i..end]);
                    i = end;
                    continue;
                }
            }
        }

        if c0.is_alphabetic() {
            let end = i + scan_while(rest, char::is_alphabetic);
            out.push(&text[i..end]);
            i = end;
            continue;
        }
        if c0.is_numeric() {
            let end = i + scan_while(rest, char::is_numeric);
            out.push(&text[i..end]);
            i = end;
            continue;
        }
        if !c0.is_whitespace() {
            let end = i + scan_while(rest, is_symbol);
            out.push(&text[i..end]);
            i = end;
            continue;
        }

        // 5. Whitespace: `\s+(?!\S)|\s+`
        let ws_len = scan_while(rest, char::is_whitespace);
        let ws_slice = &rest[..ws_len];
        let next_pos = i + ws_len;
        if next_pos < bytes.len() && ws_slice.chars().count() > 1 {
            // Leave the final whitespace char so it can attach to the next word!
            let last_ch = ws_slice.chars().next_back().unwrap();
            let split = ws_len - last_ch.len_utf8();
            out.push(&text[i..i + split]);
            i += split;
        } else {
            out.push(&text[i..next_pos]);
            i = next_pos;
        }
    }
    out
}

fn match_contraction(s: &str) -> Option<usize> {
    if !s.starts_with('\'') {
        return None;
    }
    for pat in ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"] {
        if s.starts_with(pat) {
            return Some(pat.len());
        }
    }
    None
}

fn is_symbol(c: char) -> bool {
    !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric()
}

fn scan_while(s: &str, pred: fn(char) -> bool) -> usize {
    for (idx, ch) in s.char_indices() {
        if !pred(ch) {
            return idx;
        }
    }
    s.len()
}

fn is_cjk_jp(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FA5}' | '\u{3040}'..='\u{309F}' | '\u{30A0}'..='\u{30FF}')
}

fn is_combining_mark(c: char) -> bool {
    matches!(c, '\u{0300}'..='\u{036F}' | '\u{1AB0}'..='\u{1AFF}' | '\u{1DC0}'..='\u{1DFF}' | '\u{20D0}'..='\u{20FF}' | '\u{FE20}'..='\u{FE2F}')
}

fn is_letter_or_mark(c: char) -> bool {
    c.is_alphabetic() || is_combining_mark(c)
}

fn is_punct_or_sym(c: char) -> bool {
    c.is_ascii_punctuation()
        || (!c.is_ascii()
            && !c.is_alphabetic()
            && !c.is_numeric()
            && !c.is_whitespace()
            && !c.is_control()
            && !is_combining_mark(c))
}

/// Exact hand-written 3-stage DeepSeek-V4.1 pre-tokenizer (matches `tokenizer.json` 100%):
/// 1. `Split(\p{N}{1,3})`
/// 2. `Split([一-龥぀-ゟ゠-ヿ]+)`
/// 3. `Split([!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)`
fn deepseek_pretokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    // Stage 1: isolate 1..=3 digit runs
    let mut s1 = Vec::new();
    let mut i = 0usize;
    let mut plain_start = 0usize;
    while i < text.len() {
        let rest = &text[i..];
        let ch = rest.chars().next().unwrap();
        if ch.is_numeric() {
            if i > plain_start {
                s1.push((&text[plain_start..i], false));
            }
            let mut end = i;
            for (cnt, (off, c)) in rest.char_indices().enumerate() {
                if !c.is_numeric() || cnt == 3 {
                    break;
                }
                end = i + off + c.len_utf8();
            }
            s1.push((&text[i..end], true));
            i = end;
            plain_start = i;
        } else {
            i += ch.len_utf8();
        }
    }
    if plain_start < text.len() {
        s1.push((&text[plain_start..], false));
    }

    // Stage 2: isolate CJK / Hiragana / Katakana runs
    let mut s2 = Vec::new();
    for (chunk, locked) in s1 {
        if locked {
            s2.push((chunk, true));
            continue;
        }
        let mut j = 0usize;
        let mut pstart = 0usize;
        while j < chunk.len() {
            let rest = &chunk[j..];
            let ch = rest.chars().next().unwrap();
            if is_cjk_jp(ch) {
                if j > pstart {
                    s2.push((&chunk[pstart..j], false));
                }
                let len = scan_while(rest, is_cjk_jp);
                s2.push((&chunk[j..j + len], true));
                j += len;
                pstart = j;
            } else {
                j += ch.len_utf8();
            }
        }
        if pstart < chunk.len() {
            s2.push((&chunk[pstart..], false));
        }
    }

    // Stage 3: main DeepSeek regex split on remaining chunks
    for (chunk, locked) in s2 {
        if locked {
            out.push(chunk);
            continue;
        }
        let mut k = 0usize;
        while k < chunk.len() {
            let rest = &chunk[k..];
            let mut chars = rest.char_indices();
            let (_, c0) = chars.next().unwrap();

            // Alt 1: [ASCII_PUNCT][A-Za-z]+
            if c0.is_ascii_punctuation() {
                if let Some((n_off, c1)) = chars.next() {
                    if c1.is_ascii_alphabetic() {
                        let end = k + n_off + scan_while(&rest[n_off..], |c| c.is_ascii_alphabetic());
                        out.push(&chunk[k..end]);
                        k = end;
                        continue;
                    }
                }
            }

            // Alt 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
            if is_letter_or_mark(c0) {
                let end = k + scan_while(rest, is_letter_or_mark);
                out.push(&chunk[k..end]);
                k = end;
                continue;
            }
            if c0 != '\r' && c0 != '\n' && !is_punct_or_sym(c0) {
                if let Some((n_off, c1)) = rest.char_indices().nth(1) {
                    if is_letter_or_mark(c1) {
                        let end = k + n_off + scan_while(&rest[n_off..], is_letter_or_mark);
                        out.push(&chunk[k..end]);
                        k = end;
                        continue;
                    }
                }
            }

            // Alt 3: ` ?[\p{P}\p{S}]+[\r\n]*`
            if c0 == ' ' {
                if let Some((n_off, c1)) = rest.char_indices().nth(1) {
                    if is_punct_or_sym(c1) {
                        let p_len = scan_while(&rest[n_off..], is_punct_or_sym);
                        let nl_off = n_off + p_len;
                        let nl_len = scan_while(&rest[nl_off..], |c| c == '\r' || c == '\n');
                        let end = k + nl_off + nl_len;
                        out.push(&chunk[k..end]);
                        k = end;
                        continue;
                    }
                }
            }
            if is_punct_or_sym(c0) {
                let p_len = scan_while(rest, is_punct_or_sym);
                let nl_len = scan_while(&rest[p_len..], |c| c == '\r' || c == '\n');
                let end = k + p_len + nl_len;
                out.push(&chunk[k..end]);
                k = end;
                continue;
            }

            // Alt 4 & 5: `\s*[\r\n]+|\s+(?!\S)|\s+`
            if c0.is_whitespace() {
                let ws_len = scan_while(rest, char::is_whitespace);
                let ws_slice = &rest[..ws_len];
                if let Some(last_nl) = ws_slice.rfind(['\r', '\n']) {
                    let ch = ws_slice[last_nl..].chars().next().unwrap();
                    let end = k + last_nl + ch.len_utf8();
                    out.push(&chunk[k..end]);
                    k = end;
                    continue;
                }
                let next_pos = k + ws_len;
                if next_pos < chunk.len() && ws_slice.chars().count() > 1 {
                    let last_ch = ws_slice.chars().next_back().unwrap();
                    let split = ws_len - last_ch.len_utf8();
                    out.push(&chunk[k..k + split]);
                    k += split;
                } else {
                    out.push(&chunk[k..next_pos]);
                    k = next_pos;
                }
                continue;
            }

            // Fallback single character
            let end = k + c0.len_utf8();
            out.push(&chunk[k..end]);
            k = end;
        }
    }
    out
}

/// Minimal zero-dependency RFC 4648 Base64 decoder (for `tiktoken.model`).
fn decode_base64(input: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for &b in input {
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b' ' | b'\r' | b'\n' | b'\t' => continue,
            _ => return None,
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}

fn match_contraction_ci(s: &str) -> Option<usize> {
    if !s.starts_with('\'') {
        return None;
    }
    let bytes = s.as_bytes();
    if bytes.len() >= 3 {
        let b1 = bytes[1].to_ascii_lowercase();
        let b2 = bytes[2].to_ascii_lowercase();
        if matches!((b1, b2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return Some(3);
        }
    }
    if bytes.len() >= 2 {
        let b1 = bytes[1].to_ascii_lowercase();
        if matches!(b1, b's' | b't' | b'm' | b'd') {
            return Some(2);
        }
    }
    None
}

/// Exact hand-written Qwen4 / Qwen3.8 tiktoken pre-tokenizer (matches `Qwen4Tokenizer.pat_str`):
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn qwen4_pretokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < text.len() {
        let rest = &text[i..];
        // Alt 1: case-insensitive contractions
        if let Some(len) = match_contraction_ci(rest) {
            out.push(&text[i..i + len]);
            i += len;
            continue;
        }
        let mut chars = rest.char_indices();
        let (_, c0) = chars.next().unwrap();

        // Alt 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if is_letter_or_mark(c0) {
            let end = i + scan_while(rest, is_letter_or_mark);
            out.push(&text[i..end]);
            i = end;
            continue;
        }
        if c0 != '\r' && c0 != '\n' && !c0.is_alphabetic() && !c0.is_numeric() {
            if let Some((n_off, c1)) = chars.next() {
                if is_letter_or_mark(c1) {
                    let end = i + n_off + scan_while(&rest[n_off..], is_letter_or_mark);
                    out.push(&text[i..end]);
                    i = end;
                    continue;
                }
            }
        }

        // Alt 3: single digit `\p{N}`
        if c0.is_numeric() {
            let end = i + c0.len_utf8();
            out.push(&text[i..end]);
            i = end;
            continue;
        }

        // Alt 4: ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
        let is_q4_sym = |c: char| !c.is_whitespace() && !is_letter_or_mark(c) && !c.is_numeric();
        if c0 == ' ' {
            if let Some((n_off, c1)) = rest.char_indices().nth(1) {
                if is_q4_sym(c1) {
                    let p_len = scan_while(&rest[n_off..], is_q4_sym);
                    let nl_off = n_off + p_len;
                    let nl_len = scan_while(&rest[nl_off..], |c| c == '\r' || c == '\n');
                    let end = i + nl_off + nl_len;
                    out.push(&text[i..end]);
                    i = end;
                    continue;
                }
            }
        }
        if is_q4_sym(c0) {
            let p_len = scan_while(rest, is_q4_sym);
            let nl_len = scan_while(&rest[p_len..], |c| c == '\r' || c == '\n');
            let end = i + p_len + nl_len;
            out.push(&text[i..end]);
            i = end;
            continue;
        }

        // Alt 5 & 6 & 7: `\s*[\r\n]+|\s+(?!\S)|\s+`
        if c0.is_whitespace() {
            let ws_len = scan_while(rest, char::is_whitespace);
            let ws_slice = &rest[..ws_len];
            if let Some(last_nl) = ws_slice.rfind(['\r', '\n']) {
                let ch = ws_slice[last_nl..].chars().next().unwrap();
                let end = i + last_nl + ch.len_utf8();
                out.push(&text[i..end]);
                i = end;
                continue;
            }
            let next_pos = i + ws_len;
            if next_pos < text.len() && ws_slice.chars().count() > 1 {
                let last_ch = ws_slice.chars().next_back().unwrap();
                let split = ws_len - last_ch.len_utf8();
                out.push(&text[i..i + split]);
                i += split;
            } else {
                out.push(&text[i..next_pos]);
                i = next_pos;
            }
            continue;
        }

        let end = i + c0.len_utf8();
        out.push(&text[i..end]);
        i = end;
    }
    out
}

fn inkling2_effort_str(reasoning_effort: Option<&str>) -> String {
    let env_eff = std::env::var("COCOON_INKLING2_EFFORT").ok();
    let raw = reasoning_effort
        .or(env_eff.as_deref())
        .unwrap_or("high")
        .trim();
    match raw.to_ascii_lowercase().as_str() {
        "none" | "off" | "0" | "0.0" => "0".to_string(),
        "minimal" => "0.1".to_string(),
        "low" => "0.2".to_string(),
        "medium" => "0.7".to_string(),
        "high" => "0.9".to_string(),
        "xhigh" | "max" => "0.99".to_string(),
        other => {
            if let Ok(v) = other.parse::<f64>() {
                let c = v.clamp(0.0, 0.99);
                if c == 0.0 {
                    "0".to_string()
                } else {
                    format!("{c}")
                }
            } else {
                "0".to_string()
            }
        }
    }
}

#[inline]
fn is_o200k_upper_or_other(c: char) -> bool {
    (c.is_alphabetic() && !c.is_lowercase()) || is_combining_mark(c)
}

#[inline]
fn is_o200k_lower_or_other(c: char) -> bool {
    (c.is_alphabetic() && !c.is_uppercase()) || is_combining_mark(c)
}

#[inline]
fn is_o200k_prefix(c: char) -> bool {
    c != '\r' && c != '\n' && !c.is_alphabetic() && !c.is_numeric()
}

/// Match `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?`
fn match_o200k_alt1(s: &str) -> Option<usize> {
    let mut chars: Vec<(usize, char)> = Vec::new();
    for (idx, ch) in s.char_indices() {
        if is_letter_or_mark(ch) {
            chars.push((idx, ch));
        } else {
            break;
        }
    }
    if chars.is_empty() {
        return None;
    }
    // Greedy prefix of upper_or_other, followed by 1+ lower_or_other:
    // find longest prefix chars[0..k] that ends in 1+ lower_or_other after an upper_or_other* run.
    let mut upper_end = 0usize;
    while upper_end < chars.len() && is_o200k_upper_or_other(chars[upper_end].1) {
        upper_end += 1;
    }
    let mut lower_end = upper_end;
    while lower_end < chars.len() && is_o200k_lower_or_other(chars[lower_end].1) {
        lower_end += 1;
    }
    // If upper_end consumed a non-cased letter (Lo/Lm/M) that could serve as lower_or_other+, backtrack by 1
    let word_cnt = if lower_end > upper_end {
        lower_end
    } else {
        let mut back = upper_end;
        while back > 0 && is_o200k_lower_or_other(chars[back - 1].1) {
            back -= 1;
        }
        if back < upper_end {
            upper_end
        } else {
            return None;
        }
    };
    let word_bytes = if word_cnt < chars.len() {
        chars[word_cnt].0
    } else {
        let last = chars[word_cnt - 1];
        last.0 + last.1.len_utf8()
    };
    let cont = match_contraction_ci(&s[word_bytes..]).unwrap_or(0);
    Some(word_bytes + cont)
}

/// Match `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?`
fn match_o200k_alt2(s: &str) -> Option<usize> {
    let mut iter = s.char_indices().peekable();
    let (_, first) = *iter.peek()?;
    if !is_o200k_upper_or_other(first) {
        return None;
    }
    let mut end = 0usize;
    while let Some(&(idx, ch)) = iter.peek() {
        if is_o200k_upper_or_other(ch) {
            end = idx + ch.len_utf8();
            iter.next();
        } else {
            break;
        }
    }
    while let Some(&(idx, ch)) = iter.peek() {
        if is_o200k_lower_or_other(ch) {
            end = idx + ch.len_utf8();
            iter.next();
        } else {
            break;
        }
    }
    let cont = match_contraction_ci(&s[end..]).unwrap_or(0);
    Some(end + cont)
}

/// Mistral Tekken v7 pre-tokenizer (`o200k`-style letter runs + single-digit `\p{N}`).
fn tekken_pretokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < text.len() {
        let rest = &text[i..];
        let c0 = rest.chars().next().unwrap();
        let c0_len = c0.len_utf8();
        if is_o200k_prefix(c0) {
            if let Some(len) = match_o200k_alt1(&rest[c0_len..]) {
                let end = i + c0_len + len;
                out.push(&text[i..end]);
                i = end;
                continue;
            }
        }
        if let Some(len) = match_o200k_alt1(rest) {
            let end = i + len;
            out.push(&text[i..end]);
            i = end;
            continue;
        }
        if is_o200k_prefix(c0) {
            if let Some(len) = match_o200k_alt2(&rest[c0_len..]) {
                let end = i + c0_len + len;
                out.push(&text[i..end]);
                i = end;
                continue;
            }
        }
        if let Some(len) = match_o200k_alt2(rest) {
            let end = i + len;
            out.push(&text[i..end]);
            i = end;
            continue;
        }
        if c0.is_numeric() {
            let end = i + c0_len;
            out.push(&text[i..end]);
            i = end;
            continue;
        }
        let is_sym = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();
        let is_nl_slash = |c: char| c == '\r' || c == '\n' || c == '/';
        if c0 == ' ' {
            if let Some((n_off, c1)) = rest.char_indices().nth(1) {
                if is_sym(c1) {
                    let p_len = scan_while(&rest[n_off..], is_sym);
                    let tail_off = n_off + p_len;
                    let tail_len = scan_while(&rest[tail_off..], is_nl_slash);
                    let end = i + tail_off + tail_len;
                    out.push(&text[i..end]);
                    i = end;
                    continue;
                }
            }
        }
        if is_sym(c0) {
            let p_len = scan_while(rest, is_sym);
            let tail_len = scan_while(&rest[p_len..], is_nl_slash);
            let end = i + p_len + tail_len;
            out.push(&text[i..end]);
            i = end;
            continue;
        }
        if c0.is_whitespace() {
            let ws_len = scan_while(rest, char::is_whitespace);
            let ws_slice = &rest[..ws_len];
            if let Some(last_nl) = ws_slice.rfind(['\r', '\n']) {
                let ch = ws_slice[last_nl..].chars().next().unwrap();
                let end = i + last_nl + ch.len_utf8();
                out.push(&text[i..end]);
                i = end;
                continue;
            }
            let next_pos = i + ws_len;
            if next_pos < text.len() && ws_slice.chars().count() > 1 {
                let last_ch = ws_slice.chars().next_back().unwrap();
                let split = ws_len - last_ch.len_utf8();
                out.push(&text[i..i + split]);
                i += split;
            } else {
                out.push(&text[i..next_pos]);
                i = next_pos;
            }
            continue;
        }
        let end = i + c0_len;
        out.push(&text[i..end]);
        i = end;
    }
    out
}

/// Exact hand-written OpenAI `o200k_base` / Thinking Machines Inkling-2 pre-tokenizer:
/// `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn o200k_pretokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < text.len() {
        let rest = &text[i..];
        let c0 = rest.chars().next().unwrap();
        let c0_len = c0.len_utf8();

        // Alt 1: optional prefix + [upper/other]*[lower/other]+ + optional contraction
        if is_o200k_prefix(c0) {
            if let Some(len) = match_o200k_alt1(&rest[c0_len..]) {
                let end = i + c0_len + len;
                out.push(&text[i..end]);
                i = end;
                continue;
            }
        }
        if let Some(len) = match_o200k_alt1(rest) {
            let end = i + len;
            out.push(&text[i..end]);
            i = end;
            continue;
        }

        // Alt 2: optional prefix + [upper/other]+[lower/other]* + optional contraction
        if is_o200k_prefix(c0) {
            if let Some(len) = match_o200k_alt2(&rest[c0_len..]) {
                let end = i + c0_len + len;
                out.push(&text[i..end]);
                i = end;
                continue;
            }
        }
        if let Some(len) = match_o200k_alt2(rest) {
            let end = i + len;
            out.push(&text[i..end]);
            i = end;
            continue;
        }

        // Alt 3: `\p{N}{1,3}`
        if c0.is_numeric() {
            let mut end = i;
            for (cnt, (off, ch)) in rest.char_indices().enumerate() {
                if !ch.is_numeric() || cnt == 3 {
                    break;
                }
                end = i + off + ch.len_utf8();
            }
            out.push(&text[i..end]);
            i = end;
            continue;
        }

        // Alt 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
        let is_o2_sym = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();
        let is_nl_slash = |c: char| c == '\r' || c == '\n' || c == '/';
        if c0 == ' ' {
            if let Some((n_off, c1)) = rest.char_indices().nth(1) {
                if is_o2_sym(c1) {
                    let p_len = scan_while(&rest[n_off..], is_o2_sym);
                    let tail_off = n_off + p_len;
                    let tail_len = scan_while(&rest[tail_off..], is_nl_slash);
                    let end = i + tail_off + tail_len;
                    out.push(&text[i..end]);
                    i = end;
                    continue;
                }
            }
        }
        if is_o2_sym(c0) {
            let p_len = scan_while(rest, is_o2_sym);
            let tail_len = scan_while(&rest[p_len..], is_nl_slash);
            let end = i + p_len + tail_len;
            out.push(&text[i..end]);
            i = end;
            continue;
        }

        // Alt 5, 6, 7: `\s*[\r\n]+|\s+(?!\S)|\s+`
        if c0.is_whitespace() {
            let ws_len = scan_while(rest, char::is_whitespace);
            let ws_slice = &rest[..ws_len];
            if let Some(last_nl) = ws_slice.rfind(['\r', '\n']) {
                let ch = ws_slice[last_nl..].chars().next().unwrap();
                let end = i + last_nl + ch.len_utf8();
                out.push(&text[i..end]);
                i = end;
                continue;
            }
            let next_pos = i + ws_len;
            if next_pos < text.len() && ws_slice.chars().count() > 1 {
                let last_ch = ws_slice.chars().next_back().unwrap();
                let split = ws_len - last_ch.len_utf8();
                out.push(&text[i..i + split]);
                i += split;
            } else {
                out.push(&text[i..next_pos]);
                i = next_pos;
            }
            continue;
        }

        let end = i + c0_len;
        out.push(&text[i..end]);
        i = end;
    }
    out
}

/// Render a historical assistant `ChatToolCall` in native Qwen4 XML-ish format (`encoding_qwen4.py`).
fn format_qwen4_tool_call(tc: &ChatToolCall) -> String {
    let mut s = format!("<tool_call>\n<function={}>\n", tc.name);
    if let Ok(JsonValue::Object(map)) = parse_json(&tc.arguments) {
        let mut keys: Vec<&String> = map.keys().collect();
        keys.sort();
        for k in keys {
            let v = &map[k];
            let v_str = match v {
                JsonValue::String(st) => st.clone(),
                other => other.to_json_string(),
            };
            s.push_str(&format!("<parameter={k}>\n{v_str}\n</parameter>\n"));
        }
    }
    s.push_str("</function>\n</tool_call>");
    s
}

/// Render a historical assistant `ChatToolCall` in standard Qwen3 / Hermes JSON format.
fn format_hermes_tool_call(tc: &ChatToolCall) -> String {
    let args_json = if parse_json(&tc.arguments).is_ok() {
        tc.arguments.trim().to_string()
    } else {
        escape_json_str(&tc.arguments)
    };
    format!(
        "<tool_call>\n{{\"name\": {}, \"arguments\": {}}}\n</tool_call>",
        escape_json_str(&tc.name),
        args_json
    )
}

/// Parse `<tool_call>...</tool_call>` blocks from model output (after `</think>` stripping).
/// Supports BOTH:
/// 1. Native Qwen4 XML-ish format:
///    `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>`
/// 2. Standard Qwen3 / Hermes JSON format:
///    `<tool_call>\n{"name": "NAME", "arguments": {...}}\n</tool_call>`
///
/// Returns `(cleaned_visible_content, parsed_tool_calls)`.
pub fn parse_tool_calls(text: &str) -> (String, Vec<ChatToolCall>) {
    parse_tool_calls_with_tools(text, &[])
}

/// Record of an opt-in P0-b tool-call namespace normalization (`Namespace.name` -> `name`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolNameNormalization {
    pub original: String,
    pub normalized: String,
}

/// Normalize `Namespace.name` -> `name` ONLY when:
/// 1. `raw_name` is NOT itself a declared tool in `tools`, AND
/// 2. the suffix after the last `.` (`name`) IS an exact declared tool in `tools`.
///
/// Never rewrites arguments.
pub(crate) fn maybe_normalize_tool_name(raw_name: &str, tools: &[ToolDef]) -> Option<String> {
    if tools.is_empty() || tools.iter().any(|t| t.name == raw_name) {
        return None;
    }
    let (ns, leaf) = raw_name.rsplit_once('.')?;
    if ns.is_empty() || leaf.is_empty() {
        return None;
    }
    if tools.iter().any(|t| t.name == leaf) {
        Some(leaf.to_string())
    } else {
        None
    }
}

/// Schema-aware variant of `parse_tool_calls`: respects OpenAI JSON-Schema parameter types
/// (matching `qwen4_detector.py` so `type: "string"` parameters stay strings while numeric/float
/// parameters such as `0.05` and arrays/objects decode as native JSON values).
/// Tool-name namespace normalization is strictly OFF here so Core and Wave 1 callers are unchanged.
pub fn parse_tool_calls_with_tools(text: &str, tools: &[ToolDef]) -> (String, Vec<ChatToolCall>) {
    let (vis, calls, _) = parse_tool_calls_with_tools_ex(text, tools, false);
    (vis, calls)
}

/// Extended variant of `parse_tool_calls_with_tools` supporting opt-in P0-b `Namespace.name` -> `name`
/// normalization when `normalize_names == true` (off by default).
/// Arguments are never rewritten; every applied normalization is returned for response metadata and server logs.
pub fn parse_tool_calls_with_tools_ex(
    text: &str,
    tools: &[ToolDef],
    normalize_names: bool,
) -> (String, Vec<ChatToolCall>, Vec<ToolNameNormalization>) {
    let (vis, mut calls) = parse_tool_calls_with_tools_inner(text, tools);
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
    (vis, calls, norms)
}

fn parse_tool_calls_with_tools_inner(text: &str, tools: &[ToolDef]) -> (String, Vec<ChatToolCall>) {
    let mut calls = Vec::new();
    let mut visible = String::with_capacity(text.len());
    let mut pos = 0usize;

    while let Some(rel_start) = text[pos..].find("<tool_call>") {
        let start = pos + rel_start;
        visible.push_str(&text[pos..start]);
        let body_start = start + "<tool_call>".len();
        let (body, next_pos) = if let Some(rel_end) = text[body_start..].find("</tool_call>") {
            let end = body_start + rel_end;
            (&text[body_start..end], end + "</tool_call>".len())
        } else {
            // Tolerate EOS cutting off the final closing tag if body still has a complete call
            (&text[body_start..], text.len())
        };

        let parsed_list = parse_tool_call_body_multi(body.trim(), calls.len(), tools);
        if !parsed_list.is_empty() {
            calls.extend(parsed_list);
        } else {
            // Not a valid tool call block: preserve verbatim in visible content
            visible.push_str(&text[start..next_pos]);
        }
        pos = next_pos;
    }
    visible.push_str(&text[pos..]);
    if calls.is_empty() && text.contains("<function=") {
        let mut vis2 = String::new();
        let mut p2 = 0usize;
        while let Some(rel) = text[p2..].find("<function=") {
            let start = p2 + rel;
            vis2.push_str(&text[p2..start]);
            let end = if let Some(re) = text[start..].find("</function>") {
                start + re + "</function>".len()
            } else {
                text.len()
            };
            if let Some(parsed) = parse_single_tool_call_body(&text[start..end], calls.len(), tools) {
                calls.push(parsed);
            } else {
                vis2.push_str(&text[start..end]);
            }
            p2 = end;
        }
        vis2.push_str(&text[p2..]);
        if !calls.is_empty() {
            return (vis2.trim().to_string(), calls);
        }
    }
    // Format C: Native Inkling-2 `<|content_invoke_tool_json|>{"name":"...","args":{...}}<|end_message|>`
    if calls.is_empty() && text.contains("<|content_invoke_tool_json|>") {
        let mut vis3 = String::new();
        let mut p3 = 0usize;
        let tag = "<|content_invoke_tool_json|>";
        while let Some(rel) = text[p3..].find(tag) {
            let start = p3 + rel;
            // Strip any `<|message_model|>func_name` prefix immediately preceding the tag
            let seg = &text[p3..start];
            if let Some(mm) = seg.rfind("<|message_model|>") {
                vis3.push_str(&seg[..mm]);
            } else {
                vis3.push_str(seg);
            }
            let body_start = start + tag.len();
            let (body, next_pos) = if let Some(re) = text[body_start..].find("<|end_message|>") {
                (&text[body_start..body_start + re], body_start + re + "<|end_message|>".len())
            } else {
                (&text[body_start..], text.len())
            };
            if let Ok(j) = parse_json(body.trim()) {
                if let Some(name) = j.get("name").and_then(|v| v.as_str()) {
                    let arguments = match j.get("args").or_else(|| j.get("arguments")) {
                        Some(JsonValue::String(s)) => s.clone(),
                        Some(other) => other.to_json_string(),
                        None => "{}".to_string(),
                    };
                    calls.push(ChatToolCall {
                        id: format!("call_cocoon_{}", calls.len()),
                        name: name.to_string(),
                        arguments,
                    });
                    p3 = next_pos;
                    continue;
                }
            }
            vis3.push_str(&text[start..next_pos]);
            p3 = next_pos;
        }
        vis3.push_str(&text[p3..]);
        if !calls.is_empty() {
            return (vis3.trim().to_string(), calls);
        }
    }
    // Format D: Native DeepSeek-V4.1 DSML (`<｜DSML｜ calls>` / `<｜DSML｜function_calls>` + `<｜DSML｜ invoke name="...">`)
    if calls.is_empty() && text.contains("｜DSML｜") {
        let mut vis4 = String::with_capacity(text.len());
        let mut p4 = 0usize;
        let open_tags = ["<｜DSML｜ calls>", "<｜DSML｜function_calls>"];
        let close_tags = ["</｜DSML｜ calls>", "</｜DSML｜function_calls>"];
        let mut found_outer = false;
        while p4 < text.len() {
            let mut next_open: Option<(usize, usize)> = None;
            for (ti, &ot) in open_tags.iter().enumerate() {
                if let Some(rel) = text[p4..].find(ot) {
                    let abs = p4 + rel;
                    if next_open.map(|(best, _)| abs < best).unwrap_or(true) {
                        next_open = Some((abs, ti));
                    }
                }
            }
            let Some((start, ti)) = next_open else {
                break;
            };
            found_outer = true;
            vis4.push_str(&text[p4..start]);
            let body_start = start + open_tags[ti].len();
            let (body, next_pos) = if let Some(re) = text[body_start..].find(close_tags[ti]) {
                (&text[body_start..body_start + re], body_start + re + close_tags[ti].len())
            } else {
                (&text[body_start..], text.len())
            };
            let parsed = parse_dsml_invokes(body, calls.len(), tools);
            if !parsed.is_empty() {
                calls.extend(parsed);
            } else {
                vis4.push_str(&text[start..next_pos]);
            }
            p4 = next_pos;
        }
        if found_outer {
            vis4.push_str(&text[p4..]);
            if !calls.is_empty() {
                return (vis4.trim().to_string(), calls);
            }
        } else {
            // Bare `<｜DSML｜ invoke name="...">` without outer wrapper
            let parsed = parse_dsml_invokes(text, 0, tools);
            if !parsed.is_empty() {
                let first_inv = text
                    .find("<｜DSML｜ invoke")
                    .or_else(|| text.find("<｜DSML｜invoke"))
                    .unwrap_or(0);
                return (text[..first_inv].trim().to_string(), parsed);
            }
        }
    }
    (visible.trim().to_string(), calls)
}

fn extract_xml_attr<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("{key}=\"");
    let pos = header.find(&pat)?;
    let rest = &header[pos + pat.len()..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn parse_dsml_invokes(body: &str, base_idx: usize, tools: &[ToolDef]) -> Vec<ChatToolCall> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let inv_opens = ["<｜DSML｜ invoke", "<｜DSML｜invoke"];
    let inv_closes = ["</｜DSML｜ invoke>", "</｜DSML｜invoke>"];
    let par_opens = ["<｜DSML｜ parameter", "<｜DSML｜parameter"];
    let par_closes = ["</｜DSML｜ parameter>", "</｜DSML｜parameter>"];

    while pos < body.len() {
        let mut next_inv: Option<(usize, usize)> = None;
        for (ii, &tag) in inv_opens.iter().enumerate() {
            if let Some(rel) = body[pos..].find(tag) {
                let abs = pos + rel;
                if next_inv.map(|(b, _)| abs < b).unwrap_or(true) {
                    next_inv = Some((abs, ii));
                }
            }
        }
        let Some((inv_start, ii)) = next_inv else {
            break;
        };
        let hdr_start = inv_start + inv_opens[ii].len();
        let Some(hdr_end_rel) = body[hdr_start..].find('>') else {
            break;
        };
        let hdr = &body[hdr_start..hdr_start + hdr_end_rel];
        let inner_start = hdr_start + hdr_end_rel + 1;
        let (inner, next_pos) = {
            let mut best_end: Option<(usize, usize)> = None;
            for &ct in &inv_closes {
                if let Some(re) = body[inner_start..].find(ct) {
                    let abs = inner_start + re;
                    if best_end.map(|(b, _)| abs < b).unwrap_or(true) {
                        best_end = Some((abs, abs + ct.len()));
                    }
                }
            }
            match best_end {
                Some((e, np)) => (&body[inner_start..e], np),
                None => (&body[inner_start..], body.len()),
            }
        };
        if let Some(fn_name) = extract_xml_attr(hdr, "name") {
            let mut kv_pairs: Vec<(String, String)> = Vec::new();
            let mut pp = 0usize;
            while pp < inner.len() {
                let mut next_par: Option<(usize, usize)> = None;
                for (pi, &pt) in par_opens.iter().enumerate() {
                    if let Some(rel) = inner[pp..].find(pt) {
                        let abs = pp + rel;
                        if next_par.map(|(b, _)| abs < b).unwrap_or(true) {
                            next_par = Some((abs, pi));
                        }
                    }
                }
                let Some((p_start, pi)) = next_par else {
                    break;
                };
                let ph_start = p_start + par_opens[pi].len();
                let Some(ph_end_rel) = inner[ph_start..].find('>') else {
                    break;
                };
                let phdr = &inner[ph_start..ph_start + ph_end_rel];
                let val_start = ph_start + ph_end_rel + 1;
                let (val_raw, p_next) = {
                    let mut best_pe: Option<(usize, usize)> = None;
                    for &ct in &par_closes {
                        if let Some(re) = inner[val_start..].find(ct) {
                            let abs = val_start + re;
                            if best_pe.map(|(b, _)| abs < b).unwrap_or(true) {
                                best_pe = Some((abs, abs + ct.len()));
                            }
                        }
                    }
                    match best_pe {
                        Some((e, np)) => (&inner[val_start..e], np),
                        None => (&inner[val_start..], inner.len()),
                    }
                };
                if let Some(pkey) = extract_xml_attr(phdr, "name") {
                    let str_attr = extract_xml_attr(phdr, "string");
                    let schema_ty = lookup_param_schema_type(tools, fn_name, pkey);
                    let json_val = if str_attr == Some("true") || schema_ty == Some("string") {
                        escape_json_str(val_raw)
                    } else {
                        let trimmed = val_raw.trim();
                        if let Ok(jv) = parse_json(trimmed) {
                            jv.to_json_string()
                        } else {
                            escape_json_str(val_raw)
                        }
                    };
                    kv_pairs.push((pkey.to_string(), json_val));
                }
                pp = p_next;
            }
            let mut args = String::from("{");
            for (k_i, (k, v)) in kv_pairs.iter().enumerate() {
                if k_i > 0 {
                    args.push(',');
                }
                args.push_str(&escape_json_str(k));
                args.push(':');
                args.push_str(v);
            }
            args.push('}');
            out.push(ChatToolCall {
                id: format!("call_cocoon_{}", base_idx + out.len()),
                name: fn_name.to_string(),
                arguments: args,
            });
        }
        pos = next_pos;
    }
    out
}

fn parse_tool_call_body_multi(body: &str, base_idx: usize, tools: &[ToolDef]) -> Vec<ChatToolCall> {
    if body.contains("<function=") {
        let mut out = Vec::new();
        let mut p = 0usize;
        while let Some(rel) = body[p..].find("<function=") {
            let start = p + rel;
            let end = if let Some(fe) = body[start..].find("</function>") {
                start + fe + "</function>".len()
            } else {
                body.len()
            };
            if let Some(c) = parse_single_tool_call_body(&body[start..end], base_idx + out.len(), tools) {
                out.push(c);
            }
            p = end;
        }
        return out;
    }
    parse_single_tool_call_body(body, base_idx, tools).into_iter().collect()
}

fn infer_schema_type(schema: &JsonValue) -> Option<&'static str> {
    if let Some(direct) = schema.get("type") {
        match direct {
            JsonValue::String(s) => {
                return match s.to_ascii_lowercase().as_str() {
                    "string" => Some("string"),
                    "integer" => Some("integer"),
                    "number" | "float" => Some("number"),
                    "boolean" => Some("boolean"),
                    "object" | "dict" => Some("object"),
                    "array" | "tuple" => Some("array"),
                    "null" => Some("null"),
                    _ => None,
                };
            }
            JsonValue::Array(arr) => {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        if !s.eq_ignore_ascii_case("null") {
                            return match s.to_ascii_lowercase().as_str() {
                                "string" => Some("string"),
                                "integer" => Some("integer"),
                                "number" | "float" => Some("number"),
                                "boolean" => Some("boolean"),
                                "object" | "dict" => Some("object"),
                                "array" | "tuple" => Some("array"),
                                _ => None,
                            };
                        }
                    }
                }
            }
            _ => {}
        }
    }
    for uk in ["anyOf", "oneOf"] {
        if let Some(arr) = schema.get(uk).and_then(|v| v.as_arr()) {
            for choice in arr {
                if let Some(t) = infer_schema_type(choice) {
                    if t != "null" {
                        return Some(t);
                    }
                }
            }
        }
    }
    if schema.get("properties").is_some() {
        return Some("object");
    }
    if schema.get("items").is_some() {
        return Some("array");
    }
    None
}

pub(crate) fn lookup_param_schema_type(tools: &[ToolDef], fn_name: &str, param_key: &str) -> Option<&'static str> {
    if tools.is_empty() {
        return None;
    }
    let fn_norm = fn_name.replace('.', "_");
    for td in tools {
        if td.name != fn_name && td.name.replace('.', "_") != fn_norm {
            continue;
        }
        let Ok(j) = parse_json(&td.raw_json) else {
            continue;
        };
        let func = j.get("function").unwrap_or(&j);
        let Some(prop) = func
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.get(param_key))
        else {
            continue;
        };
        return infer_schema_type(prop);
    }
    None
}

fn is_valid_json_number(t: &str) -> bool {
    let bytes = t.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let mut i = 0usize;
    if bytes[i] == b'-' {
        i += 1;
        if i >= bytes.len() {
            return false;
        }
    }
    // Integer part: either single '0' or [1-9][0-9]*
    if bytes[i] == b'0' {
        i += 1;
        if i < bytes.len() && bytes[i].is_ascii_digit() {
            return false; // Reject leading-zero integers like "01234"
        }
    } else if bytes[i].is_ascii_digit() {
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    } else {
        return false;
    }
    // Optional fraction: .[0-9]+
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == frac_start {
            return false;
        }
    }
    // Optional exponent: [eE][+-]?[0-9]+
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let exp_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            return false;
        }
    }
    i == bytes.len() && t.parse::<f64>().map(|v| v.is_finite()).unwrap_or(false)
}

fn parse_single_tool_call_body(body: &str, idx: usize, tools: &[ToolDef]) -> Option<ChatToolCall> {
    // Format A: Native Qwen4 `<function=NAME>...</function>`
    if let Some(fn_start) = body.find("<function=") {
        let after = &body[fn_start + "<function=".len()..];
        let gt = after.find('>')?;
        let fn_name = after[..gt].trim().to_string();
        if fn_name.is_empty() {
            return None;
        }
        let params_region = match after[gt + 1..].find("</function>") {
            Some(fe) => &after[gt + 1..gt + 1 + fe],
            None => &after[gt + 1..],
        };
        let mut args_kv: Vec<(String, String)> = Vec::new();
        let mut p = 0usize;
        while let Some(p_rel) = params_region[p..].find("<parameter=") {
            let p_start = p + p_rel + "<parameter=".len();
            let Some(p_gt) = params_region[p_start..].find('>') else {
                break;
            };
            let key = params_region[p_start..p_start + p_gt].trim().to_string();
            let val_start = p_start + p_gt + 1;
            let Some(val_end_rel) = params_region[val_start..].find("</parameter>") else {
                break;
            };
            let mut val = &params_region[val_start..val_start + val_end_rel];
            if let Some(s) = val.strip_prefix("\r\n").or_else(|| val.strip_prefix('\n')) {
                val = s;
            }
            if let Some(s) = val.strip_suffix("\r\n").or_else(|| val.strip_suffix('\n')) {
                val = s;
            }
            let schema_ty = lookup_param_schema_type(tools, &fn_name, &key);
            let json_val = encode_param_value_as_json(val, schema_ty);
            args_kv.push((key, json_val));
            p = val_start + val_end_rel + "</parameter>".len();
        }
        let mut args_json = String::from("{");
        for (i, (k, v)) in args_kv.iter().enumerate() {
            if i > 0 {
                args_json.push(',');
            }
            args_json.push_str(&escape_json_str(k));
            args_json.push(':');
            args_json.push_str(v);
        }
        args_json.push('}');
        return Some(ChatToolCall {
            id: format!("call_cocoon_{idx}"),
            name: fn_name,
            arguments: args_json,
        });
    }

    // Format B: Standard Qwen3 / Hermes JSON `{"name": "...", "arguments": {...}}`
    if let Ok(j) = parse_json(body) {
        let name = j.get("name").and_then(|v| v.as_str())?.trim().to_string();
        if name.is_empty() {
            return None;
        }
        let arguments = match j.get("arguments") {
            Some(JsonValue::String(s)) => s.clone(),
            Some(other) => other.to_json_string(),
            None => "{}".to_string(),
        };
        return Some(ChatToolCall {
            id: format!("call_cocoon_{idx}"),
            name,
            arguments,
        });
    }
    None
}

pub(crate) fn encode_param_value_as_json(val: &str, schema_type: Option<&str>) -> String {
    if schema_type == Some("string") {
        return escape_json_str(val);
    }
    let t = val.trim();
    if t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("false") || t == "null" {
        let lower = if t.eq_ignore_ascii_case("true") {
            "true"
        } else if t.eq_ignore_ascii_case("false") {
            "false"
        } else {
            "null"
        };
        if let Some(st) = schema_type {
            if (st == "boolean" && (lower == "true" || lower == "false"))
                || (st == "null" && lower == "null")
            {
                return lower.to_string();
            }
            return escape_json_str(val);
        }
        return lower.to_string();
    }
    if (t.starts_with('{') && t.ends_with('}'))
        || (t.starts_with('[') && t.ends_with(']'))
    {
        if let Ok(parsed) = parse_json(t) {
            let ok = match schema_type {
                Some("object") => matches!(parsed, JsonValue::Object(_)),
                Some("array") => matches!(parsed, JsonValue::Array(_)),
                Some(_) => false,
                None => true,
            };
            if ok {
                return t.to_string();
            }
        }
    }
    if is_valid_json_number(t) {
        let ok = match schema_type {
            Some("integer") => t.parse::<i64>().is_ok() || t.parse::<f64>().map(|f| f.fract() == 0.0).unwrap_or(false),
            Some("number") | None => true,
            Some(_) => false,
        };
        if ok {
            if schema_type == Some("integer") && t.parse::<i64>().is_err() {
                if let Ok(f) = t.parse::<f64>() {
                    return (f as i64).to_string();
                }
            }
            return t.to_string();
        }
    }
    escape_json_str(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_qwen4_and_hermes_tool_calls() {
        let q4 = "Checking weather.\n<tool_call>\n<function=get_weather>\n<parameter=location>\nTokyo\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n</function>\n</tool_call>";
        let (vis, calls) = parse_tool_calls(q4);
        assert_eq!(vis, "Checking weather.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_cocoon_0");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, r#"{"location":"Tokyo","days":3,"metric":true}"#);

        let hermes = r#"<tool_call>
{"name": "calc", "arguments": {"expr": "2+2", "precision": 4}}
</tool_call>"#;
        let (vis2, calls2) = parse_tool_calls(hermes);
        assert_eq!(vis2, "");
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].name, "calc");
        let parsed_args = parse_json(&calls2[0].arguments).unwrap();
        assert_eq!(parsed_args.get("expr").and_then(|v| v.as_str()), Some("2+2"));
        assert_eq!(parsed_args.get("precision").and_then(|v| v.as_u64()), Some(4));

        // Regression test for BFCL v3 floats in [0, 1) (0.05, 0.5, 0.0, -0.25) and schema-typed strings
        let bfcl_raw = "<tool_call>\n<function=run_two_sample_ttest>\n<parameter=alpha>\n0.05\n</parameter>\n<parameter=rate>\n0.0\n</parameter>\n<parameter=zip>\n01234\n</parameter>\n<parameter=label>\n42\n</parameter>\n<parameter=arr>\n[0.1, 0.2]\n</parameter>\n</function>\n</tool_call>";
        let tools = vec![ToolDef {
            name: "run_two_sample_ttest".into(),
            raw_json: r#"{"type":"function","function":{"name":"run_two_sample_ttest","parameters":{"type":"object","properties":{"alpha":{"type":"number"},"rate":{"type":"number"},"zip":{"type":"string"},"label":{"type":"string"},"arr":{"type":"array"}}}}}"#.into(),
        }];
        let (_, bcalls) = parse_tool_calls_with_tools(bfcl_raw, &tools);
        assert_eq!(bcalls.len(), 1);
        assert_eq!(
            bcalls[0].arguments,
            r#"{"alpha":0.05,"rate":0.0,"zip":"01234","label":"42","arr":[0.1, 0.2]}"#
        );

        // Regression test for BFCL v3 Python-capitalized booleans ("True"/"False") in XML parameters
        let bfcl_bool_raw = "<tool_call>\n<function=forest_growth_forecast>\n<parameter=location>\nYellowstone\n</parameter>\n<parameter=years>\n5\n</parameter>\n<parameter=include_human_impact>\nTrue\n</parameter>\n<parameter=dry_run>\nFalse\n</parameter>\n<parameter=flag_str>\nTrue\n</parameter>\n</function>\n</tool_call>";
        let bool_tools = vec![ToolDef {
            name: "forest_growth_forecast".into(),
            raw_json: r#"{"type":"function","function":{"name":"forest_growth_forecast","parameters":{"type":"object","properties":{"location":{"type":"string"},"years":{"type":"integer"},"include_human_impact":{"type":"boolean"},"dry_run":{"type":"boolean"},"flag_str":{"type":"string"}}}}}"#.into(),
        }];
        let (_, bool_calls) = parse_tool_calls_with_tools(bfcl_bool_raw, &bool_tools);
        assert_eq!(bool_calls.len(), 1);
        assert_eq!(
            bool_calls[0].arguments,
            r#"{"location":"Yellowstone","years":5,"include_human_impact":true,"dry_run":false,"flag_str":"True"}"#
        );
    }

    #[test]
    fn p0_b_tool_name_normalization_rules() {
        let tools = vec![
            ToolDef {
                name: "get_weather".into(),
                raw_json: r#"{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}"#.into(),
            },
            ToolDef {
                name: "ExactNS.declared_tool".into(),
                raw_json: r#"{"type":"function","function":{"name":"ExactNS.declared_tool","parameters":{"type":"object","properties":{}}}}"#.into(),
            },
            ToolDef {
                name: "declared_tool".into(),
                raw_json: r#"{"type":"function","function":{"name":"declared_tool","parameters":{"type":"object","properties":{}}}}"#.into(),
            },
        ];
        // 1. OFF by default: untouched
        let raw = "<tool_call>\n<function=WeatherAPI.get_weather>\n<parameter=city>\nBelgrade\n</parameter>\n</function>\n</tool_call>";
        let (_, calls_off, norms_off) = parse_tool_calls_with_tools_ex(raw, &tools, false);
        assert_eq!(calls_off.len(), 1);
        assert_eq!(calls_off[0].name, "WeatherAPI.get_weather");
        assert!(norms_off.is_empty());

        // 2. ON: normalizes undeclared Namespace.name -> declared name; args byte-identical
        let (_, calls_on, norms_on) = parse_tool_calls_with_tools_ex(raw, &tools, true);
        assert_eq!(calls_on.len(), 1);
        assert_eq!(calls_on[0].name, "get_weather");
        assert_eq!(calls_on[0].arguments, calls_off[0].arguments);
        assert_eq!(
            norms_on,
            vec![ToolNameNormalization {
                original: "WeatherAPI.get_weather".into(),
                normalized: "get_weather".into(),
            }]
        );

        // 3. Exact declared dotted tool is NEVER stripped
        let exact_raw = "<tool_call>\n<function=ExactNS.declared_tool>\n</function>\n</tool_call>";
        let (_, calls_exact, norms_exact) = parse_tool_calls_with_tools_ex(exact_raw, &tools, true);
        assert_eq!(calls_exact[0].name, "ExactNS.declared_tool");
        assert!(norms_exact.is_empty());

        // 4. Undeclared leaf is NEVER stripped
        let unknown_raw = "<tool_call>\n<function=Pkg.unknown_fn>\n</function>\n</tool_call>";
        let (_, calls_unk, norms_unk) = parse_tool_calls_with_tools_ex(unknown_raw, &tools, true);
        assert_eq!(calls_unk[0].name, "Pkg.unknown_fn");
        assert!(norms_unk.is_empty());

        // 5. Hermes JSON + multi-level namespace also works and preserves arguments verbatim
        let hermes_raw = r#"<tool_call>{"name":"pkg.sub.get_weather","arguments":{"city":"Belgrade","days":3}}</tool_call>"#;
        let (_, h_off, _) = parse_tool_calls_with_tools_ex(hermes_raw, &tools, false);
        let (_, h_on, h_norms) = parse_tool_calls_with_tools_ex(hermes_raw, &tools, true);
        assert_eq!(h_on[0].name, "get_weather");
        assert_eq!(h_on[0].arguments, h_off[0].arguments);
        assert_eq!(h_norms.len(), 1);
    }

    #[test]
    fn gpt2_pretokenizer_splits_contractions_and_spaces_exactly() {
        let parts = gpt2_pretokenize("Hello, world! Don't stop   now\n");
        assert_eq!(parts, vec!["Hello", ",", " world", "!", " Don", "'t", " stop", "  ", " now", "\n"]);
    }

    #[test]
    fn o200k_pretokenizer_and_inkling2_tool_calls() {
        let parts = o200k_pretokenize("HelloWorld 1234567 it's DON'T foo_bar/baz\n\n  42");
        assert_eq!(
            parts,
            vec!["Hello", "World", " ", "123", "456", "7", " it's", " DON'T", " foo", "_bar", "/baz", "\n\n", " ", " ", "42"]
        );
        let raw = "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Belgrade\"}}<|end_message|>";
        let (vis, calls) = parse_tool_calls(raw);
        assert_eq!(vis, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, r#"{"city":"Belgrade"}"#);
    }

    #[test]
    fn embedded_bpe_roundtrip_unicode_specials_and_stream_decoder() {
        // Self-contained byte-level BPE fixture (runs in CI without external model checkpoints).
        let (b2u, _) = build_gpt2_byte_tables();
        let mut vocab_entries = Vec::new();
        for b in 0u8..=255u8 {
            let s = b2u[b as usize].to_string();
            vocab_entries.push(format!("{}:{}", escape_json_str(&s), b));
        }
        // Add real BPE merged tokens + special tokens
        let sp = b2u[b' ' as usize];
        vocab_entries.push(format!("{}:256", escape_json_str("He")));
        vocab_entries.push(format!("{}:257", escape_json_str("ll")));
        vocab_entries.push(format!("{}:258", escape_json_str("Hello")));
        vocab_entries.push(format!("{}:259", escape_json_str(&format!("{sp}wo"))));
        vocab_entries.push(format!("{}:260", escape_json_str(&format!("{sp}world"))));
        vocab_entries.push(format!("{}:261", escape_json_str("<|im_start|>")));
        vocab_entries.push(format!("{}:262", escape_json_str("<|im_end|>")));

        let merges = vec![
            "H e".to_string(),
            "l l".to_string(),
            "He ll".to_string(),
            "Hell o".to_string(),
            format!("{sp} w"),
            format!("{sp}w o"),
            format!("{sp}wo r"),
            format!("{sp}wor l"),
            format!("{sp}worl d"),
        ];
        // Also ensure intermediate merge targets exist in vocab
        vocab_entries.push(format!("{}:263", escape_json_str("Hell")));
        vocab_entries.push(format!("{}:264", escape_json_str(&format!("{sp}w"))));
        vocab_entries.push(format!("{}:265", escape_json_str(&format!("{sp}wor"))));
        vocab_entries.push(format!("{}:266", escape_json_str(&format!("{sp}worl"))));

        let merges_json: Vec<String> = merges.iter().map(|m| escape_json_str(m)).collect();
        let tok_json = format!(
            "{{\"added_tokens\":[{{\"id\":261,\"content\":\"<|im_start|>\",\"special\":true}},\
             {{\"id\":262,\"content\":\"<|im_end|>\",\"special\":true}}],\
             \"model\":{{\"vocab\":{{{}}},\"merges\":[{}]}}}}",
            vocab_entries.join(","),
            merges_json.join(",")
        );
        let dir = std::env::temp_dir().join(format!(
            "cocoon_tok_fixture_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();

        let tok = BpeTokenizer::from_dir(&dir).unwrap();
        let sample = "<|im_start|>user\nHello world! Čćžšđ 日本語 🚀\n<|im_end|>";
        let ids = tok.encode(sample);
        assert_eq!(ids[0], 261); // <|im_start|>
        assert_eq!(*ids.last().unwrap(), 262); // <|im_end|>
        assert!(ids.contains(&258)); // BPE merged "Hello"
        assert!(ids.contains(&260)); // BPE merged " world"
        assert_eq!(tok.decode(&ids, false), sample);

        // Verify streaming UTF-8 byte-assembly across multi-byte codepoints (Serbian, CJK, emoji)
        let mut sd = StreamDecoder::new();
        let mut streamed = String::new();
        for &tid in &ids {
            streamed.push_str(&sd.push(&tok, tid, false));
        }
        streamed.push_str(&sd.flush());
        assert_eq!(streamed, sample);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "requires local OLMoE checkpoint via COCOON_OLMOE_DIR"]
    fn real_olmoe_tokenizer_roundtrips_chat_prompt() {
        let dir_env = std::env::var("COCOON_OLMOE_DIR")
            .expect("set COCOON_OLMOE_DIR to run external OLMoE tokenizer test");
        let dir = Path::new(&dir_env);
        assert!(
            dir.join("tokenizer.json").exists(),
            "missing tokenizer.json in {}",
            dir.display()
        );
        let tok = BpeTokenizer::from_dir(dir).unwrap();
        assert_eq!(tok.eos_id, Some(50279));
        let prompt = tok.format_chat_prompt(
            &[ChatMessage {
                role: "user".into(),
                content: "Explain Rust in one sentence.".into(),
            }],
            true,
        ).unwrap();
        let ids = tok.encode(&prompt);
        assert_eq!(ids[0], 50279); // BOS = |||IP_ADDRESS|||
        let decoded = tok.decode(&ids, false);
        assert_eq!(decoded, prompt);
    }

    #[test]
    #[ignore = "requires local DeepSeek-V4.1 checkpoint via COCOON_DSV41_DIR"]
    fn real_deepseek_v41_tokenizer_roundtrips_chat_prompt() {
        let dir_env = std::env::var("COCOON_DSV41_DIR")
            .expect("set COCOON_DSV41_DIR to run external DeepSeek-V4.1 tokenizer test");
        let dir = Path::new(&dir_env);
        assert!(
            dir.join("tokenizer.json").exists(),
            "missing tokenizer.json in {}",
            dir.display()
        );
        let tok = BpeTokenizer::from_dir(dir).unwrap();
        assert!(tok.is_deepseek_v41());
        assert_eq!(tok.bos_id, Some(0));
        assert_eq!(tok.eos_id, Some(1));
        let prompt = tok.format_chat_prompt(
            &[ChatMessage {
                role: "user".into(),
                content: "Explain Rust in one sentence.".into(),
            }],
            true,
        ).unwrap();
        let ids = tok.encode(&prompt);
        assert_eq!(ids[0], 0); // <｜begin▁of▁sentence｜>
        let decoded = tok.decode(&ids, false);
        assert_eq!(decoded, prompt);

        // Verify 100% BIT-EXACT token-ID parity with HuggingFace `tokenizers` on DeepSeek-V4.1!
        assert_eq!(
            tok.encode("<｜begin▁of▁sentence｜><｜User｜>What is 2 + 2? Answer in one short sentence.<｜Assistant｜></think>"),
            vec![0, 128803, 3085, 344, 223, 20, 940, 223, 20, 33, 9361, 295, 834, 3107, 10175, 16, 128804, 128822]
        );
        assert_eq!(
            tok.encode("<｜begin▁of▁sentence｜><｜User｜>Write a Python function def fib(n): to compute the 10th Fibonacci number.<｜Assistant｜></think>"),
            vec![0, 128803, 21750, 260, 15255, 2019, 1351, 10150, 3913, 2605, 304, 23917, 270, 223, 553, 463, 26509, 1167, 16, 128804, 128822]
        );
        assert_eq!(
            tok.encode("Hello, world! Don't stop 2026_test  now\n\nfoo.bar(12345)"),
            vec![19923, 14, 2058, 3, 7740, 1664, 6409, 223, 939, 24, 21525, 223, 1928, 271, 40897, 6229, 287, 10, 6895, 1883, 11]
        );
    }

    #[test]
    fn dsv41_chat_template_matches_encoding_py() {
        // Minimal synthetic DeepSeek-V4.1 tokenizer with canonical special tokens.
        let tok_json = r#"{
            "model": {"type": "BPE", "vocab": {
                "<｜begin▁of▁sentence｜>": 0, "<｜end▁of▁sentence｜>": 1,
                "<｜System｜>": 128802, "<｜User｜>": 128803, "<｜Assistant｜>": 128804,
                "<think>": 128821, "</think>": 128822
            }, "merges": []},
            "added_tokens": [
                {"id": 0, "content": "<｜begin▁of▁sentence｜>", "special": true},
                {"id": 1, "content": "<｜end▁of▁sentence｜>", "special": true},
                {"id": 128802, "content": "<｜System｜>", "special": true},
                {"id": 128803, "content": "<｜User｜>", "special": true},
                {"id": 128804, "content": "<｜Assistant｜>", "special": true},
                {"id": 128821, "content": "<think>", "special": true},
                {"id": 128822, "content": "</think>", "special": true}
            ]
        }"#;
        let dir = std::env::temp_dir().join(format!("cocoon_tok_dsv41_tmpl_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
        let tok = BpeTokenizer::from_dir(&dir).unwrap();
        assert!(tok.is_deepseek_v41());

        let single = tok.format_chat_prompt(
            &[ChatMessage { role: "user".into(), content: "Hi".into() }],
            true,
        ).unwrap();
        assert_eq!(
            single,
            "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>Hi<｜Assistant｜><think>"
        );
        let sys_user = tok.format_chat_prompt(
            &[
                ChatMessage { role: "system".into(), content: "Be concise.".into() },
                ChatMessage { role: "user".into(), content: "Hi".into() },
            ],
            true,
        ).unwrap();
        assert_eq!(
            sys_user,
            "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\nBe concise.<｜User｜>Hi<｜Assistant｜><think>"
        );
        let mt = tok.format_chat_prompt(
            &[
                ChatMessage { role: "user".into(), content: "A".into() },
                ChatMessage { role: "assistant".into(), content: "B".into() },
                ChatMessage { role: "user".into(), content: "C".into() },
            ],
            true,
        ).unwrap();
        assert_eq!(
            mt,
            "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>A<｜Assistant｜></think>B<｜end▁of▁sentence｜><｜User｜>C<｜Assistant｜><think>"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w5_fuzz_tokenizer_and_stream_decoder_std_only_zero_panics() {
        let tok_json = r#"{
            "model": {"type": "BPE", "vocab": {
                "a": 0, "b": 1, "ab": 2, "\u0120": 3, "\u010a": 4, "<think>": 5, "</think>": 6
            }, "merges": ["a b"]},
            "added_tokens": [
                {"id": 5, "content": "<think>", "special": true},
                {"id": 6, "content": "</think>", "special": true}
            ]
        }"#;
        let dir = std::env::temp_dir().join(format!("cocoon_tok_fuzz_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
        let tok = BpeTokenizer::from_dir(&dir).unwrap();

        let mut st = 0x70C_F022u64;
        let mut next = || -> u64 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st
        };
        let pieces = ["a", "b", " ", "\n", "<think>", "</think>", "šđčćž", "🚀", "日本語", "\t\r\0"];
        for _ in 0..1000 {
            let mut s = String::new();
            let n = (next() % 24) as usize;
            for _ in 0..n {
                s.push_str(pieces[(next() as usize) % pieces.len()]);
            }
            let ids = tok.encode(&s);
            let _ = tok.decode(&ids, false);
            let _ = tok.decode(&ids, true);
            let mut sd = StreamDecoder::new();
            for &id in &ids {
                let _ = sd.push(&tok, id, false);
            }
            // Also fuzz out-of-range token IDs
            let _ = sd.push(&tok, u32::MAX, false);
            let _ = sd.flush();
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fast_integer_bpe_matches_string_bpe_bit_exactly() {
        let tok_json = r#"{
            "model": {"type": "BPE", "vocab": {
                "a": 0, "b": 1, "c": 2, "ab": 3, "bc": 4, "aba": 5, "abab": 6,
                "caba": 7, "\u0120": 8, "\u0120a": 9, "\u0120ab": 10, "<|im_start|>": 11, "<|im_end|>": 12
            }, "merges": ["a b", "ab a", "ab ab", "b c", "c aba", "\u0120 a", "\u0120a b"]},
            "added_tokens": [
                {"id": 11, "content": "<|im_start|>", "special": true},
                {"id": 12, "content": "<|im_end|>", "special": true}
            ]
        }"#;
        let tok = BpeTokenizer::from_json_str(tok_json).unwrap();
        let samples = [
            "a b ab aba abab abababab caba cabab bc abc aaaaaa  ab ab ab ".repeat(40),
            "<|im_start|>ab aba caba ababab bc<|im_end|> ".repeat(30),
            "a".to_string(),
            "ababababa cabacaba bcab".to_string(),
        ];
        for s in &samples {
            let fast_ids = tok.encode(s);
            // Compute exact reference via slow string `bpe()`
            let mut ref_ids = Vec::new();
            for (ci, chunk) in s.split("<|im_start|>").enumerate() {
                if ci > 0 {
                    ref_ids.push(11);
                }
                for (j, sub) in chunk.split("<|im_end|>").enumerate() {
                    if j > 0 {
                        ref_ids.push(12);
                    }
                    for piece in qwen4_pretokenize(sub) {
                        tok.encode_piece_slow_fallback(piece, &mut ref_ids);
                    }
                }
            }
            assert_eq!(fast_ids, ref_ids, "fast integer BPE diverged from string BPE");
        }
    }

    #[test]
    fn dsml_parallel_tool_calls_parse_correctly() {
        let out = "Checking both cities.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Belgrade</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"include_hourly\" string=\"false\">true</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let (vis, calls) = parse_tool_calls(out);
        assert_eq!(vis, "Checking both cities.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, r#"{"city":"Belgrade","days":3}"#);
        assert_eq!(calls[1].name, "get_weather");
        assert_eq!(calls[1].arguments, r#"{"city":"Tokyo","include_hourly":true}"#);
    }

    #[test]
    fn openevals_bug5_qwen4_interleaved_thinking_and_xhigh_golden_prompt() {
        // Synthetic Qwen4 tokenizer identified by special tokens `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`.
        let tok_json = r#"{
            "model": {"type": "BPE", "vocab": {
                "a": 0, "<|im_start|>": 248045, "<|im_end|>": 248046,
                "<think>": 248068, "</think>": 248069,
                "<tool_call>": 248058, "</tool_call>": 248059
            }, "merges": []},
            "added_tokens": [
                {"id": 248045, "content": "<|im_start|>", "special": true},
                {"id": 248046, "content": "<|im_end|>", "special": true},
                {"id": 248068, "content": "<think>", "special": true},
                {"id": 248069, "content": "</think>", "special": true},
                {"id": 248058, "content": "<tool_call>", "special": true},
                {"id": 248059, "content": "</tool_call>", "special": true}
            ]
        }"#;
        let mut tok = BpeTokenizer::from_json_str(tok_json).unwrap();
        tok.is_tiktoken = true;
        assert!(tok.is_qwen4(), "fixture must be detected as Qwen4");

        let tools = vec![ToolDef {
            name: "bash".into(),
            raw_json: r#"{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"cmd":{"type":"string"}}}}}"#.into(),
        }];
        let msgs = vec![
            RichChatMessage {
                role: "system".into(),
                content: "You are a systems engineer.".into(),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
            },
            RichChatMessage {
                role: "user".into(),
                content: "Turn 1".into(),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
            },
            RichChatMessage {
                role: "assistant".into(),
                content: "Done turn 1.".into(),
                reasoning_content: Some("old turn reasoning should be compacted".into()),
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
            },
            RichChatMessage {
                role: "user".into(),
                content: "Run tests and fix bug".into(),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
            },
            RichChatMessage {
                role: "assistant".into(),
                content: String::new(),
                reasoning_content: Some("Step 1: inspect test output first.".into()),
                tool_calls: vec![ChatToolCall {
                    id: "call_cocoon_1_0".into(),
                    name: "bash".into(),
                    arguments: r#"{"cmd":"cargo test"}"#.into(),
                }],
                tool_call_id: None,
                name: None,
            },
            RichChatMessage {
                role: "tool".into(),
                content: "1 test failed".into(),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("call_cocoon_1_0".into()),
                name: None,
            },
        ];

        let rendered = tok.format_chat_prompt_with_tools(
            &msgs,
            &tools,
            &ToolChoice::Auto,
            Some("xhigh"),
            true,
        ).unwrap();
        // 1. Single merged system block with xhigh reasoning effort + system text + tools
        assert_eq!(rendered.matches("<|im_start|>system\n").count(), 1, "system block must be merged once: {rendered}");
        assert!(rendered.starts_with("<|im_start|>system\nReasoning effort is set to xhigh.\n\nYou are a systems engineer.\n\n# Tools"), "{rendered}");
        // 2. Historical turn before last user compacts thinking
        assert!(!rendered.contains("old turn reasoning should be compacted"), "pre-last-user reasoning should compact");
        assert!(rendered.contains("<|im_start|>assistant\n<think></think>Done turn 1.<|im_end|>\n"), "{rendered}");
        // 3. Interleaved assistant tool-call turn AFTER last user preserves reasoning_content
        assert!(
            rendered.contains("<|im_start|>assistant\n<think>\nStep 1: inspect test output first.\n</think><tool_call>\n<function=bash>"),
            "interleaved tool-call reasoning must be preserved: {rendered}"
        );
        // 4. Generation prompt ends with open `<think>`
        assert!(rendered.ends_with("<|im_start|>assistant\n<think>"), "{rendered}");
    }

    #[test]
    fn phase_a_unknown_chat_template_fails_closed_no_silent_olmoe_fallback() {
        // Unrecognized Llama-3-style or bare tokenizer MUST NOT silently emit OLMoE `<|user|>` tags
        for tok_json in [
            r#"{"model":{"type":"BPE","vocab":{"hello":0," ":1},"merges":[]},"added_tokens":[]}"#,
            r#"{"model":{"type":"BPE","vocab":{"<|begin_of_text|>":0,"<|start_header_id|>":1,"<|eot_id|>":2,"hi":3},"merges":[]},"added_tokens":[{"id":0,"content":"<|begin_of_text|>","special":true}]}"#,
            r#"{"model":{"type":"BPE","vocab":{"[INST]":0,"[/INST]":1,"hi":2},"merges":[]},"added_tokens":[]}"#,
        ] {
            let tok = BpeTokenizer::from_json_str(tok_json).unwrap();
            assert_eq!(tok.detected_chat_template(), None);
            assert!(!tok.is_olmoe());
            let err = tok
                .format_chat_prompt(&[ChatMessage { role: "user".into(), content: "hi".into() }], true)
                .expect_err("unrecognized tokenizer must fail closed instead of falling back to OLMoE");
            assert!(err.contains("unsupported or unrecognized chat template"), "err={err}");

            let rich = vec![RichChatMessage::from(ChatMessage { role: "user".into(), content: "hi".into() })];
            let err_t = tok
                .format_chat_prompt_with_tools(&rich, &[], &ToolChoice::None, None, true)
                .expect_err("format_chat_prompt_with_tools must also fail closed");
            assert!(err_t.contains("unsupported or unrecognized chat template"), "err_t={err_t}");
        }

        // Genuine OLMoE tokenizer (`|||IP_ADDRESS|||` or `<|user|>` + `<|assistant|>`) still formats cleanly
        let olmoe_json = r#"{"model":{"type":"BPE","vocab":{"|||IP_ADDRESS|||":50279,"hi":0},"merges":[]},"added_tokens":[{"id":50279,"content":"|||IP_ADDRESS|||","special":true}]}"#;
        let olmoe = BpeTokenizer::from_json_str(olmoe_json).unwrap();
        assert!(olmoe.is_olmoe());
        assert_eq!(olmoe.detected_chat_template(), Some("olmoe"));
        let out = olmoe
            .format_chat_prompt(&[ChatMessage { role: "user".into(), content: "hi".into() }], true)
            .expect("explicit OLMoE tokenizer must succeed");
        assert!(out.contains("<|user|>\nhi\n<|assistant|>\n"), "out={out}");
    }

    #[test]
    fn sprint2_jinja_chat_template_from_dir_tekken_and_unigram_viterbi() {
        // 1. Llama-3 style directory with chat_template.jinja loaded via from_dir()
        let dir = std::env::temp_dir().join(format!("cocoon_tok_sprint2_jinja_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("tokenizer.json"),
            r#"{"model":{"type":"BPE","vocab":{"<|begin_of_text|>":0,"<|eot_id|>":1,"hi":2},"merges":[]},"added_tokens":[{"id":0,"content":"<|begin_of_text|>","special":true},{"id":1,"content":"<|eot_id|>","special":true}]}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"bos_token":"<|begin_of_text|>","eos_token":"<|eot_id|>","chat_template":"{{ bos_token }}{% for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>\n\n{{ m.content | trim }}<|eot_id|>{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"}"#,
        )
        .unwrap();
        let tok_j = BpeTokenizer::from_dir(&dir).unwrap();
        assert_eq!(tok_j.detected_chat_template(), Some("jinja"));
        let rendered = tok_j
            .format_chat_prompt(
                &[ChatMessage { role: "user".into(), content: " hello ".into() }],
                true,
            )
            .unwrap();
        assert_eq!(
            rendered,
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nhello<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );
        let _ = std::fs::remove_dir_all(&dir);

        // 2. Mistral tekken.json round-trip (special tokens 0..10 + shifted raw-byte BPE ranks)
        let tekken_dir = std::env::temp_dir().join(format!("cocoon_tok_sprint2_tekken_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tekken_dir);
        std::fs::create_dir_all(&tekken_dir).unwrap();
        let tekken_json = r#"{
            "config": {"default_vocab_size": 32, "default_num_special_tokens": 10},
            "special_tokens": [
                {"rank": 0, "token_str": "<unk>", "is_control": true},
                {"rank": 1, "token_str": "<s>", "is_control": true},
                {"rank": 2, "token_str": "</s>", "is_control": true},
                {"rank": 3, "token_str": "[INST]", "is_control": true},
                {"rank": 4, "token_str": "[/INST]", "is_control": true}
            ],
            "vocab": [
                {"rank": 0, "token_bytes": "SA=="},
                {"rank": 1, "token_bytes": "ZQ=="},
                {"rank": 2, "token_bytes": "bA=="},
                {"rank": 3, "token_bytes": "bw=="},
                {"rank": 4, "token_bytes": "IA=="},
                {"rank": 5, "token_bytes": "SGU="},
                {"rank": 6, "token_bytes": "bGw="},
                {"rank": 7, "token_bytes": "SGVsbA=="},
                {"rank": 8, "token_bytes": "SGVsbG8="},
                {"rank": 9, "token_bytes": "IQ=="}
            ]
        }"#;
        std::fs::write(tekken_dir.join("tekken.json"), tekken_json).unwrap();
        std::fs::write(
            tekken_dir.join("chat_template.jinja"),
            "{{ bos_token }}{% for m in messages %}{% if m.role == 'user' %}[INST] {{ m.content }} [/INST]{% endif %}{% endfor %}",
        )
        .unwrap();
        let tk = BpeTokenizer::from_dir(&tekken_dir).unwrap();
        assert_eq!(tk.bos_id, Some(1));
        assert_eq!(tk.eos_id, Some(2));
        assert_eq!(tk.detected_chat_template(), Some("jinja"));
        let prompt = tk
            .format_chat_prompt(&[ChatMessage { role: "user".into(), content: "Hello!".into() }], true)
            .unwrap();
        assert_eq!(prompt, "<s>[INST] Hello! [/INST]");
        let tids = tk.encode(&prompt);
        assert_eq!(tids, vec![1, 3, 14, 18, 19, 14, 4]); // <s> [INST] ' ' Hello ! ' ' [/INST]
        assert_eq!(tk.decode(&tids, false), prompt);
        assert_eq!(tk.decode(&tids, true), " Hello! ");
        let _ = std::fs::remove_dir_all(&tekken_dir);

        // 3. SentencePiece Unigram Viterbi DP + <0xXX> byte fallback round-trip
        let unigram_json = r#"{
            "model": {
                "type": "Unigram",
                "unk_id": 0,
                "vocab": [
                    ["<unk>", 0.0],
                    ["▁", -5.0],
                    ["▁hello", -1.0],
                    ["▁he", -3.0],
                    ["llo", -3.0],
                    ["▁world", -1.2],
                    ["<0x21>", -6.0]
                ]
            },
            "added_tokens": []
        }"#;
        let ug = BpeTokenizer::from_json_str(unigram_json).unwrap();
        // Viterbi must choose ▁hello (-1.0) over ▁he + llo (-6.0), ▁world (-1.2), and <0x21> for '!'
        let uids = ug.encode("hello world!");
        assert_eq!(uids, vec![2, 5, 6]);
        assert_eq!(ug.decode(&uids, false), "hello world!");
    }

    #[test]
    fn gguf_embedded_qwen4exp_tokenizer_roundtrip_and_chat_template() {
        let mut buf: Vec<u8> = Vec::new();
        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let push_kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            push_str(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_str(b, v);
        };
        let push_kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            push_str(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        let push_kv_str_arr = |b: &mut Vec<u8>, k: &str, arr: &[&str]| {
            push_str(b, k);
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(arr.len() as u64).to_le_bytes());
            for s in arr {
                push_str(b, s);
            }
        };
        let push_kv_i32_arr = |b: &mut Vec<u8>, k: &str, arr: &[i32]| {
            push_str(b, k);
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&5u32.to_le_bytes());
            b.extend_from_slice(&(arr.len() as u64).to_le_bytes());
            for &v in arr {
                b.extend_from_slice(&v.to_le_bytes());
            }
        };

        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
        buf.extend_from_slice(&7u64.to_le_bytes()); // 7 KVs

        push_kv_str(&mut buf, "general.architecture", "qwen4exp");
        push_kv_str(&mut buf, "tokenizer.ggml.model", "gpt2");
        push_kv_str(&mut buf, "tokenizer.ggml.pre", "qwen35");
        let vocab = [
            "H", "i", "!", "\u{0120}", "Hi", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
        ];
        let ttypes = [1i32, 1, 1, 1, 1, 3, 3, 4, 4];
        push_kv_str_arr(&mut buf, "tokenizer.ggml.tokens", &vocab);
        push_kv_i32_arr(&mut buf, "tokenizer.ggml.token_type", &ttypes);
        push_kv_str_arr(&mut buf, "tokenizer.ggml.merges", &["H i"]);
        push_kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", 6);
        while (buf.len() & 31) != 0 {
            buf.push(0);
        }

        let tmp = std::env::temp_dir().join(format!(
            "cocoon_tok_gguf_test_{}.gguf",
            std::process::id()
        ));
        std::fs::write(&tmp, &buf).unwrap();

        let tok = BpeTokenizer::from_dir(&tmp).unwrap();
        assert!(tok.is_qwen4(), "qwen4exp GGUF must be detected as Qwen4");
        assert!(!tok.is_qwen35_chatml(), "qwen4exp GGUF must not fall into qwen35_chatml");
        assert_eq!(tok.detected_chat_template(), Some("qwen4"));
        assert_eq!(tok.eos_id, Some(6));
        let ids = tok.encode("<|im_start|>Hi!<think></think><|im_end|>");
        assert_eq!(ids, vec![5, 4, 2, 7, 8, 6]);
        assert_eq!(tok.decode(&ids, false), "<|im_start|>Hi!<think></think><|im_end|>");
        assert_eq!(tok.decode(&ids, true), "Hi!<think></think>");

        let prompt = tok
            .format_chat_prompt(&[ChatMessage { role: "user".into(), content: "Hi!".into() }], true)
            .unwrap();
        assert!(prompt.contains("Reasoning effort is set to high."));
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>"));

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn kimi_chat_template_format_and_detect() {
        let json = r#"{
            "model": {
                "type": "BPE",
                "vocab": {
                    "H": 0, "i": 1, "!": 2,
                    "<|im_system|>": 3,
                    "<|im_user|>": 4,
                    "<|im_assistant|>": 5,
                    "<|im_middle|>": 6,
                    "<|im_end|>": 7
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 3, "content": "<|im_system|>", "special": true},
                {"id": 4, "content": "<|im_user|>", "special": true},
                {"id": 5, "content": "<|im_assistant|>", "special": true},
                {"id": 6, "content": "<|im_middle|>", "special": true},
                {"id": 7, "content": "<|im_end|>", "special": true}
            ]
        }"#;
        let tok = BpeTokenizer::from_json_str(json).unwrap();
        assert!(tok.is_kimi());
        assert_eq!(tok.detected_chat_template(), Some("kimi"));
        let p = tok
            .format_chat_prompt(
                &[
                    ChatMessage { role: "system".into(), content: "Sys".into() },
                    ChatMessage { role: "user".into(), content: "Hi!".into() },
                ],
                true,
            )
            .unwrap();
        assert_eq!(
            p,
            "<|im_system|>system<|im_middle|>Sys<|im_end|><|im_user|>user<|im_middle|>Hi!<|im_end|><|im_assistant|>assistant<|im_middle|>"
        );
    }
}
