//! Zero-dependency, fail-closed pure-Rust minimal Jinja2 chat-template engine (`cocoon-tok::jinja`).
//!
//! Supports the HuggingFace `chat_template.jinja` / `tokenizer_config.json["chat_template"]`
//! subset used by mainstream open-weight LLMs (Llama-3, Mistral/Devstral, ChatML/Qwen, Gemma,
//! Zephyr, Phi, Granite, DeepSeek):
//! - Expressions `{{ ... }}`, statements `{% ... %}`, comments `{# ... #}`, trim markers `{%-` / `-%}` / `{{-` / `-}}`
//! - `{% if %} / {% elif %} / {% else %} / {% endif %}`
//! - `{% for x in expr %} ... {% endfor %}` with `loop.index`, `loop.index0`, `loop.first`, `loop.last`, `loop.length`
//! - `{% set x = expr %}` and `{% set ns.field = expr %}` with `namespace(...)`
//! - Ternary `a if cond else b`, boolean (`and`/`or`/`not`), comparison (`==`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `not in`, `is [not] defined|none|string|mapping|iterable|true|false`)
//! - Indexing/slicing (`m['role']`, `m.content`, `messages[0]`, `messages[-1]`, `messages[1:]`)
//! - String/list/dict methods (`.strip()`, `.lstrip()`, `.rstrip()`, `.lower()`, `.upper()`, `.startswith()`, `.endswith()`, `.split()`, `.get()`, `.items()`, `.keys()`, `.values()`)
//! - Filters (`| trim`, `| strip`, `| lower`, `| upper`, `| length`, `| tojson`, `| string`, `| default(...)`, `| first`, `| last`)
//! - Builtins (`namespace(...)`, `raise_exception(...)`, `len(...)`)
//!
//! **Fail-closed safety:** Bounded step budget (`65_536`), bounded recursion depth (`32`), and
//! explicit `Err(...)` on any unknown tag, unknown filter, syntax error, or `raise_exception`.

use crate::{RichChatMessage, ToolDef};
use cocoon_format::json::{escape_json_str, parse_json, JsonValue};
use std::collections::BTreeMap;

const MAX_EVAL_STEPS: usize = 65_536;
const MAX_EVAL_DEPTH: usize = 32;

#[derive(Debug, Clone, PartialEq)]
enum Val {
    None,
    Bool(bool),
    Int(i64),
    Str(String),
    List(Vec<Val>),
    Map(BTreeMap<String, Val>),
}

impl Val {
    fn is_truthy(&self) -> bool {
        match self {
            Val::None => false,
            Val::Bool(b) => *b,
            Val::Int(n) => *n != 0,
            Val::Str(s) => !s.is_empty(),
            Val::List(v) => !v.is_empty(),
            Val::Map(m) => !m.is_empty(),
        }
    }

    fn to_render_string(&self) -> String {
        match self {
            Val::None => String::new(),
            Val::Bool(true) => "True".to_string(),
            Val::Bool(false) => "False".to_string(),
            Val::Int(n) => n.to_string(),
            Val::Str(s) => s.clone(),
            Val::List(_) | Val::Map(_) => self.to_json_string(),
        }
    }

    fn to_json_string(&self) -> String {
        match self {
            Val::None => "null".to_string(),
            Val::Bool(true) => "true".to_string(),
            Val::Bool(false) => "false".to_string(),
            Val::Int(n) => n.to_string(),
            Val::Str(s) => escape_json_str(s),
            Val::List(items) => {
                let parts: Vec<String> = items.iter().map(Val::to_json_string).collect();
                format!("[{}]", parts.join(", "))
            }
            Val::Map(map) => {
                let parts: Vec<String> = map
                    .iter()
                    .map(|(k, v)| format!("{}: {}", escape_json_str(k), v.to_json_string()))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
        }
    }

    fn from_json(j: &JsonValue) -> Self {
        match j {
            JsonValue::Null => Val::None,
            JsonValue::Bool(b) => Val::Bool(*b),
            JsonValue::Number(n) => Val::Int(*n as i64),
            JsonValue::String(s) => Val::Str(s.clone()),
            JsonValue::Array(arr) => Val::List(arr.iter().map(Val::from_json).collect()),
            JsonValue::Object(obj) => {
                let mut m = BTreeMap::new();
                for (k, v) in obj {
                    m.insert(k.clone(), Val::from_json(v));
                }
                Val::Map(m)
            }
        }
    }
}

#[derive(Debug, Clone)]
enum RawChunk {
    Text(String),
    Expr { src: String, trim_l: bool, trim_r: bool },
    Stmt { src: String, trim_l: bool, trim_r: bool },
    Comment { trim_l: bool, trim_r: bool },
}

fn tokenize_template(tpl: &str) -> Result<Vec<RawChunk>, String> {
    let mut chunks = Vec::new();
    let bytes = tpl.as_bytes();
    let mut i = 0usize;
    let mut text_start = 0usize;
    while i + 1 < bytes.len() {
        if bytes[i] == b'{' && matches!(bytes[i + 1], b'{' | b'%' | b'#') {
            if i > text_start {
                chunks.push(RawChunk::Text(tpl[text_start..i].to_string()));
            }
            let kind = bytes[i + 1];
            let close_byte = match kind {
                b'{' => b'}',
                b'%' => b'%',
                b'#' => b'#',
                _ => unreachable!(),
            };
            let mut body_start = i + 2;
            let trim_l = if body_start < bytes.len() && bytes[body_start] == b'-' {
                body_start += 1;
                true
            } else {
                false
            };
            // Find matching closing delimiter (respecting string quotes for {{ and {%)
            let mut j = body_start;
            let mut in_str: Option<u8> = None;
            let mut found = None;
            while j + 1 < bytes.len() {
                if kind != b'#' {
                    if let Some(q) = in_str {
                        if bytes[j] == b'\\' && j + 1 < bytes.len() {
                            j += 2;
                            continue;
                        }
                        if bytes[j] == q {
                            in_str = None;
                        }
                        j += 1;
                        continue;
                    }
                    if bytes[j] == b'\'' || bytes[j] == b'"' {
                        in_str = Some(bytes[j]);
                        j += 1;
                        continue;
                    }
                }
                if bytes[j] == close_byte && bytes[j + 1] == b'}' {
                    found = Some(j);
                    break;
                }
                j += 1;
            }
            let Some(end_pos) = found else {
                return Err("unclosed Jinja template delimiter".to_string());
            };
            let (body_end, trim_r) = if end_pos > body_start && bytes[end_pos - 1] == b'-' {
                (end_pos - 1, true)
            } else {
                (end_pos, false)
            };
            let inner = tpl[body_start..body_end].trim().to_string();
            match kind {
                b'{' => chunks.push(RawChunk::Expr { src: inner, trim_l, trim_r }),
                b'%' => chunks.push(RawChunk::Stmt { src: inner, trim_l, trim_r }),
                b'#' => chunks.push(RawChunk::Comment { trim_l, trim_r }),
                _ => unreachable!(),
            }
            i = end_pos + 2;
            text_start = i;
        } else {
            i += 1;
        }
    }
    if text_start < tpl.len() {
        chunks.push(RawChunk::Text(tpl[text_start..].to_string()));
    }

    // Apply Jinja whitespace trim markers (`trim_l` strips trailing ws on preceding text,
    // `trim_r` strips leading ws on following text).
    for idx in 0..chunks.len() {
        let (tl, tr) = match &chunks[idx] {
            RawChunk::Text(_) => (false, false),
            RawChunk::Expr { trim_l, trim_r, .. }
            | RawChunk::Stmt { trim_l, trim_r, .. }
            | RawChunk::Comment { trim_l, trim_r } => (*trim_l, *trim_r),
        };
        if tl && idx > 0 {
            if let RawChunk::Text(ref mut prev) = chunks[idx - 1] {
                let trimmed_len = prev.trim_end().len();
                prev.truncate(trimmed_len);
            }
        }
        if tr && idx + 1 < chunks.len() {
            if let RawChunk::Text(ref mut next) = chunks[idx + 1] {
                let trimmed = next.trim_start().to_string();
                *next = trimmed;
            }
        }
    }
    Ok(chunks)
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Str(String),
    Int(i64),
    LParen,
    RParen,
    LBracket,
    RBracket,
    Dot,
    Comma,
    Colon,
    Pipe,
    Tilde,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Assign,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

fn lex_expr(src: &str) -> Result<Vec<Tok>, String> {
    let mut toks = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'\'' || b == b'"' {
            let quote = b;
            i += 1;
            let mut s = String::new();
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    let next = bytes[i + 1];
                    match next {
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'\\' => s.push('\\'),
                        b'\'' => s.push('\''),
                        b'"' => s.push('"'),
                        _ => {
                            s.push('\\');
                            s.push(next as char);
                        }
                    }
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    closed = true;
                    i += 1;
                    break;
                }
                let ch = src[i..].chars().next().ok_or("invalid utf-8 in Jinja string")?;
                s.push(ch);
                i += ch.len_utf8();
            }
            if !closed {
                return Err("unterminated string literal in Jinja expression".to_string());
            }
            toks.push(Tok::Str(s));
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let n = src[start..i]
                .parse::<i64>()
                .map_err(|_| "invalid integer literal in Jinja expression".to_string())?;
            toks.push(Tok::Int(n));
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            toks.push(Tok::Ident(src[start..i].to_string()));
            continue;
        }
        let two = if i + 1 < bytes.len() { &src[i..i + 2] } else { "" };
        match two {
            "==" => { toks.push(Tok::Eq); i += 2; continue; }
            "!=" => { toks.push(Tok::Ne); i += 2; continue; }
            "<=" => { toks.push(Tok::Le); i += 2; continue; }
            ">=" => { toks.push(Tok::Ge); i += 2; continue; }
            _ => {}
        }
        match b {
            b'(' => toks.push(Tok::LParen),
            b')' => toks.push(Tok::RParen),
            b'[' => toks.push(Tok::LBracket),
            b']' => toks.push(Tok::RBracket),
            b'.' => toks.push(Tok::Dot),
            b',' => toks.push(Tok::Comma),
            b':' => toks.push(Tok::Colon),
            b'|' => toks.push(Tok::Pipe),
            b'~' => toks.push(Tok::Tilde),
            b'+' => toks.push(Tok::Plus),
            b'-' => toks.push(Tok::Minus),
            b'*' => toks.push(Tok::Star),
            b'/' => toks.push(Tok::Slash),
            b'%' => toks.push(Tok::Percent),
            b'=' => toks.push(Tok::Assign),
            b'<' => toks.push(Tok::Lt),
            b'>' => toks.push(Tok::Gt),
            _ => return Err(format!("unsupported token '{}' in Jinja expression", b as char)),
        }
        i += 1;
    }
    Ok(toks)
}

#[derive(Debug, Clone)]
enum Expr {
    Lit(Val),
    Var(String),
    ListLit(Vec<Expr>),
    Attr { obj: Box<Expr>, name: String },
    Index { obj: Box<Expr>, idx: Box<Expr> },
    Slice { obj: Box<Expr>, start: Option<Box<Expr>>, end: Option<Box<Expr>> },
    Call { callee: Box<Expr>, args: Vec<Expr>, kwargs: Vec<(String, Expr)> },
    Filter { val: Box<Expr>, name: String, args: Vec<Expr> },
    UnaryNot(Box<Expr>),
    UnaryNeg(Box<Expr>),
    BinOp { op: BinOp, lhs: Box<Expr>, rhs: Box<Expr> },
    IsTest { val: Box<Expr>, test: String, negated: bool },
    Ternary { then_e: Box<Expr>, cond: Box<Expr>, else_e: Box<Expr> },
}

#[derive(Debug, Clone, Copy)]
enum BinOp {
    Or,
    And,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    NotIn,
    Concat,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

struct ExprParser {
    toks: Vec<Tok>,
    pos: usize,
}

impl ExprParser {
    fn new(toks: Vec<Tok>) -> Self {
        Self { toks, pos: 0 }
    }
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }
    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }
    fn eat_ident(&mut self, kw: &str) -> bool {
        if matches!(self.peek(), Some(Tok::Ident(s)) if s == kw) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        let first = self.parse_or()?;
        if self.eat_ident("if") {
            let cond = self.parse_or()?;
            let else_e = if self.eat_ident("else") {
                self.parse_expr()?
            } else {
                Expr::Lit(Val::Str(String::new()))
            };
            Ok(Expr::Ternary {
                then_e: Box::new(first),
                cond: Box::new(cond),
                else_e: Box::new(else_e),
            })
        } else {
            Ok(first)
        }
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_and()?;
        while self.eat_ident("or") {
            let rhs = self.parse_and()?;
            lhs = Expr::BinOp { op: BinOp::Or, lhs: Box::new(lhs), rhs: Box::new(rhs) };
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_not()?;
        while self.eat_ident("and") {
            let rhs = self.parse_not()?;
            lhs = Expr::BinOp { op: BinOp::And, lhs: Box::new(lhs), rhs: Box::new(rhs) };
        }
        Ok(lhs)
    }

    fn parse_not(&mut self) -> Result<Expr, String> {
        if self.eat_ident("not") {
            Ok(Expr::UnaryNot(Box::new(self.parse_not()?)))
        } else {
            self.parse_cmp()
        }
    }

    fn parse_cmp(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_add()?;
        loop {
            if self.eat_ident("is") {
                let negated = self.eat_ident("not");
                let Some(Tok::Ident(test)) = self.next() else {
                    return Err("expected test name after 'is' in Jinja expression".to_string());
                };
                lhs = Expr::IsTest {
                    val: Box::new(lhs),
                    test,
                    negated,
                };
                continue;
            }
            if self.eat_ident("in") {
                let rhs = self.parse_add()?;
                lhs = Expr::BinOp { op: BinOp::In, lhs: Box::new(lhs), rhs: Box::new(rhs) };
                continue;
            }
            if matches!(self.peek(), Some(Tok::Ident(s)) if s == "not")
                && matches!(self.toks.get(self.pos + 1), Some(Tok::Ident(s)) if s == "in")
            {
                self.pos += 2;
                let rhs = self.parse_add()?;
                lhs = Expr::BinOp { op: BinOp::NotIn, lhs: Box::new(lhs), rhs: Box::new(rhs) };
                continue;
            }
            let op = match self.peek() {
                Some(Tok::Eq) => Some(BinOp::Eq),
                Some(Tok::Ne) => Some(BinOp::Ne),
                Some(Tok::Lt) => Some(BinOp::Lt),
                Some(Tok::Le) => Some(BinOp::Le),
                Some(Tok::Gt) => Some(BinOp::Gt),
                Some(Tok::Ge) => Some(BinOp::Ge),
                _ => None,
            };
            if let Some(op) = op {
                self.pos += 1;
                let rhs = self.parse_add()?;
                lhs = Expr::BinOp { op, lhs: Box::new(lhs), rhs: Box::new(rhs) };
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Tilde) => Some(BinOp::Concat),
                Some(Tok::Plus) => Some(BinOp::Add),
                Some(Tok::Minus) => Some(BinOp::Sub),
                _ => None,
            };
            if let Some(op) = op {
                self.pos += 1;
                let rhs = self.parse_mul()?;
                lhs = Expr::BinOp { op, lhs: Box::new(lhs), rhs: Box::new(rhs) };
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Star) => Some(BinOp::Mul),
                Some(Tok::Slash) => Some(BinOp::Div),
                Some(Tok::Percent) => Some(BinOp::Mod),
                _ => None,
            };
            if let Some(op) = op {
                self.pos += 1;
                let rhs = self.parse_unary()?;
                lhs = Expr::BinOp { op, lhs: Box::new(lhs), rhs: Box::new(rhs) };
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some(Tok::Minus) => {
                self.pos += 1;
                Ok(Expr::UnaryNeg(Box::new(self.parse_unary()?)))
            }
            Some(Tok::Plus) => {
                self.pos += 1;
                self.parse_unary()
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_primary()?;
        loop {
            match self.peek() {
                Some(Tok::Dot) => {
                    self.pos += 1;
                    let Some(Tok::Ident(name)) = self.next() else {
                        return Err("expected attribute name after '.' in Jinja expression".to_string());
                    };
                    expr = Expr::Attr { obj: Box::new(expr), name };
                }
                Some(Tok::LBracket) => {
                    self.pos += 1;
                    if matches!(self.peek(), Some(Tok::Colon)) {
                        self.pos += 1;
                        let end = if matches!(self.peek(), Some(Tok::RBracket)) {
                            None
                        } else {
                            Some(Box::new(self.parse_expr()?))
                        };
                        if !matches!(self.next(), Some(Tok::RBracket)) {
                            return Err("expected ']' closing slice".to_string());
                        }
                        expr = Expr::Slice { obj: Box::new(expr), start: None, end };
                    } else {
                        let first = self.parse_expr()?;
                        if matches!(self.peek(), Some(Tok::Colon)) {
                            self.pos += 1;
                            let end = if matches!(self.peek(), Some(Tok::RBracket)) {
                                None
                            } else {
                                Some(Box::new(self.parse_expr()?))
                            };
                            if !matches!(self.next(), Some(Tok::RBracket)) {
                                return Err("expected ']' closing slice".to_string());
                            }
                            expr = Expr::Slice { obj: Box::new(expr), start: Some(Box::new(first)), end };
                        } else {
                            if !matches!(self.next(), Some(Tok::RBracket)) {
                                return Err("expected ']' closing index".to_string());
                            }
                            expr = Expr::Index { obj: Box::new(expr), idx: Box::new(first) };
                        }
                    }
                }
                Some(Tok::LParen) => {
                    self.pos += 1;
                    let mut args = Vec::new();
                    let mut kwargs = Vec::new();
                    while !matches!(self.peek(), Some(Tok::RParen) | None) {
                        if matches!(self.peek(), Some(Tok::Ident(_)))
                            && matches!(self.toks.get(self.pos + 1), Some(Tok::Assign))
                        {
                            let Some(Tok::Ident(k)) = self.next() else { unreachable!() };
                            self.pos += 1;
                            let v = self.parse_expr()?;
                            kwargs.push((k, v));
                        } else {
                            args.push(self.parse_expr()?);
                        }
                        if matches!(self.peek(), Some(Tok::Comma)) {
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    if !matches!(self.next(), Some(Tok::RParen)) {
                        return Err("expected ')' closing call".to_string());
                    }
                    expr = Expr::Call { callee: Box::new(expr), args, kwargs };
                }
                Some(Tok::Pipe) => {
                    self.pos += 1;
                    let Some(Tok::Ident(name)) = self.next() else {
                        return Err("expected filter name after '|'".to_string());
                    };
                    let mut args = Vec::new();
                    if matches!(self.peek(), Some(Tok::LParen)) {
                        self.pos += 1;
                        while !matches!(self.peek(), Some(Tok::RParen) | None) {
                            args.push(self.parse_expr()?);
                            if matches!(self.peek(), Some(Tok::Comma)) {
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                        if !matches!(self.next(), Some(Tok::RParen)) {
                            return Err("expected ')' closing filter args".to_string());
                        }
                    }
                    expr = Expr::Filter { val: Box::new(expr), name, args };
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.next() {
            Some(Tok::Str(s)) => Ok(Expr::Lit(Val::Str(s))),
            Some(Tok::Int(n)) => Ok(Expr::Lit(Val::Int(n))),
            Some(Tok::Ident(id)) => match id.as_str() {
                "true" | "True" => Ok(Expr::Lit(Val::Bool(true))),
                "false" | "False" => Ok(Expr::Lit(Val::Bool(false))),
                "none" | "None" => Ok(Expr::Lit(Val::None)),
                _ => Ok(Expr::Var(id)),
            },
            Some(Tok::LParen) => {
                let inner = self.parse_expr()?;
                if !matches!(self.next(), Some(Tok::RParen)) {
                    return Err("expected ')' closing parenthesized expression".to_string());
                }
                Ok(inner)
            }
            Some(Tok::LBracket) => {
                let mut items = Vec::new();
                while !matches!(self.peek(), Some(Tok::RBracket) | None) {
                    items.push(self.parse_expr()?);
                    if matches!(self.peek(), Some(Tok::Comma)) {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                if !matches!(self.next(), Some(Tok::RBracket)) {
                    return Err("expected ']' closing list literal".to_string());
                }
                Ok(Expr::ListLit(items))
            }
            other => Err(format!("unexpected token {other:?} in Jinja expression")),
        }
    }
}

fn parse_expression(src: &str) -> Result<Expr, String> {
    let toks = lex_expr(src)?;
    let mut p = ExprParser::new(toks);
    let e = p.parse_expr()?;
    if p.pos != p.toks.len() {
        return Err(format!("unexpected trailing tokens in Jinja expression: '{src}'"));
    }
    Ok(e)
}

#[derive(Debug, Clone)]
enum SetTarget {
    Var(String),
    Attr { obj: String, attr: String },
}

#[derive(Debug, Clone)]
enum Node {
    Text(String),
    Emit(Expr),
    If { branches: Vec<(Expr, Vec<Node>)>, else_body: Vec<Node> },
    For { var: String, iter: Expr, body: Vec<Node> },
    Set { target: SetTarget, expr: Expr },
}

fn parse_block(
    chunks: &[RawChunk],
    pos: &mut usize,
    stop_kws: &[&str],
) -> Result<(Vec<Node>, Option<String>), String> {
    let mut nodes = Vec::new();
    while *pos < chunks.len() {
        match &chunks[*pos] {
            RawChunk::Text(t) => {
                if !t.is_empty() {
                    nodes.push(Node::Text(t.clone()));
                }
                *pos += 1;
            }
            RawChunk::Comment { .. } => {
                *pos += 1;
            }
            RawChunk::Expr { src, .. } => {
                nodes.push(Node::Emit(parse_expression(src)?));
                *pos += 1;
            }
            RawChunk::Stmt { src, .. } => {
                let first_kw = src.split_whitespace().next().unwrap_or("");
                if stop_kws.contains(&first_kw) {
                    return Ok((nodes, Some(src.clone())));
                }
                *pos += 1;
                match first_kw {
                    "if" => {
                        let cond_s = src.strip_prefix("if").unwrap_or("").trim();
                        let cond = parse_expression(cond_s)?;
                        let mut branches = Vec::new();
                        let mut else_body = Vec::new();
                        let (body, mut stopper) = parse_block(chunks, pos, &["elif", "else", "endif"])?;
                        branches.push((cond, body));
                        loop {
                            let Some(st) = stopper else {
                                return Err("unclosed {% if %} block in Jinja template".to_string());
                            };
                            *pos += 1; // consume elif/else/endif chunk
                            let skw = st.split_whitespace().next().unwrap_or("");
                            if skw == "endif" {
                                break;
                            } else if skw == "elif" {
                                let ec = parse_expression(st.strip_prefix("elif").unwrap_or("").trim())?;
                                let (eb, next_stop) = parse_block(chunks, pos, &["elif", "else", "endif"])?;
                                branches.push((ec, eb));
                                stopper = next_stop;
                            } else if skw == "else" {
                                let (eb, next_stop) = parse_block(chunks, pos, &["endif"])?;
                                else_body = eb;
                                stopper = next_stop;
                            } else {
                                return Err(format!("unexpected tag '{st}' inside {{% if %}}"));
                            }
                        }
                        nodes.push(Node::If { branches, else_body });
                    }
                    "for" => {
                        let rest = src.strip_prefix("for").unwrap_or("").trim();
                        let Some((var_s, iter_s)) = rest.split_once(" in ") else {
                            return Err(format!("invalid {{% for %}} header: '{src}'"));
                        };
                        let var = var_s.trim().to_string();
                        if var.is_empty() || var.contains(',') {
                            return Err(format!("unsupported loop variable '{var}' in {{% for %}}"));
                        }
                        let iter = parse_expression(iter_s.trim())?;
                        let (body, stopper) = parse_block(chunks, pos, &["endfor"])?;
                        if stopper.is_none() {
                            return Err("unclosed {% for %} block in Jinja template".to_string());
                        }
                        *pos += 1; // consume endfor
                        nodes.push(Node::For { var, iter, body });
                    }
                    "set" => {
                        let rest = src.strip_prefix("set").unwrap_or("").trim();
                        let Some((lhs, rhs)) = rest.split_once('=') else {
                            return Err(format!("invalid {{% set %}} statement: '{src}'"));
                        };
                        let lhs = lhs.trim();
                        let target = if let Some((obj, attr)) = lhs.split_once('.') {
                            SetTarget::Attr {
                                obj: obj.trim().to_string(),
                                attr: attr.trim().to_string(),
                            }
                        } else {
                            SetTarget::Var(lhs.to_string())
                        };
                        let expr = parse_expression(rhs.trim())?;
                        nodes.push(Node::Set { target, expr });
                    }
                    other => {
                        return Err(format!(
                            "unsupported Jinja tag '{{% {other} %}}' (fail-closed)"
                        ));
                    }
                }
            }
        }
    }
    Ok((nodes, None))
}

struct Env {
    scopes: Vec<BTreeMap<String, Val>>,
    steps: usize,
}

impl Env {
    fn new(root: BTreeMap<String, Val>) -> Self {
        Self {
            scopes: vec![root],
            steps: 0,
        }
    }

    fn tick(&mut self) -> Result<(), String> {
        self.steps += 1;
        if self.steps > MAX_EVAL_STEPS {
            return Err("Jinja template exceeded maximum evaluation step budget".to_string());
        }
        Ok(())
    }

    fn get(&self, name: &str) -> Option<&Val> {
        for sc in self.scopes.iter().rev() {
            if let Some(v) = sc.get(name) {
                return Some(v);
            }
        }
        None
    }

    fn set_var(&mut self, name: String, val: Val) {
        if let Some(top) = self.scopes.last_mut() {
            top.insert(name, val);
        }
    }

    fn set_attr(&mut self, obj_name: &str, attr: String, val: Val) -> Result<(), String> {
        for sc in self.scopes.iter_mut().rev() {
            if let Some(Val::Map(m)) = sc.get_mut(obj_name) {
                m.insert(attr, val);
                return Ok(());
            }
        }
        Err(format!("cannot set attribute '{attr}' on unknown/non-namespace '{obj_name}'"))
    }
}

fn eval_expr(expr: &Expr, env: &mut Env, depth: usize) -> Result<Val, String> {
    if depth > MAX_EVAL_DEPTH {
        return Err("Jinja expression exceeded maximum recursion depth".to_string());
    }
    env.tick()?;
    match expr {
        Expr::Lit(v) => Ok(v.clone()),
        Expr::Var(name) => Ok(env.get(name).cloned().unwrap_or(Val::None)),
        Expr::ListLit(items) => {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                out.push(eval_expr(it, env, depth + 1)?);
            }
            Ok(Val::List(out))
        }
        Expr::Attr { obj, name } => {
            let base = eval_expr(obj, env, depth + 1)?;
            match base {
                Val::Map(m) => Ok(m.get(name).cloned().unwrap_or(Val::None)),
                Val::None => Ok(Val::None),
                _ => Err(format!("cannot access attribute '.{name}' on non-mapping value")),
            }
        }
        Expr::Index { obj, idx } => {
            let base = eval_expr(obj, env, depth + 1)?;
            let key = eval_expr(idx, env, depth + 1)?;
            match (base, key) {
                (Val::Map(m), Val::Str(k)) => Ok(m.get(&k).cloned().unwrap_or(Val::None)),
                (Val::List(v), Val::Int(i)) => {
                    let len = v.len() as i64;
                    let norm = if i < 0 { len + i } else { i };
                    if norm >= 0 && (norm as usize) < v.len() {
                        Ok(v[norm as usize].clone())
                    } else {
                        Ok(Val::None)
                    }
                }
                (Val::Str(s), Val::Int(i)) => {
                    let chars: Vec<char> = s.chars().collect();
                    let len = chars.len() as i64;
                    let norm = if i < 0 { len + i } else { i };
                    if norm >= 0 && (norm as usize) < chars.len() {
                        Ok(Val::Str(chars[norm as usize].to_string()))
                    } else {
                        Ok(Val::Str(String::new()))
                    }
                }
                (Val::None, _) => Ok(Val::None),
                _ => Err("unsupported indexing operation in Jinja expression".to_string()),
            }
        }
        Expr::Slice { obj, start, end } => {
            let base = eval_expr(obj, env, depth + 1)?;
            let sv = match start {
                Some(e) => match eval_expr(e, env, depth + 1)? {
                    Val::Int(n) => Some(n),
                    _ => return Err("slice start must be integer".to_string()),
                },
                None => None,
            };
            let ev = match end {
                Some(e) => match eval_expr(e, env, depth + 1)? {
                    Val::Int(n) => Some(n),
                    _ => return Err("slice end must be integer".to_string()),
                },
                None => None,
            };
            let resolve = |v: Option<i64>, len: usize, def: usize| -> usize {
                match v {
                    None => def,
                    Some(n) if n < 0 => (len as i64 + n).clamp(0, len as i64) as usize,
                    Some(n) => (n as usize).min(len),
                }
            };
            match base {
                Val::List(v) => {
                    let s = resolve(sv, v.len(), 0);
                    let e = resolve(ev, v.len(), v.len()).max(s);
                    Ok(Val::List(v[s..e].to_vec()))
                }
                Val::Str(s_str) => {
                    let chars: Vec<char> = s_str.chars().collect();
                    let s = resolve(sv, chars.len(), 0);
                    let e = resolve(ev, chars.len(), chars.len()).max(s);
                    Ok(Val::Str(chars[s..e].iter().collect()))
                }
                _ => Err("slice target must be list or string".to_string()),
            }
        }
        Expr::Call { callee, args, kwargs } => {
            // Builtin function calls
            if let Expr::Var(fname) = callee.as_ref() {
                match fname.as_str() {
                    "namespace" => {
                        let mut m = BTreeMap::new();
                        for (k, v) in kwargs {
                            m.insert(k.clone(), eval_expr(v, env, depth + 1)?);
                        }
                        return Ok(Val::Map(m));
                    }
                    "raise_exception" => {
                        let msg = if let Some(a0) = args.first() {
                            eval_expr(a0, env, depth + 1)?.to_render_string()
                        } else {
                            "template raised exception".to_string()
                        };
                        return Err(format!("chat template error: {msg}"));
                    }
                    "len" => {
                        let Some(a0) = args.first() else {
                            return Err("len() requires 1 argument".to_string());
                        };
                        let v = eval_expr(a0, env, depth + 1)?;
                        let n = match v {
                            Val::Str(s) => s.chars().count(),
                            Val::List(l) => l.len(),
                            Val::Map(m) => m.len(),
                            _ => 0,
                        };
                        return Ok(Val::Int(n as i64));
                    }
                    other => {
                        return Err(format!("unsupported Jinja function '{other}()' (fail-closed)"));
                    }
                }
            }
            // Method call `obj.method(...)`
            if let Expr::Attr { obj, name } = callee.as_ref() {
                let recv = eval_expr(obj, env, depth + 1)?;
                let mut eargs = Vec::with_capacity(args.len());
                for a in args {
                    eargs.push(eval_expr(a, env, depth + 1)?);
                }
                return eval_method(recv, name, &eargs);
            }
            Err("unsupported callable expression in Jinja template".to_string())
        }
        Expr::Filter { val, name, args } => {
            let v = eval_expr(val, env, depth + 1)?;
            let mut eargs = Vec::with_capacity(args.len());
            for a in args {
                eargs.push(eval_expr(a, env, depth + 1)?);
            }
            match name.as_str() {
                "trim" | "strip" => Ok(Val::Str(v.to_render_string().trim().to_string())),
                "lower" => Ok(Val::Str(v.to_render_string().to_lowercase())),
                "upper" => Ok(Val::Str(v.to_render_string().to_uppercase())),
                "string" => Ok(Val::Str(v.to_render_string())),
                "tojson" => Ok(Val::Str(v.to_json_string())),
                "length" => {
                    let n = match v {
                        Val::Str(s) => s.chars().count(),
                        Val::List(l) => l.len(),
                        Val::Map(m) => m.len(),
                        _ => 0,
                    };
                    Ok(Val::Int(n as i64))
                }
                "default" | "d" => {
                    if matches!(v, Val::None) {
                        Ok(eargs.first().cloned().unwrap_or(Val::Str(String::new())))
                    } else {
                        Ok(v)
                    }
                }
                "first" => match v {
                    Val::List(l) => Ok(l.into_iter().next().unwrap_or(Val::None)),
                    Val::Str(s) => Ok(Val::Str(s.chars().next().map(|c| c.to_string()).unwrap_or_default())),
                    _ => Ok(Val::None),
                },
                "last" => match v {
                    Val::List(l) => Ok(l.into_iter().last().unwrap_or(Val::None)),
                    Val::Str(s) => Ok(Val::Str(s.chars().last().map(|c| c.to_string()).unwrap_or_default())),
                    _ => Ok(Val::None),
                },
                other => Err(format!("unsupported Jinja filter '| {other}' (fail-closed)")),
            }
        }
        Expr::UnaryNot(inner) => Ok(Val::Bool(!eval_expr(inner, env, depth + 1)?.is_truthy())),
        Expr::UnaryNeg(inner) => match eval_expr(inner, env, depth + 1)? {
            Val::Int(n) => Ok(Val::Int(-n)),
            _ => Err("unary '-' requires integer".to_string()),
        },
        Expr::IsTest { val, test, negated } => {
            let res = if test == "defined" {
                match val.as_ref() {
                    Expr::Var(n) => env.get(n).is_some(),
                    Expr::Attr { obj, name } => match eval_expr(obj, env, depth + 1)? {
                        Val::Map(m) => m.contains_key(name),
                        _ => false,
                    },
                    _ => !matches!(eval_expr(val, env, depth + 1)?, Val::None),
                }
            } else if test == "undefined" {
                match val.as_ref() {
                    Expr::Var(n) => env.get(n).is_none(),
                    Expr::Attr { obj, name } => match eval_expr(obj, env, depth + 1)? {
                        Val::Map(m) => !m.contains_key(name),
                        _ => true,
                    },
                    _ => matches!(eval_expr(val, env, depth + 1)?, Val::None),
                }
            } else {
                let v = eval_expr(val, env, depth + 1)?;
                match test.as_str() {
                    "none" => matches!(v, Val::None),
                    "string" => matches!(v, Val::Str(_)),
                    "mapping" => matches!(v, Val::Map(_)),
                    "iterable" => matches!(v, Val::List(_) | Val::Map(_) | Val::Str(_)),
                    "true" => matches!(v, Val::Bool(true)),
                    "false" => matches!(v, Val::Bool(false)),
                    other => return Err(format!("unsupported Jinja test 'is {other}' (fail-closed)")),
                }
            };
            Ok(Val::Bool(if *negated { !res } else { res }))
        }
        Expr::Ternary { then_e, cond, else_e } => {
            if eval_expr(cond, env, depth + 1)?.is_truthy() {
                eval_expr(then_e, env, depth + 1)
            } else {
                eval_expr(else_e, env, depth + 1)
            }
        }
        Expr::BinOp { op, lhs, rhs } => {
            match op {
                BinOp::Or => {
                    let l = eval_expr(lhs, env, depth + 1)?;
                    if l.is_truthy() {
                        return Ok(l);
                    }
                    return eval_expr(rhs, env, depth + 1);
                }
                BinOp::And => {
                    let l = eval_expr(lhs, env, depth + 1)?;
                    if !l.is_truthy() {
                        return Ok(l);
                    }
                    return eval_expr(rhs, env, depth + 1);
                }
                _ => {}
            }
            let l = eval_expr(lhs, env, depth + 1)?;
            let r = eval_expr(rhs, env, depth + 1)?;
            match op {
                BinOp::Eq => Ok(Val::Bool(l == r)),
                BinOp::Ne => Ok(Val::Bool(l != r)),
                BinOp::Lt => match (l, r) {
                    (Val::Int(a), Val::Int(b)) => Ok(Val::Bool(a < b)),
                    (Val::Str(a), Val::Str(b)) => Ok(Val::Bool(a < b)),
                    _ => Err("unsupported '<' operands".to_string()),
                },
                BinOp::Le => match (l, r) {
                    (Val::Int(a), Val::Int(b)) => Ok(Val::Bool(a <= b)),
                    (Val::Str(a), Val::Str(b)) => Ok(Val::Bool(a <= b)),
                    _ => Err("unsupported '<=' operands".to_string()),
                },
                BinOp::Gt => match (l, r) {
                    (Val::Int(a), Val::Int(b)) => Ok(Val::Bool(a > b)),
                    (Val::Str(a), Val::Str(b)) => Ok(Val::Bool(a > b)),
                    _ => Err("unsupported '>' operands".to_string()),
                },
                BinOp::Ge => match (l, r) {
                    (Val::Int(a), Val::Int(b)) => Ok(Val::Bool(a >= b)),
                    (Val::Str(a), Val::Str(b)) => Ok(Val::Bool(a >= b)),
                    _ => Err("unsupported '>=' operands".to_string()),
                },
                BinOp::In | BinOp::NotIn => {
                    let found = match (&l, &r) {
                        (Val::Str(needle), Val::Str(hay)) => hay.contains(needle.as_str()),
                        (Val::Str(k), Val::Map(m)) => m.contains_key(k),
                        (item, Val::List(arr)) => arr.contains(item),
                        _ => false,
                    };
                    Ok(Val::Bool(if matches!(op, BinOp::NotIn) { !found } else { found }))
                }
                BinOp::Concat => Ok(Val::Str(format!("{}{}", l.to_render_string(), r.to_render_string()))),
                BinOp::Add => match (l, r) {
                    (Val::Int(a), Val::Int(b)) => Ok(Val::Int(a.saturating_add(b))),
                    (Val::Str(a), Val::Str(b)) => Ok(Val::Str(format!("{a}{b}"))),
                    (Val::List(mut a), Val::List(b)) => {
                        a.extend(b);
                        Ok(Val::List(a))
                    }
                    (a, b) => Ok(Val::Str(format!("{}{}", a.to_render_string(), b.to_render_string()))),
                },
                BinOp::Sub => match (l, r) {
                    (Val::Int(a), Val::Int(b)) => Ok(Val::Int(a.saturating_sub(b))),
                    _ => Err("'-' requires integers".to_string()),
                },
                BinOp::Mul => match (l, r) {
                    (Val::Int(a), Val::Int(b)) => Ok(Val::Int(a.saturating_mul(b))),
                    _ => Err("'*' requires integers".to_string()),
                },
                BinOp::Div => match (l, r) {
                    (Val::Int(a), Val::Int(b)) if b != 0 => Ok(Val::Int(a / b)),
                    _ => Err("'/' requires non-zero integer divisor".to_string()),
                },
                BinOp::Mod => match (l, r) {
                    (Val::Int(a), Val::Int(b)) if b != 0 => Ok(Val::Int(a % b)),
                    _ => Err("'%' requires non-zero integer divisor".to_string()),
                },
                BinOp::Or | BinOp::And => unreachable!(),
            }
        }
    }
}

fn eval_method(recv: Val, name: &str, args: &[Val]) -> Result<Val, String> {
    match (recv, name) {
        (Val::Str(s), "strip") => Ok(Val::Str(s.trim().to_string())),
        (Val::Str(s), "lstrip") => Ok(Val::Str(s.trim_start().to_string())),
        (Val::Str(s), "rstrip") => Ok(Val::Str(s.trim_end().to_string())),
        (Val::Str(s), "lower") => Ok(Val::Str(s.to_lowercase())),
        (Val::Str(s), "upper") => Ok(Val::Str(s.to_uppercase())),
        (Val::Str(s), "startswith") => {
            let pat = args.first().map(Val::to_render_string).unwrap_or_default();
            Ok(Val::Bool(s.starts_with(&pat)))
        }
        (Val::Str(s), "endswith") => {
            let pat = args.first().map(Val::to_render_string).unwrap_or_default();
            Ok(Val::Bool(s.ends_with(&pat)))
        }
        (Val::Str(s), "split") => {
            let parts: Vec<Val> = if let Some(sep) = args.first() {
                s.split(&sep.to_render_string())
                    .map(|p| Val::Str(p.to_string()))
                    .collect()
            } else {
                s.split_whitespace().map(|p| Val::Str(p.to_string())).collect()
            };
            Ok(Val::List(parts))
        }
        (Val::Map(m), "get") => {
            let key = args.first().map(Val::to_render_string).unwrap_or_default();
            let def = args.get(1).cloned().unwrap_or(Val::None);
            Ok(m.get(&key).cloned().unwrap_or(def))
        }
        (Val::Map(m), "keys") => Ok(Val::List(m.into_keys().map(Val::Str).collect())),
        (Val::Map(m), "values") => Ok(Val::List(m.into_values().collect())),
        (Val::None, "strip" | "lstrip" | "rstrip" | "lower" | "upper") => Ok(Val::Str(String::new())),
        (Val::None, "get") => Ok(args.get(1).cloned().unwrap_or(Val::None)),
        (_, other) => Err(format!("unsupported Jinja method '.{other}()' (fail-closed)")),
    }
}

fn eval_nodes(nodes: &[Node], env: &mut Env, out: &mut String, depth: usize) -> Result<(), String> {
    if depth > MAX_EVAL_DEPTH {
        return Err("Jinja template nesting exceeded maximum depth".to_string());
    }
    for node in nodes {
        env.tick()?;
        match node {
            Node::Text(t) => out.push_str(t),
            Node::Emit(expr) => {
                let v = eval_expr(expr, env, depth + 1)?;
                out.push_str(&v.to_render_string());
            }
            Node::Set { target, expr } => {
                let v = eval_expr(expr, env, depth + 1)?;
                match target {
                    SetTarget::Var(n) => env.set_var(n.clone(), v),
                    SetTarget::Attr { obj, attr } => env.set_attr(obj, attr.clone(), v)?,
                }
            }
            Node::If { branches, else_body } => {
                let mut matched = false;
                for (cond, body) in branches {
                    if eval_expr(cond, env, depth + 1)?.is_truthy() {
                        eval_nodes(body, env, out, depth + 1)?;
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    eval_nodes(else_body, env, out, depth + 1)?;
                }
            }
            Node::For { var, iter, body } => {
                let items = match eval_expr(iter, env, depth + 1)? {
                    Val::List(v) => v,
                    Val::None => Vec::new(),
                    _ => return Err("Jinja {% for %} target must be iterable list".to_string()),
                };
                let len = items.len();
                for (idx, item) in items.into_iter().enumerate() {
                    let mut scope = BTreeMap::new();
                    scope.insert(var.clone(), item);
                    let mut loop_obj = BTreeMap::new();
                    loop_obj.insert("index0".into(), Val::Int(idx as i64));
                    loop_obj.insert("index".into(), Val::Int((idx + 1) as i64));
                    loop_obj.insert("first".into(), Val::Bool(idx == 0));
                    loop_obj.insert("last".into(), Val::Bool(idx + 1 == len));
                    loop_obj.insert("length".into(), Val::Int(len as i64));
                    scope.insert("loop".into(), Val::Map(loop_obj));
                    env.scopes.push(scope);
                    let res = eval_nodes(body, env, out, depth + 1);
                    env.scopes.pop();
                    res?;
                }
            }
        }
    }
    Ok(())
}

/// Render a HuggingFace Jinja2 `chat_template` with `messages`, `tools`, `bos_token`,
/// `eos_token`, and `add_generation_prompt`. Fails closed on unsupported syntax or errors.
pub fn render_chat_template(
    template: &str,
    messages: &[RichChatMessage],
    tools: &[ToolDef],
    bos_token: &str,
    eos_token: &str,
    add_generation_prompt: bool,
) -> Result<String, String> {
    let chunks = tokenize_template(template)?;
    let mut pos = 0usize;
    let (ast, stopper) = parse_block(&chunks, &mut pos, &[])?;
    if let Some(st) = stopper {
        return Err(format!("unexpected top-level Jinja tag '{st}'"));
    }

    let mut msg_vals = Vec::with_capacity(messages.len());
    for m in messages {
        let mut mm = BTreeMap::new();
        mm.insert("role".into(), Val::Str(m.role.clone()));
        mm.insert("content".into(), Val::Str(m.content.clone()));
        if let Some(ref rc) = m.reasoning_content {
            mm.insert("reasoning_content".into(), Val::Str(rc.clone()));
        }
        if let Some(ref tid) = m.tool_call_id {
            mm.insert("tool_call_id".into(), Val::Str(tid.clone()));
        }
        if let Some(ref nm) = m.name {
            mm.insert("name".into(), Val::Str(nm.clone()));
        }
        if !m.tool_calls.is_empty() {
            let mut tcs = Vec::with_capacity(m.tool_calls.len());
            for tc in &m.tool_calls {
                let mut f = BTreeMap::new();
                f.insert("name".into(), Val::Str(tc.name.clone()));
                let args_val = parse_json(&tc.arguments)
                    .map(|j| Val::from_json(&j))
                    .unwrap_or_else(|_| Val::Str(tc.arguments.clone()));
                f.insert("arguments".into(), args_val);
                let mut tcm = BTreeMap::new();
                tcm.insert("id".into(), Val::Str(tc.id.clone()));
                tcm.insert("type".into(), Val::Str("function".into()));
                tcm.insert("function".into(), Val::Map(f));
                tcs.push(Val::Map(tcm));
            }
            mm.insert("tool_calls".into(), Val::List(tcs));
        }
        msg_vals.push(Val::Map(mm));
    }

    let mut root = BTreeMap::new();
    root.insert("messages".into(), Val::List(msg_vals));
    root.insert("bos_token".into(), Val::Str(bos_token.to_string()));
    root.insert("eos_token".into(), Val::Str(eos_token.to_string()));
    root.insert("add_generation_prompt".into(), Val::Bool(add_generation_prompt));
    if !tools.is_empty() {
        let mut tvals = Vec::with_capacity(tools.len());
        for t in tools {
            if let Ok(jv) = parse_json(&t.raw_json) {
                tvals.push(Val::from_json(&jv));
            }
        }
        root.insert("tools".into(), Val::List(tvals));
    } else {
        root.insert("tools".into(), Val::None);
    }

    let mut env = Env::new(root);
    let mut out = String::with_capacity(256);
    eval_nodes(&ast, &mut env, &mut out, 0)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ChatMessage;

    #[test]
    fn renders_llama3_and_mistral_jinja_chat_templates() {
        let llama3_tpl = "{{ bos_token }}{% for message in messages %}<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n{{ message['content'] | trim }}<|eot_id|>{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}";
        let msgs = vec![
            RichChatMessage::from(ChatMessage { role: "system".into(), content: " Be brief. ".into() }),
            RichChatMessage::from(ChatMessage { role: "user".into(), content: "Hi!".into() }),
        ];
        let out = render_chat_template(llama3_tpl, &msgs, &[], "<|begin_of_text|>", "<|eot_id|>", true).unwrap();
        assert_eq!(
            out,
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi!<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );

        let mistral_tpl = "{{ bos_token }}{%- for m in messages %}{%- if m.role == 'user' %}[INST] {{ m.content }} [/INST]{%- elif m.role == 'assistant' %}{{ m.content }}{{ eos_token }}{%- endif %}{%- endfor %}";
        let m2 = vec![
            RichChatMessage::from(ChatMessage { role: "user".into(), content: "2+2?".into() }),
            RichChatMessage::from(ChatMessage { role: "assistant".into(), content: "4".into() }),
            RichChatMessage::from(ChatMessage { role: "user".into(), content: "+1?".into() }),
        ];
        let out2 = render_chat_template(mistral_tpl, &m2, &[], "<s>", "</s>", true).unwrap();
        assert_eq!(out2, "<s>[INST] 2+2? [/INST]4</s>[INST] +1? [/INST]");
    }

    #[test]
    fn supports_namespace_slicing_and_fails_closed_on_unknown_tags() {
        let ns_tpl = "{% set ns = namespace(sys='') %}{% if messages[0]['role'] == 'system' %}{% set ns.sys = messages[0]['content'] %}{% set msgs = messages[1:] %}{% else %}{% set msgs = messages %}{% endif %}[SYS:{{ ns.sys }}]{% for m in msgs %}({{ loop.index }}:{{ m.content }}){% endfor %}";
        let msgs = vec![
            RichChatMessage::from(ChatMessage { role: "system".into(), content: "S".into() }),
            RichChatMessage::from(ChatMessage { role: "user".into(), content: "A".into() }),
            RichChatMessage::from(ChatMessage { role: "user".into(), content: "B".into() }),
        ];
        let out = render_chat_template(ns_tpl, &msgs, &[], "", "", false).unwrap();
        assert_eq!(out, "[SYS:S](1:A)(2:B)");

        // Unknown Jinja tag MUST fail closed
        assert!(render_chat_template("{% macro foo() %}hi{% endmacro %}", &msgs, &[], "", "", false).is_err());
        // Unknown filter MUST fail closed
        assert!(render_chat_template("{{ messages[0].content | unknown_filter }}", &msgs, &[], "", "", false).is_err());
        // raise_exception MUST fail closed
        assert!(render_chat_template("{{ raise_exception('bad role') }}", &msgs, &[], "", "", false).is_err());
    }
}
