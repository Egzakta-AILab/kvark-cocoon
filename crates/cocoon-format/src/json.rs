//! Zero-dependency RFC 8259 JSON parser & serializer for HuggingFace configs,
//! `tokenizer.json`, `model.safetensors.index.json`, and OpenAI HTTP APIs.

use crate::FormatError;
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn as_obj(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(m) => Some(m),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Number(n) if *n >= 0.0 => Some(*n as u64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_obj()?.get(key)
    }

    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(true) => out.push_str("true"),
            Self::Bool(false) => out.push_str("false"),
            Self::Number(n) => {
                if n.is_finite() {
                    if n.fract() == 0.0 && *n >= (i64::MIN as f64) && *n <= (i64::MAX as f64) {
                        out.push_str(&format!("{}", *n as i64));
                    } else {
                        out.push_str(&format!("{n}"));
                    }
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => out.push_str(&escape_json_str(s)),
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&escape_json_str(k));
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

/// Maximum JSON nesting depth to prevent stack-overflow DoS on untrusted HTTP input.
pub const MAX_JSON_DEPTH: usize = 128;

pub fn parse_json(input: &str) -> Result<JsonValue, FormatError> {
    let mut p = Parser {
        b: input.as_bytes(),
        i: 0,
        depth: 0,
    };
    let val = p.parse_value()?;
    p.skip_ws();
    if p.i != p.b.len() {
        return Err(FormatError::InvalidHeader);
    }
    Ok(val)
}

pub fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue, FormatError> {
        self.skip_ws();
        match self.peek().ok_or(FormatError::InvalidHeader)? {
            b'"' => Ok(JsonValue::String(self.parse_string()?)),
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b't' => self.expect_lit(b"true", JsonValue::Bool(true)),
            b'f' => self.expect_lit(b"false", JsonValue::Bool(false)),
            b'n' => self.expect_lit(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(FormatError::InvalidHeader),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, FormatError> {
        if self.b[self.i..].starts_with(lit) {
            self.i += lit.len();
            Ok(val)
        } else {
            Err(FormatError::InvalidHeader)
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, FormatError> {
        if self.i + 4 > self.b.len() {
            return Err(FormatError::InvalidHeader);
        }
        let s = std::str::from_utf8(&self.b[self.i..self.i + 4])
            .map_err(|_| FormatError::InvalidHeader)?;
        self.i += 4;
        u16::from_str_radix(s, 16).map_err(|_| FormatError::InvalidHeader)
    }

    fn parse_string(&mut self) -> Result<String, FormatError> {
        if self.peek() != Some(b'"') {
            return Err(FormatError::InvalidHeader);
        }
        self.i += 1;
        let start = self.i;
        let b = self.b;
        while self.i < b.len() {
            let byte = b[self.i];
            if byte == b'"' {
                let s = std::str::from_utf8(&b[start..self.i])
                    .map_err(|_| FormatError::InvalidHeader)?
                    .to_owned();
                self.i += 1;
                return Ok(s);
            }
            if byte == b'\\' {
                break;
            }
            self.i += 1;
        }
        if self.i >= b.len() {
            return Err(FormatError::InvalidHeader);
        }
        let mut out = Vec::with_capacity((self.i - start) + 32);
        out.extend_from_slice(&b[start..self.i]);
        while self.i < b.len() {
            let chunk_start = self.i;
            while self.i < b.len() {
                let byte = b[self.i];
                if byte == b'"' || byte == b'\\' {
                    break;
                }
                self.i += 1;
            }
            if self.i > chunk_start {
                out.extend_from_slice(&b[chunk_start..self.i]);
            }
            if self.i >= b.len() {
                return Err(FormatError::InvalidHeader);
            }
            let byte = b[self.i];
            self.i += 1;
            if byte == b'"' {
                return String::from_utf8(out).map_err(|_| FormatError::InvalidHeader);
            }
            if byte == b'\\' {
                if self.i >= b.len() {
                    return Err(FormatError::InvalidHeader);
                }
                let esc = b[self.i];
                self.i += 1;
                match esc {
                    b'"' => out.push(b'"'),
                    b'\\' => out.push(b'\\'),
                    b'/' => out.push(b'/'),
                    b'b' => out.push(0x08),
                    b'f' => out.push(0x0C),
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        let ch = if (0xD800..=0xDBFF).contains(&code) {
                            // UTF-16 surrogate pair
                            if self.i + 2 > b.len()
                                || b[self.i] != b'\\'
                                || b[self.i + 1] != b'u'
                            {
                                return Err(FormatError::InvalidHeader);
                            }
                            self.i += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(FormatError::InvalidHeader);
                            }
                            let cp = 0x10000
                                + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            char::from_u32(cp).ok_or(FormatError::InvalidHeader)?
                        } else {
                            char::from_u32(code as u32).ok_or(FormatError::InvalidHeader)?
                        };
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                    _ => return Err(FormatError::InvalidHeader),
                }
            }
        }
        Err(FormatError::InvalidHeader)
    }

    fn parse_number(&mut self) -> Result<JsonValue, FormatError> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            self.i += 1;
        }
        if self.peek() == Some(b'.') {
            self.i += 1;
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.i += 1;
            }
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.i])
            .map_err(|_| FormatError::InvalidHeader)?;
        let n = s.parse::<f64>().map_err(|_| FormatError::InvalidHeader)?;
        Ok(JsonValue::Number(n))
    }

    fn parse_array(&mut self) -> Result<JsonValue, FormatError> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(FormatError::InvalidHeader);
        }
        self.depth += 1;
        self.i += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(FormatError::InvalidHeader),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, FormatError> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(FormatError::InvalidHeader);
        }
        self.depth += 1;
        self.i += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let k = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(FormatError::InvalidHeader);
            }
            self.i += 1;
            let v = self.parse_value()?;
            map.insert(k, v);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(FormatError::InvalidHeader),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_rejects_deeply_nested_dos_payload() {
        let deep_arr = format!("{}{}", "[".repeat(20_000), "]".repeat(20_000));
        assert!(parse_json(&deep_arr).is_err());

        let mut deep_obj = String::new();
        for _ in 0..200 {
            deep_obj.push_str(r#"{"a":"#);
        }
        deep_obj.push('1');
        for _ in 0..200 {
            deep_obj.push('}');
        }
        assert!(parse_json(&deep_obj).is_err());

        // Depth just under limit must still succeed
        let ok_arr = format!("{}{}", "[".repeat(64), "]".repeat(64));
        assert!(parse_json(&ok_arr).is_ok());
    }

    #[test]
    fn json_handles_unicode_escapes_and_nested_objects() {
        let src = r#"{"tok": "\u0120hello", "eps": 1e-5, "ok": true, "arr": [1, -2.5, null]}"#;
        let v = parse_json(src).unwrap();
        assert_eq!(v.get("tok").unwrap().as_str(), Some("Ġhello"));
        assert!((v.get("eps").unwrap().as_f64().unwrap() - 1e-5).abs() < 1e-12);
        assert_eq!(v.get("ok").unwrap().as_bool(), Some(true));
        assert_eq!(v.get("arr").unwrap().as_arr().unwrap().len(), 3);
    }

    #[test]
    fn w5_fuzz_json_parser_std_only_zero_panics() {
        let mut st = 0x5150_1504_1234_5678u64;
        let mut next = || -> u64 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st
        };
        let alphabet = b"{\"a\":1,-2.5e+9,[null,true,false],\\u0041\\uD83D\\uDE80 \t\r\n}";
        let seeds = [
            "", "{", "}", "[", "]", "\"", "\"\\", "\"\\u12\"", "\"\\uD800\"",
            "\"\\uD800\\u0041\"", "{\"a\":}", "[1,]", "1e999999", "-.5", "00",
            "truee", "fals", "nul", "{\"a\":\"b\",\"c\":[1,2,{",
        ];
        for s in seeds {
            let _ = parse_json(s);
        }
        for _ in 0..2000 {
            let len = (next() % 192) as usize;
            let mut buf = String::with_capacity(len);
            for _ in 0..len {
                let b = alphabet[(next() as usize) % alphabet.len()];
                buf.push(b as char);
            }
            let _ = parse_json(&buf);
        }
    }
}
