//! Pure-std build script computing `engine_build_id` (Work Order #2, A2).
//!
//! `engine_build_id = sha256(git_commit || "|" || dirty_flag || "|" || source_tree_sha256)`
//!
//! Emits compile-time environment variables:
//! - `COCOON_GIT_COMMIT`: 40-char git HEAD commit hash or `"unknown"`
//! - `COCOON_GIT_DIRTY`: `"false"` if clean git tree, `"true"` if dirty or git unavailable
//! - `COCOON_SOURCE_TREE_SHA256`: deterministic SHA-256 over Cargo.toml, Cargo.lock, and crates/**/*.rs (LF-normalized)
//! - `COCOON_ENGINE_BUILD_ID`: 64-hex SHA-256 build identity binding commit, dirty state, and Rust source tree

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[..64]);
            self.compress(&blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let blk = self.buf;
            self.compress(&blk);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&bits.to_be_bytes());
        let blk = self.buf;
        self.compress(&blk);
        let mut out = String::with_capacity(64);
        for word in self.h {
            use std::fmt::Write;
            let _ = write!(&mut out, "{word:08x}");
        }
        out
    }
}

fn collect_source_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let name = entry.file_name();
        let name_s = name.to_string_lossy();
        if p.is_dir() {
            if matches!(name_s.as_ref(), "target" | ".git" | "node_modules") {
                continue;
            }
            collect_source_files(root, &p, out);
        } else if p.is_file() {
            let keep = name_s == "Cargo.toml"
                || name_s == "Cargo.lock"
                || p.extension().and_then(|e| e.to_str()) == Some("rs");
            if keep {
                if let Ok(rel) = p.strip_prefix(root) {
                    let rel_posix = rel.to_string_lossy().replace('\\', "/");
                    out.push((rel_posix, p));
                }
            }
        }
    }
}

fn normalize_lf(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let ws_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| manifest_dir.clone());

    // Track git state changes so engine_build_id refreshes on commit/branch/index changes
    let git_dir = ws_root.join(".git");
    if git_dir.is_dir() {
        let head = git_dir.join("HEAD");
        if head.exists() {
            println!("cargo:rerun-if-changed={}", head.display());
            if let Ok(head_txt) = fs::read_to_string(&head) {
                if let Some(ref_path) = head_txt.trim().strip_prefix("ref: ") {
                    let full_ref = git_dir.join(ref_path.trim());
                    if full_ref.exists() {
                        println!("cargo:rerun-if-changed={}", full_ref.display());
                    }
                }
            }
        }
        let idx = git_dir.join("index");
        if idx.exists() {
            println!("cargo:rerun-if-changed={}", idx.display());
        }
    }
    println!("cargo:rerun-if-env-changed=COCOON_GIT_COMMIT_OVERRIDE");

    let git_commit = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(&ws_root)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .unwrap_or_else(|| "unknown".to_string());

    let git_dirty = if git_commit == "unknown" {
        true
    } else {
        match Command::new("git")
            .args(["status", "--porcelain", "--untracked-files=normal"])
            .current_dir(&ws_root)
            .output()
        {
            Ok(o) if o.status.success() => !String::from_utf8_lossy(&o.stdout).trim().is_empty(),
            _ => true,
        }
    };

    // Deterministic source_tree_sha256 over root Cargo.{toml,lock} + crates/**/*.{rs,Cargo.toml}
    let mut files = Vec::new();
    for top in ["Cargo.toml", "Cargo.lock"] {
        let p = ws_root.join(top);
        if p.is_file() {
            files.push((top.to_string(), p));
        }
    }
    let crates_dir = ws_root.join("crates");
    if crates_dir.is_dir() {
        collect_source_files(&ws_root, &crates_dir, &mut files);
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut tree_hasher = Sha256::new();
    for (rel, path) in &files {
        println!("cargo:rerun-if-changed={}", path.display());
        let raw = fs::read(path).unwrap_or_default();
        let norm = normalize_lf(&raw);
        tree_hasher.update(rel.as_bytes());
        tree_hasher.update(&[0u8]);
        tree_hasher.update(norm.len().to_string().as_bytes());
        tree_hasher.update(&[0u8]);
        tree_hasher.update(&norm);
        tree_hasher.update(b"\n");
    }
    let source_tree_sha256 = tree_hasher.finalize_hex();

    let dirty_str = if git_dirty { "true" } else { "false" };
    let mut build_hasher = Sha256::new();
    build_hasher.update(git_commit.as_bytes());
    build_hasher.update(b"|");
    build_hasher.update(dirty_str.as_bytes());
    build_hasher.update(b"|");
    build_hasher.update(source_tree_sha256.as_bytes());
    let engine_build_id = build_hasher.finalize_hex();

    println!("cargo:rustc-env=COCOON_GIT_COMMIT={git_commit}");
    println!("cargo:rustc-env=COCOON_GIT_DIRTY={dirty_str}");
    println!("cargo:rustc-env=COCOON_SOURCE_TREE_SHA256={source_tree_sha256}");
    println!("cargo:rustc-env=COCOON_ENGINE_BUILD_ID={engine_build_id}");
}
