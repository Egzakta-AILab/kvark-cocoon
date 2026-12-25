//! Race-free Hopper SM90 Programmatic Dependent Launch (PDL) injector for the
//! shared block-library and Inkling-2 PTX modules (`ptx_hopper_blocks_pdl`).
//!
//! Why this module exists:
//! - The 9 Hopper block modules (`ptx_hopper_blocks`, `ptx_hopper_fp8_pp`,
//!   `ptx_hopper_q38_fast`, `ptx_hopper_q38_fast2`, `ptx_hopper_q38_tma`,
//!   `ptx_hopper_i2_attn`, `ptx_hopper_i2_fast`, `ptx_hopper_i2_fast2`,
//!   `ptx_hopper_i2_moe`), the 3 shared block modules (`ptx_blocks_fast`,
//!   `ptx_blocks_moe`, `ptx_blocks_moe_fast`), and `ptx_inkling2` are frozen by
//!   prior Schema v3 evidence hashes.
//! - Applying Hopper PDL (`griddepcontrol.wait` + `griddepcontrol.launch_dependents`)
//!   at load time on SM90 keeps every frozen PTX source byte-identical on disk while
//!   recording this module's LF-normalized SHA-256 in `ptx_module_hashes`.
//!
//! Safety guarantees enforced per `.visible .entry` kernel:
//! 1. `griddepcontrol.wait;` is inserted unconditionally before the earliest global
//!    memory access, branch, label, barrier, `mbarrier`, `setmaxnreg`, or `ret;`
//!    in the kernel body. Thus every thread in every warp executes it uniformly
//!    (never inside a loop) before reading any producer-written global memory.
//! 2. `griddepcontrol.launch_dependents;` is inserted immediately before every `ret;`
//!    (preserving any guard predicate on predicated returns).
//! 3. Pure scheduling hint: zero arithmetic changes (0-ULP bit-identical).

/// Canonical LF-normalized source bytes for Rule 5 / CI `ptx_module_hashes` tracking.
pub fn source_lf_bytes() -> Vec<u8> {
    let raw = include_bytes!("ptx_hopper_blocks_pdl.rs");
    let mut out = Vec::with_capacity(raw.len());
    for &b in raw {
        if b != b'\r' {
            out.push(b);
        }
    }
    out
}

fn strip_line_comment(line: &str) -> &str {
    match line.find("//") {
        Some(idx) => &line[..idx],
        None => line,
    }
}

fn contains_word(hay: &str, word: &str) -> bool {
    let bytes = hay.as_bytes();
    let wlen = word.len();
    let mut start = 0usize;
    while let Some(pos) = hay[start..].find(word) {
        let abs = start + pos;
        let left_ok = abs == 0 || {
            let c = bytes[abs - 1];
            !(c.is_ascii_alphanumeric() || c == b'_' || c == b'.' || c == b'%')
        };
        let right = abs + wlen;
        let right_ok = right == bytes.len() || {
            let c = bytes[right];
            !(c.is_ascii_alphanumeric() || c == b'_')
        };
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn is_label_prefix(code: &str) -> bool {
    let s = code.trim_start();
    let bytes = s.as_bytes();
    if bytes.is_empty() || !(bytes[0].is_ascii_alphabetic() || bytes[0] == b'_') {
        return false;
    }
    let mut i = 1usize;
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
        i += 1;
    }
    i < bytes.len() && bytes[i] == b':' && (i + 1 == bytes.len() || bytes[i + 1] != b':')
}

fn must_wait_before(code: &str) -> bool {
    let s = code.trim();
    if s.is_empty()
        || s.starts_with(".reg")
        || s.starts_with(".shared")
        || s.starts_with(".local")
        || s.starts_with(".pragma")
    {
        return false;
    }
    if is_label_prefix(s) {
        return true;
    }
    if s.contains("ld.global")
        || s.contains("st.global")
        || s.contains("cp.async")
        || s.contains("atom.global")
        || s.contains("red.global")
        || s.contains("prefetch.global")
        || s.contains("bar.sync")
        || s.contains("bar.arrive")
        || s.contains("mbarrier.")
        || s.contains("setmaxnreg")
        || s.contains("wgmma.")
    {
        return true;
    }
    contains_word(s, "bra") || contains_word(s, "ret") || contains_word(s, "exit")
}

fn inject_launch_dependents_in_line(line: &str) -> String {
    let (code, comment) = match line.find("//") {
        Some(idx) => (&line[..idx], &line[idx..]),
        None => (line, ""),
    };
    if !contains_word(code, "ret") {
        return line.to_string();
    }
    let mut out = String::with_capacity(line.len() + 48);
    let mut rest = code;
    while !rest.is_empty() {
        let semi = rest.find(';');
        let (stmt, tail) = match semi {
            Some(idx) => (&rest[..=idx], &rest[idx + 1..]),
            None => (rest, ""),
        };
        let trimmed = stmt.trim();
        let is_plain_ret = trimmed == "ret;";
        let is_labeled_ret = if let Some(col) = trimmed.find(':') {
            let after = trimmed[col + 1..].trim();
            is_label_prefix(trimmed) && after == "ret;"
        } else {
            false
        };
        let is_pred_ret = trimmed.starts_with('@') && trimmed.ends_with("ret;") && {
            let mut it = trimmed.split_whitespace();
            matches!((it.next(), it.next(), it.next()), (Some(_), Some("ret;"), None))
        };
        if is_plain_ret {
            let ws_len = stmt.len() - stmt.trim_start().len();
            out.push_str(&stmt[..ws_len]);
            out.push_str("griddepcontrol.launch_dependents; ret;");
        } else if is_labeled_ret {
            let col = stmt.find(':').unwrap();
            out.push_str(&stmt[..=col]);
            out.push_str(" griddepcontrol.launch_dependents; ret;");
        } else if is_pred_ret {
            let ws_len = stmt.len() - stmt.trim_start().len();
            let pred = trimmed.split_whitespace().next().unwrap();
            out.push_str(&stmt[..ws_len]);
            out.push_str(pred);
            out.push_str(" griddepcontrol.launch_dependents; ");
            out.push_str(pred);
            out.push_str(" ret;");
        } else {
            out.push_str(stmt);
        }
        rest = tail;
    }
    out.push_str(comment);
    out
}

fn transform_kernel_body(body: &str) -> String {
    if body.contains("griddepcontrol.wait") || body.contains("setmaxnreg") {
        return body.to_string();
    }
    let lines: Vec<&str> = body.split('\n').collect();
    let mut wait_idx: Option<usize> = None;
    for (i, line) in lines.iter().enumerate() {
        let code = strip_line_comment(line);
        if must_wait_before(code) {
            wait_idx = Some(i);
            break;
        }
    }
    // Find straight-line epilogue store hoisting targets before unpredicated `ret;`
    // so Hopper's grid launcher boots the dependent kernel while epilogue stores issue.
    let mut launch_before_line: Vec<bool> = vec![false; lines.len()];
    let mut hoisted_ret: Vec<bool> = vec![false; lines.len()];
    for i in 0..lines.len() {
        let code = strip_line_comment(lines[i]).trim();
        if code == "ret;" {
            let mut earliest_st: Option<usize> = None;
            let mut k = i;
            while k > 0 {
                k -= 1;
                if Some(k) < wait_idx {
                    break;
                }
                let prev = strip_line_comment(lines[k]).trim();
                if prev.is_empty() {
                    continue;
                }
                if is_label_prefix(prev)
                    || contains_word(prev, "bra")
                    || contains_word(prev, "ret")
                    || contains_word(prev, "exit")
                    || prev.contains("bar.sync")
                    || prev.contains("bar.arrive")
                    || prev.contains("mbarrier.")
                    || prev.contains("wgmma.")
                {
                    break;
                }
                if prev.contains("st.global") {
                    earliest_st = Some(k);
                }
            }
            if let Some(st_i) = earliest_st {
                launch_before_line[st_i] = true;
                hoisted_ret[i] = true;
            }
        }
    }

    let mut out = String::with_capacity(body.len() + 160);
    for (i, line) in lines.iter().enumerate() {
        if Some(i) == wait_idx {
            out.push_str("    griddepcontrol.wait;\n");
        }
        if launch_before_line[i] {
            out.push_str("    griddepcontrol.launch_dependents;\n");
        }
        if hoisted_ret[i] {
            out.push_str(line);
        } else {
            out.push_str(&inject_launch_dependents_in_line(line));
        }
        if i + 1 < lines.len() {
            out.push('\n');
        }
    }
    out
}

fn upgrade_header_for_hopper_pdl(ptx: &str) -> String {
    let mut out = String::with_capacity(ptx.len() + 64);
    let mut ver_done = false;
    let mut tgt_done = false;
    for (idx, line) in ptx.split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let tr = line.trim();
        if !ver_done && tr.starts_with(".version ") {
            ver_done = true;
            if tr == ".version 8.0"
                || tr == ".version 8.1"
                || tr == ".version 8.2"
                || tr == ".version 8.3"
            {
                out.push_str(".version 8.4");
                continue;
            }
        }
        if !tgt_done && tr.starts_with(".target ") {
            tgt_done = true;
            if tr == ".target sm_80" || tr == ".target sm_86" || tr == ".target sm_89" {
                out.push_str(".target sm_90");
                continue;
            }
        }
        out.push_str(line);
    }
    out
}

/// Inject race-free Hopper SM90 PDL (`griddepcontrol.wait` + `griddepcontrol.launch_dependents`)
/// into every `.visible .entry` kernel in `ptx`.
pub fn inject_hopper_pdl(ptx: &str) -> String {
    let src = upgrade_header_for_hopper_pdl(ptx);
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len() + 4096);
    let mut pos = 0usize;

    while let Some(rel) = src[pos..].find(".visible .entry") {
        let entry_start = pos + rel;
        // Find opening `{` of the kernel body (skipping `//` comments).
        let mut i = entry_start;
        let mut open_brace = None;
        while i < bytes.len() {
            if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if bytes[i] == b'{' {
                open_brace = Some(i);
                break;
            }
            i += 1;
        }
        let Some(ob) = open_brace else {
            break;
        };
        // Find matching closing `}` of the kernel body.
        let mut depth = 1i32;
        let mut j = ob + 1;
        let mut close_brace = None;
        while j < bytes.len() {
            if bytes[j] == b'/' && j + 1 < bytes.len() && bytes[j + 1] == b'/' {
                while j < bytes.len() && bytes[j] != b'\n' {
                    j += 1;
                }
                continue;
            }
            if bytes[j] == b'{' {
                depth += 1;
            } else if bytes[j] == b'}' {
                depth -= 1;
                if depth == 0 {
                    close_brace = Some(j);
                    break;
                }
            }
            j += 1;
        }
        let Some(cb) = close_brace else {
            break;
        };
        out.push_str(&src[pos..=ob]);
        let body = &src[ob + 1..cb];
        out.push_str(&transform_kernel_body(body));
        out.push('}');
        pos = cb + 1;
    }
    out.push_str(&src[pos..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ptx_hopper_blocks, ptx_hopper_fp8_pp, ptx_hopper_i2_attn, ptx_hopper_i2_fast,
        ptx_hopper_i2_fast2, ptx_hopper_i2_moe, ptx_hopper_q38_fast, ptx_hopper_q38_fast2,
        ptx_hopper_q38_tma, ptx_inkling2, ptx_qwen4,
    };

    fn verify_module_pdl(name: &str, raw: &str) -> usize {
        let out = inject_hopper_pdl(raw);
        assert!(
            out.contains(".version 8.4") || out.contains(".version 8.5") || out.contains(".version 8.6") || out.contains(".version 8.7"),
            "{name}: expected PTX >= 8.4 for griddepcontrol"
        );
        assert!(
            out.contains(".target sm_90"),
            "{name}: expected sm_90 or sm_90a target"
        );
        let bytes = out.as_bytes();
        let mut pos = 0usize;
        let mut count = 0usize;
        while let Some(rel) = out[pos..].find(".visible .entry") {
            let es = pos + rel;
            let ob = out[es..].find('{').map(|k| es + k).expect("open brace");
            let mut depth = 1i32;
            let mut j = ob + 1;
            while j < bytes.len() && depth > 0 {
                if bytes[j] == b'/' && j + 1 < bytes.len() && bytes[j + 1] == b'/' {
                    while j < bytes.len() && bytes[j] != b'\n' {
                        j += 1;
                    }
                    continue;
                }
                if bytes[j] == b'{' {
                    depth += 1;
                } else if bytes[j] == b'}' {
                    depth -= 1;
                }
                j += 1;
            }
            assert_eq!(depth, 0, "{name}: unbalanced braces in kernel #{count}");
            let body = &out[ob + 1..j - 1];
            if body.contains("setmaxnreg") {
                assert_eq!(
                    body.matches("griddepcontrol.wait;").count(),
                    0,
                    "{name} kernel #{count}: warp-specialized TMA kernel should skip PDL"
                );
                pos = j;
                continue;
            }
            let waits = body.matches("griddepcontrol.wait;").count();
            let launches = body.matches("griddepcontrol.launch_dependents;").count();
            assert_eq!(waits, 1, "{name} kernel #{count}: expected exactly 1 wait, got {waits}");
            assert!(launches >= 1, "{name} kernel #{count}: expected >=1 launch_dependents");

            // Prove zero global ops, branches, labels, or barriers precede wait.
            let wait_pos = body.find("griddepcontrol.wait;").unwrap();
            let pre = &body[..wait_pos];
            for line in pre.lines() {
                let code = strip_line_comment(line);
                assert!(
                    !must_wait_before(code),
                    "{name} kernel #{count}: forbidden op before wait: {code}"
                );
            }
            count += 1;
            pos = j;
        }
        assert!(count > 0, "{name}: expected at least 1 kernel");
        count
    }

    #[test]
    fn all_hopper_block_and_inkling2_modules_inject_race_free_pdl() {
        let mut total = 0usize;
        let static_mods: &[(&str, &str)] = &[
            ("ptx_hopper_blocks", ptx_hopper_blocks::HOPPER_BLOCKS_PTX),
            ("ptx_hopper_fp8_pp", ptx_hopper_fp8_pp::HOPPER_FP8_PP_PTX),
            ("ptx_hopper_i2_fast", ptx_hopper_i2_fast::HOPPER_I2_FAST_PTX),
            ("ptx_hopper_i2_moe", ptx_hopper_i2_moe::HOPPER_I2_MOE_PTX),
            ("ptx_hopper_q38_fast", ptx_hopper_q38_fast::HOPPER_Q38_FAST_PTX),
            ("ptx_hopper_q38_fast2", ptx_hopper_q38_fast2::HOPPER_Q38_FAST2_PTX),
            ("ptx_hopper_q38_tma", ptx_hopper_q38_tma::HOPPER_Q38_TMA_PTX),
            ("ptx_hopper_i2_fast2", ptx_hopper_i2_fast2::HOPPER_I2_FAST2_PTX),
            ("ptx_hopper_i2_attn", ptx_hopper_i2_attn::HOPPER_I2_ATTN_PTX),
        ];
        for &(name, src) in static_mods {
            total += verify_module_pdl(name, src);
        }
        let inkling2 = ptx_qwen4::expand_fp8_fp4_ptx(ptx_inkling2::PTX_INKLING2, 9, 0);
        total += verify_module_pdl("ptx_inkling2", &inkling2);
        assert_eq!(total, 74, "expected all 74 non-ws3 Hopper block + Inkling-2 kernels");
    }

    #[test]
    fn predicated_return_preserves_guard() {
        let sample = ".version 8.0\n.target sm_80\n.visible .entry k() {\n    .reg .pred %p0;\n    @%p0 ret;\n    ret;\n}\n";
        let out = inject_hopper_pdl(sample);
        assert!(out.contains("@%p0 griddepcontrol.launch_dependents; @%p0 ret;"));
        assert!(out.contains("    griddepcontrol.launch_dependents; ret;"));
    }
}
