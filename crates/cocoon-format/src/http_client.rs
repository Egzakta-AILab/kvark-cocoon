//! Minimal zero-dependency HTTP/1.1 + OS-TLS HTTPS client (`cocoon-format::http_client`).
//!
//! Shared by `cocoon-rashomon` (E1) and `cocoon-verify replay` (E3).
//! Uses zero external Rust crates:
//! - Plain `http://`: `std::net::TcpStream`
//! - `https://` on Windows: native `winhttp.dll` (OS Schannel TLS + Windows root store)
//! - `https://` on Linux/Unix: runtime `dlopen("libssl.so.3")` / `"libssl.so.1.1"` OpenSSL TLS
//!   (inherits host OS TLS library & trust store with zero link-time OpenSSL dependency).

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedUrl {
    pub https: bool,
    pub host: String,
    pub port: u16,
    pub path: String,
}

/// Parse an `http://` or `https://` URL. When `ensure_chat_completions` is true, appends
/// `/v1/chat/completions` (or `/chat/completions` after `/v1`) if not already present.
pub fn parse_url(raw: &str, ensure_chat_completions: bool) -> Result<ParsedUrl, String> {
    let (https, rest) = if let Some(r) = raw.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = raw.strip_prefix("http://") {
        (false, r)
    } else {
        (false, raw)
    };
    let (hostport, path_part) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, ""),
    };
    if hostport.is_empty() {
        return Err(format!("empty host in URL '{raw}'"));
    }
    let default_port = if https { 443u16 } else { 80u16 };
    let (host, port) = if hostport.starts_with('[') {
        // IPv6 literal [::1]:8080
        let close = hostport
            .find(']')
            .ok_or_else(|| format!("unclosed IPv6 bracket in URL '{raw}'"))?;
        let h = hostport[1..close].to_string();
        let tail = &hostport[close + 1..];
        let p = if let Some(ps) = tail.strip_prefix(':') {
            ps.parse::<u16>()
                .map_err(|_| format!("invalid port in URL '{raw}'"))?
        } else {
            default_port
        };
        (h, p)
    } else if let Some(i) = hostport.rfind(':') {
        let p = hostport[i + 1..]
            .parse::<u16>()
            .map_err(|_| format!("invalid port in URL '{raw}'"))?;
        (hostport[..i].to_string(), p)
    } else {
        (hostport.to_string(), default_port)
    };

    let mut path = path_part.trim_end_matches('/').to_string();
    if ensure_chat_completions {
        if !path.ends_with("/chat/completions") {
            if path.ends_with("/v1") {
                path.push_str("/chat/completions");
            } else {
                path.push_str("/v1/chat/completions");
            }
        }
    } else if path.is_empty() {
        path.push('/');
    }

    Ok(ParsedUrl {
        https,
        host,
        port,
        path,
    })
}

pub const MAX_HTTP_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_HTTP_CHUNK_BYTES: usize = 16 * 1024 * 1024;

pub fn decode_chunked_limited(
    body: &[u8],
    max_chunk_bytes: usize,
    max_total_bytes: usize,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < body.len() {
        let Some(rel) = body[i..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_str = std::str::from_utf8(&body[i..i + rel])
            .map_err(|e| format!("bad chunk size utf8: {e}"))?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let sz = usize::from_str_radix(size_str, 16)
            .map_err(|e| format!("bad chunk hex '{size_str}': {e}"))?;
        if sz > max_chunk_bytes {
            return Err(format!(
                "chunk size {} exceeds {} byte limit",
                sz, max_chunk_bytes
            ));
        }
        i = i
            .checked_add(rel)
            .and_then(|v| v.checked_add(2))
            .ok_or_else(|| "chunk header offset overflow".to_string())?;
        if sz == 0 {
            break;
        }
        let next_total = out
            .len()
            .checked_add(sz)
            .ok_or_else(|| "chunked response size overflow".to_string())?;
        if next_total > max_total_bytes {
            return Err(format!(
                "chunked response exceeded {} byte limit",
                max_total_bytes
            ));
        }
        let end = i
            .checked_add(sz)
            .ok_or_else(|| "chunk bounds overflow".to_string())?;
        if end > body.len() {
            return Err("truncated chunked body".into());
        }
        out.extend_from_slice(&body[i..end]);
        i = end;
        if i + 2 <= body.len() && &body[i..i + 2] == b"\r\n" {
            i += 2;
        }
    }
    Ok(out)
}

pub fn decode_chunked(body: &[u8]) -> Result<Vec<u8>, String> {
    decode_chunked_limited(body, MAX_HTTP_CHUNK_BYTES, MAX_HTTP_RESPONSE_BYTES)
}

pub fn read_stream_limited<R: Read>(reader: &mut R, max_bytes: usize) -> Result<Vec<u8>, String> {
    let mut resp = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("read response: {e}"))?;
        if n == 0 {
            break;
        }
        let next_len = resp
            .len()
            .checked_add(n)
            .ok_or_else(|| "HTTP response size overflow".to_string())?;
        if next_len > max_bytes {
            return Err(format!("HTTP response exceeded {} byte limit", max_bytes));
        }
        resp.extend_from_slice(&buf[..n]);
    }
    Ok(resp)
}

fn format_http_post_request(parsed: &ParsedUrl, api_key: Option<&str>, body: &str) -> Vec<u8> {
    let default_port = if parsed.https { 443 } else { 80 };
    let host_hdr = if parsed.port == default_port {
        parsed.host.clone()
    } else {
        format!("{}:{}", parsed.host, parsed.port)
    };
    let mut req = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nAccept: application/json\r\nConnection: close\r\nContent-Length: {}\r\n",
        parsed.path,
        host_hdr,
        body.len()
    );
    if let Some(k) = api_key {
        req.push_str(&format!("Authorization: Bearer {k}\r\n"));
    }
    req.push_str("\r\n");
    let mut bytes = req.into_bytes();
    bytes.extend_from_slice(body.as_bytes());
    bytes
}

fn parse_http_response(resp: &[u8]) -> Result<(u16, String), String> {
    let Some(hdr_end) = resp.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Err("malformed HTTP response (no header terminator)".into());
    };
    let hdr_str = std::str::from_utf8(&resp[..hdr_end]).map_err(|e| format!("hdr utf8: {e}"))?;
    let mut lines = hdr_str.lines();
    let status_line = lines.next().unwrap_or("");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("bad HTTP status line '{status_line}'"))?;
    let mut is_chunked = false;
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            if k.eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
        }
    }
    let raw_body = &resp[hdr_end + 4..];
    let decoded = if is_chunked {
        decode_chunked(raw_body)?
    } else {
        raw_body.to_vec()
    };
    let body_str = String::from_utf8(decoded).map_err(|e| format!("body utf8: {e}"))?;
    Ok((status, body_str))
}

fn http_plain_post_json_with_limit(
    parsed: &ParsedUrl,
    api_key: Option<&str>,
    body: &str,
    timeout_secs: u64,
    max_response_bytes: usize,
) -> Result<(u16, String), String> {
    let addr = format!("{}:{}", parsed.host, parsed.port);
    let mut stream = TcpStream::connect(&addr).map_err(|e| format!("connect {addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(timeout_secs)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_nodelay(true);

    let req = format_http_post_request(parsed, api_key, body);
    stream
        .write_all(&req)
        .and_then(|_| stream.flush())
        .map_err(|e| format!("write request: {e}"))?;

    let resp = read_stream_limited(&mut stream, max_response_bytes)?;
    parse_http_response(&resp)
}

fn http_plain_post_json(
    parsed: &ParsedUrl,
    api_key: Option<&str>,
    body: &str,
    timeout_secs: u64,
) -> Result<(u16, String), String> {
    http_plain_post_json_with_limit(parsed, api_key, body, timeout_secs, MAX_HTTP_RESPONSE_BYTES)
}

#[cfg(windows)]
mod os_tls {
    use super::ParsedUrl;
    use std::ffi::c_void;
    use std::ptr;

    type HInternet = *mut c_void;
    const WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY: u32 = 4;
    const WINHTTP_FLAG_SECURE: u32 = 0x0080_0000;
    const WINHTTP_ADDREQ_FLAG_ADD: u32 = 0x2000_0000;
    const WINHTTP_ADDREQ_FLAG_REPLACE: u32 = 0x8000_0000;
    const WINHTTP_QUERY_STATUS_CODE: u32 = 19;
    const WINHTTP_QUERY_FLAG_NUMBER: u32 = 0x2000_0000;
    const WINHTTP_OPTION_SECURITY_FLAGS: u32 = 31;
    const SECURITY_FLAG_IGNORE_UNKNOWN_CA: u32 = 0x0000_0100;
    const SECURITY_FLAG_IGNORE_CERT_WRONG_USAGE: u32 = 0x0000_0200;
    const SECURITY_FLAG_IGNORE_CERT_CN_INVALID: u32 = 0x0000_1000;
    const SECURITY_FLAG_IGNORE_CERT_DATE_INVALID: u32 = 0x0000_2000;

    #[link(name = "winhttp")]
    extern "system" {
        fn WinHttpOpen(
            psz_agent_w: *const u16,
            dw_access_type: u32,
            psz_proxy_w: *const u16,
            psz_proxy_bypass_w: *const u16,
            dw_flags: u32,
        ) -> HInternet;
        fn WinHttpConnect(
            h_session: HInternet,
            pswz_server_name: *const u16,
            n_server_port: u16,
            dw_reserved: u32,
        ) -> HInternet;
        fn WinHttpOpenRequest(
            h_connect: HInternet,
            pwsz_verb: *const u16,
            pwsz_object_name: *const u16,
            pwsz_version: *const u16,
            pwsz_referrer: *const u16,
            ppwsz_accept_types: *const *const u16,
            dw_flags: u32,
        ) -> HInternet;
        fn WinHttpSetTimeouts(
            h_internet: HInternet,
            n_resolve_timeout: i32,
            n_connect_timeout: i32,
            n_send_timeout: i32,
            n_receive_timeout: i32,
        ) -> i32;
        fn WinHttpSetOption(
            h_internet: HInternet,
            dw_option: u32,
            lp_buffer: *const c_void,
            dw_buffer_length: u32,
        ) -> i32;
        fn WinHttpAddRequestHeaders(
            h_request: HInternet,
            lpsz_headers: *const u16,
            dw_headers_length: u32,
            dw_modifiers: u32,
        ) -> i32;
        fn WinHttpSendRequest(
            h_request: HInternet,
            lpsz_headers: *const u16,
            dw_headers_length: u32,
            lp_optional: *const c_void,
            dw_optional_length: u32,
            dw_total_length: u32,
            dw_context: usize,
        ) -> i32;
        fn WinHttpReceiveResponse(h_request: HInternet, lp_reserved: *mut c_void) -> i32;
        fn WinHttpQueryHeaders(
            h_request: HInternet,
            dw_info_level: u32,
            pwsz_name: *const u16,
            lp_buffer: *mut c_void,
            lpdw_buffer_length: *mut u32,
            lpdw_index: *mut u32,
        ) -> i32;
        fn WinHttpQueryDataAvailable(h_request: HInternet, lpdw_number_of_bytes_available: *mut u32) -> i32;
        fn WinHttpReadData(
            h_request: HInternet,
            lp_buffer: *mut c_void,
            dw_number_of_bytes_to_read: u32,
            lpdw_number_of_bytes_read: *mut u32,
        ) -> i32;
        fn WinHttpCloseHandle(h_internet: HInternet) -> i32;
    }

    struct HandleGuard(HInternet);
    impl Drop for HandleGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Handle came from WinHttpOpen/WinHttpConnect/WinHttpOpenRequest and is closed once.
                unsafe { WinHttpCloseHandle(self.0) };
                self.0 = ptr::null_mut();
            }
        }
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub fn https_post_json(
        parsed: &ParsedUrl,
        api_key: Option<&str>,
        body: &str,
        timeout_secs: u64,
        insecure_tls: bool,
    ) -> Result<(u16, String), String> {
        let agent = to_wide("kvark-cocoon/0.9");
        // SAFETY: Valid NUL-terminated UTF-16 string and standard WinHTTP flags.
        let h_sess = unsafe {
            WinHttpOpen(
                agent.as_ptr(),
                WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                ptr::null(),
                ptr::null(),
                0,
            )
        };
        if h_sess.is_null() {
            return Err("WinHttpOpen failed".into());
        }
        let _g_sess = HandleGuard(h_sess);

        let host_w = to_wide(&parsed.host);
        // SAFETY: h_sess is valid; host_w is NUL-terminated UTF-16.
        let h_conn = unsafe { WinHttpConnect(h_sess, host_w.as_ptr(), parsed.port, 0) };
        if h_conn.is_null() {
            return Err(format!("WinHttpConnect {}:{} failed", parsed.host, parsed.port));
        }
        let _g_conn = HandleGuard(h_conn);

        let verb_w = to_wide("POST");
        let path_w = to_wide(&parsed.path);
        // SAFETY: h_conn is valid; verb_w and path_w are NUL-terminated UTF-16.
        let h_req = unsafe {
            WinHttpOpenRequest(
                h_conn,
                verb_w.as_ptr(),
                path_w.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                WINHTTP_FLAG_SECURE,
            )
        };
        if h_req.is_null() {
            return Err("WinHttpOpenRequest failed".into());
        }
        let _g_req = HandleGuard(h_req);

        let recv_ms = (timeout_secs.min(600) as i32) * 1000;
        // SAFETY: Valid request handle.
        unsafe {
            WinHttpSetTimeouts(h_req, 15_000, 30_000, 30_000, recv_ms);
        }

        if insecure_tls {
            let flags: u32 = SECURITY_FLAG_IGNORE_UNKNOWN_CA
                | SECURITY_FLAG_IGNORE_CERT_WRONG_USAGE
                | SECURITY_FLAG_IGNORE_CERT_CN_INVALID
                | SECURITY_FLAG_IGNORE_CERT_DATE_INVALID;
            // SAFETY: flags is a valid 4-byte u32 for WINHTTP_OPTION_SECURITY_FLAGS.
            unsafe {
                WinHttpSetOption(
                    h_req,
                    WINHTTP_OPTION_SECURITY_FLAGS,
                    &flags as *const u32 as *const c_void,
                    std::mem::size_of::<u32>() as u32,
                );
            }
        }

        let mut hdrs = String::from("Content-Type: application/json\r\nAccept: application/json\r\n");
        if let Some(k) = api_key {
            hdrs.push_str(&format!("Authorization: Bearer {k}\r\n"));
        }
        let hdrs_w = to_wide(&hdrs);
        // SAFETY: Valid handle and NUL-terminated UTF-16 headers.
        let ok_hdr = unsafe {
            WinHttpAddRequestHeaders(
                h_req,
                hdrs_w.as_ptr(),
                u32::MAX,
                WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE,
            )
        };
        if ok_hdr == 0 {
            return Err("WinHttpAddRequestHeaders failed".into());
        }

        let body_bytes = body.as_bytes();
        // SAFETY: Valid request handle and live body_bytes pointer for length body_bytes.len().
        let ok_send = unsafe {
            WinHttpSendRequest(
                h_req,
                ptr::null(),
                0,
                body_bytes.as_ptr() as *const c_void,
                body_bytes.len() as u32,
                body_bytes.len() as u32,
                0,
            )
        };
        if ok_send == 0 {
            return Err("WinHttpSendRequest failed (TLS handshake or network error)".into());
        }
        // SAFETY: Valid request handle after WinHttpSendRequest.
        if unsafe { WinHttpReceiveResponse(h_req, ptr::null_mut()) } == 0 {
            return Err("WinHttpReceiveResponse failed".into());
        }

        let mut status_code: u32 = 0;
        let mut status_sz: u32 = std::mem::size_of::<u32>() as u32;
        // SAFETY: status_code is a valid 4-byte output buffer matching WINHTTP_QUERY_FLAG_NUMBER.
        let ok_st = unsafe {
            WinHttpQueryHeaders(
                h_req,
                WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                ptr::null(),
                &mut status_code as *mut u32 as *mut c_void,
                &mut status_sz,
                ptr::null_mut(),
            )
        };
        if ok_st == 0 {
            return Err("WinHttpQueryHeaders status failed".into());
        }

        let mut out = Vec::new();
        loop {
            let mut avail: u32 = 0;
            // SAFETY: Valid handle and stack output u32.
            if unsafe { WinHttpQueryDataAvailable(h_req, &mut avail) } == 0 {
                return Err("WinHttpQueryDataAvailable failed".into());
            }
            if avail == 0 {
                break;
            }
            let to_read = (avail as usize).min(65536);
            let next_len = out
                .len()
                .checked_add(to_read)
                .ok_or_else(|| "HTTPS response size overflow".to_string())?;
            if next_len > super::MAX_HTTP_RESPONSE_BYTES {
                return Err(format!(
                    "HTTPS response exceeded {} byte limit",
                    super::MAX_HTTP_RESPONSE_BYTES
                ));
            }
            let start = out.len();
            out.resize(start + to_read, 0u8);
            let mut read_n: u32 = 0;
            // SAFETY: out[start..start+to_read] is allocated writable memory.
            if unsafe {
                WinHttpReadData(
                    h_req,
                    out[start..].as_mut_ptr() as *mut c_void,
                    to_read as u32,
                    &mut read_n,
                )
            } == 0
            {
                return Err("WinHttpReadData failed".into());
            }
            out.truncate(start + read_n as usize);
        }
        let body_str = String::from_utf8(out).map_err(|e| format!("response utf8: {e}"))?;
        Ok((status_code as u16, body_str))
    }
}

#[cfg(unix)]
mod os_tls {
    use super::{format_http_post_request, parse_http_response, ParsedUrl};
    use std::ffi::{c_char, c_int, c_long, c_void, CString};
    use std::net::TcpStream;
    use std::os::unix::io::AsRawFd;
    use std::ptr;
    use std::sync::OnceLock;
    use std::time::Duration;

    const RTLD_NOW: c_int = 2;
    const SSL_VERIFY_NONE: c_int = 0;
    const SSL_VERIFY_PEER: c_int = 1;
    const SSL_CTRL_SET_TLSEXT_HOSTNAME: c_int = 55;
    const TLSEXT_NAMETYPE_HOST_NAME: c_long = 0;
    const SSL_ERROR_ZERO_RETURN: c_int = 6;
    const MAX_HTTPS_RESPONSE_BYTES: usize = super::MAX_HTTP_RESPONSE_BYTES;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    struct LibSsl {
        tls_client_method: unsafe extern "C" fn() -> *const c_void,
        ssl_ctx_new: unsafe extern "C" fn(*const c_void) -> *mut c_void,
        ssl_ctx_free: unsafe extern "C" fn(*mut c_void),
        ssl_ctx_set_default_verify_paths: unsafe extern "C" fn(*mut c_void) -> c_int,
        ssl_ctx_set_verify: unsafe extern "C" fn(*mut c_void, c_int, *const c_void),
        ssl_new: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
        ssl_free: unsafe extern "C" fn(*mut c_void),
        ssl_set_fd: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
        ssl_ctrl: unsafe extern "C" fn(*mut c_void, c_int, c_long, *mut c_void) -> c_long,
        ssl_set1_host: unsafe extern "C" fn(*mut c_void, *const c_char) -> c_int,
        ssl_connect: unsafe extern "C" fn(*mut c_void) -> c_int,
        ssl_write: unsafe extern "C" fn(*mut c_void, *const c_void, c_int) -> c_int,
        ssl_read: unsafe extern "C" fn(*mut c_void, *mut c_void, c_int) -> c_int,
        ssl_get_error: unsafe extern "C" fn(*const c_void, c_int) -> c_int,
        ssl_shutdown: unsafe extern "C" fn(*mut c_void) -> c_int,
    }

    unsafe impl Send for LibSsl {}
    unsafe impl Sync for LibSsl {}

    fn load_libssl() -> Result<&'static LibSsl, String> {
        static CELL: OnceLock<Result<LibSsl, String>> = OnceLock::new();
        CELL.get_or_init(|| {
            let candidates = [
                "libssl.so.3",
                "libssl.so.1.1",
                "libssl.so",
                "libssl.3.dylib",
                "libssl.dylib",
            ];
            let mut handle: *mut c_void = ptr::null_mut();
            for name in candidates {
                let c = CString::new(name).unwrap();
                // SAFETY: Valid NUL-terminated library name passed to dlopen.
                let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
                if !h.is_null() {
                    handle = h;
                    break;
                }
            }
            if handle.is_null() {
                return Err("unable to dlopen host OS libssl (libssl.so.3 / libssl.so.1.1)".into());
            }
            unsafe fn sym<T>(h: *mut c_void, name: &str) -> Result<T, String> {
                let c = CString::new(name).unwrap();
                let p = dlsym(h, c.as_ptr());
                if p.is_null() {
                    return Err(format!("missing libssl symbol '{name}'"));
                }
                Ok(std::mem::transmute_copy(&p))
            }
            // SAFETY: Symbols resolved from OpenSSL libssl handle with matching C ABI signatures.
            unsafe {
                Ok(LibSsl {
                    tls_client_method: sym(handle, "TLS_client_method")?,
                    ssl_ctx_new: sym(handle, "SSL_CTX_new")?,
                    ssl_ctx_free: sym(handle, "SSL_CTX_free")?,
                    ssl_ctx_set_default_verify_paths: sym(handle, "SSL_CTX_set_default_verify_paths")?,
                    ssl_ctx_set_verify: sym(handle, "SSL_CTX_set_verify")?,
                    ssl_new: sym(handle, "SSL_new")?,
                    ssl_free: sym(handle, "SSL_free")?,
                    ssl_set_fd: sym(handle, "SSL_set_fd")?,
                    ssl_ctrl: sym(handle, "SSL_ctrl")?,
                    ssl_set1_host: sym(handle, "SSL_set1_host")?,
                    ssl_connect: sym(handle, "SSL_connect")?,
                    ssl_write: sym(handle, "SSL_write")?,
                    ssl_read: sym(handle, "SSL_read")?,
                    ssl_get_error: sym(handle, "SSL_get_error")?,
                    ssl_shutdown: sym(handle, "SSL_shutdown")?,
                })
            }
        })
        .as_ref()
        .map_err(|e| e.clone())
    }

    pub fn https_post_json(
        parsed: &ParsedUrl,
        api_key: Option<&str>,
        body: &str,
        timeout_secs: u64,
        insecure_tls: bool,
    ) -> Result<(u16, String), String> {
        let ssl_lib = load_libssl()?;
        let addr = format!("{}:{}", parsed.host, parsed.port);
        let stream = TcpStream::connect(&addr).map_err(|e| format!("connect {addr}: {e}"))?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(timeout_secs)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
        let _ = stream.set_nodelay(true);

        // SAFETY: OpenSSL context/connection lifecycle managed with explicit cleanup on every path.
        unsafe {
            let method = (ssl_lib.tls_client_method)();
            let ctx = (ssl_lib.ssl_ctx_new)(method);
            if ctx.is_null() {
                return Err("SSL_CTX_new failed".into());
            }
            if !insecure_tls {
                if (ssl_lib.ssl_ctx_set_default_verify_paths)(ctx) != 1 {
                    (ssl_lib.ssl_ctx_free)(ctx);
                    return Err("SSL_CTX_set_default_verify_paths failed".into());
                }
                (ssl_lib.ssl_ctx_set_verify)(ctx, SSL_VERIFY_PEER, ptr::null());
            } else {
                (ssl_lib.ssl_ctx_set_verify)(ctx, SSL_VERIFY_NONE, ptr::null());
            }

            let ssl = (ssl_lib.ssl_new)(ctx);
            if ssl.is_null() {
                (ssl_lib.ssl_ctx_free)(ctx);
                return Err("SSL_new failed".into());
            }
            let host_c = match CString::new(parsed.host.as_str()) {
                Ok(c) => c,
                Err(_) => {
                    (ssl_lib.ssl_free)(ssl);
                    (ssl_lib.ssl_ctx_free)(ctx);
                    return Err("invalid host containing NUL byte".into());
                }
            };
            if (ssl_lib.ssl_ctrl)(
                ssl,
                SSL_CTRL_SET_TLSEXT_HOSTNAME,
                TLSEXT_NAMETYPE_HOST_NAME,
                host_c.as_ptr() as *mut c_void,
            ) != 1
            {
                (ssl_lib.ssl_free)(ssl);
                (ssl_lib.ssl_ctx_free)(ctx);
                return Err("SSL_ctrl(SSL_CTRL_SET_TLSEXT_HOSTNAME) failed".into());
            }
            if !insecure_tls && (ssl_lib.ssl_set1_host)(ssl, host_c.as_ptr()) != 1 {
                (ssl_lib.ssl_free)(ssl);
                (ssl_lib.ssl_ctx_free)(ctx);
                return Err("SSL_set1_host failed".into());
            }
            if (ssl_lib.ssl_set_fd)(ssl, stream.as_raw_fd()) != 1 {
                (ssl_lib.ssl_free)(ssl);
                (ssl_lib.ssl_ctx_free)(ctx);
                return Err("SSL_set_fd failed".into());
            }
            if (ssl_lib.ssl_connect)(ssl) != 1 {
                (ssl_lib.ssl_free)(ssl);
                (ssl_lib.ssl_ctx_free)(ctx);
                return Err(format!("TLS handshake failed for {}:{}", parsed.host, parsed.port));
            }

            let req = format_http_post_request(parsed, api_key, body);
            let mut sent = 0usize;
            while sent < req.len() {
                let n = (ssl_lib.ssl_write)(
                    ssl,
                    req[sent..].as_ptr() as *const c_void,
                    (req.len() - sent).min(65536) as c_int,
                );
                if n <= 0 {
                    (ssl_lib.ssl_shutdown)(ssl);
                    (ssl_lib.ssl_free)(ssl);
                    (ssl_lib.ssl_ctx_free)(ctx);
                    return Err("SSL_write failed".into());
                }
                sent += n as usize;
            }

            let mut resp = Vec::new();
            let mut buf = [0u8; 8192];
            loop {
                let n = (ssl_lib.ssl_read)(ssl, buf.as_mut_ptr() as *mut c_void, buf.len() as c_int);
                if n > 0 {
                    let chunk = n as usize;
                    if resp.len().saturating_add(chunk) > MAX_HTTPS_RESPONSE_BYTES {
                        let _ = (ssl_lib.ssl_shutdown)(ssl);
                        (ssl_lib.ssl_free)(ssl);
                        (ssl_lib.ssl_ctx_free)(ctx);
                        return Err(format!(
                            "HTTPS response exceeded {} byte limit",
                            MAX_HTTPS_RESPONSE_BYTES
                        ));
                    }
                    resp.extend_from_slice(&buf[..chunk]);
                } else {
                    let ssl_err = (ssl_lib.ssl_get_error)(ssl, n);
                    if ssl_err == SSL_ERROR_ZERO_RETURN {
                        break;
                    }
                    let _ = (ssl_lib.ssl_shutdown)(ssl);
                    (ssl_lib.ssl_free)(ssl);
                    (ssl_lib.ssl_ctx_free)(ctx);
                    return Err(format!(
                        "SSL_read failed (ret={n}, ssl_error={ssl_err})"
                    ));
                }
            }
            let _ = (ssl_lib.ssl_shutdown)(ssl);
            (ssl_lib.ssl_free)(ssl);
            (ssl_lib.ssl_ctx_free)(ctx);
            parse_http_response(&resp)
        }
    }
}

/// Perform an HTTP/1.1 or OS-TLS HTTPS JSON POST request.
pub fn post_json(
    parsed: &ParsedUrl,
    api_key: Option<&str>,
    body: &str,
    timeout_secs: u64,
    insecure_tls: bool,
) -> Result<(u16, String), String> {
    if parsed.https {
        os_tls::https_post_json(parsed, api_key, body, timeout_secs, insecure_tls)
    } else {
        http_plain_post_json(parsed, api_key, body, timeout_secs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn parse_http_and_https_urls() {
        let u1 = parse_url("http://127.0.0.1:8080", true).unwrap();
        assert!(!u1.https);
        assert_eq!(u1.host, "127.0.0.1");
        assert_eq!(u1.port, 8080);
        assert_eq!(u1.path, "/v1/chat/completions");

        let u2 = parse_url("https://api.example.eu/v1", true).unwrap();
        assert!(u2.https);
        assert_eq!(u2.host, "api.example.eu");
        assert_eq!(u2.port, 443);
        assert_eq!(u2.path, "/v1/chat/completions");

        let u3 = parse_url("https://localhost:8443/custom/v1/chat/completions", true).unwrap();
        assert!(u3.https);
        assert_eq!(u3.port, 8443);
        assert_eq!(u3.path, "/custom/v1/chat/completions");
    }

    #[test]
    fn plain_http_post_roundtrip_and_chunked() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let th = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf);
            let resp = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n10\r\n{\"status\":\"ok\"}\n\r\n0\r\n\r\n";
            sock.write_all(resp.as_bytes()).unwrap();
        });
        let u = parse_url(&format!("http://127.0.0.1:{port}"), true).unwrap();
        let (st, body) = post_json(&u, Some("test-key"), r#"{"hello":"world"}"#, 5, false).unwrap();
        th.join().unwrap();
        assert_eq!(st, 200);
        assert_eq!(body.trim(), r#"{"status":"ok"}"#);
    }

    #[test]
    fn security_7_decode_chunked_rejects_oversized_chunk_and_overflow() {
        // Huge hex chunk size that would wrap usize arithmetic on i + sz
        let overflow_err = decode_chunked(b"ffffffffffffffff\r\nabc\r\n0\r\n\r\n");
        assert!(overflow_err.is_err(), "overflow chunk size must error");

        // Chunk larger than 16 MiB chunk cap must be rejected explicitly as exceeding limit
        let huge_chunk = decode_chunked(b"1000001\r\nabc\r\n0\r\n\r\n");
        let msg = huge_chunk.unwrap_err();
        assert!(
            msg.contains("limit") || msg.contains("exceed"),
            "expected explicit chunk-limit error, got: {msg}"
        );

        // Multi-chunk total exceeding max_total_bytes must be rejected cleanly
        let body = b"8\r\n12345678\r\n8\r\n12345678\r\n0\r\n\r\n";
        let total_err = decode_chunked_limited(body, 16, 12).unwrap_err();
        assert!(total_err.contains("limit"), "got: {total_err}");
    }

    #[test]
    fn security_7_plain_http_rejects_oversized_response() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let th = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf);
            let hdr = "HTTP/1.1 200 OK\r\nContent-Length: 262144\r\n\r\n";
            let _ = sock.write_all(hdr.as_bytes());
            let chunk = [b'x'; 8192];
            for _ in 0..32 {
                if sock.write_all(&chunk).is_err() {
                    break;
                }
            }
        });
        let u = parse_url(&format!("http://127.0.0.1:{port}"), true).unwrap();
        let err = http_plain_post_json_with_limit(&u, None, r#"{"a":1}"#, 5, 4096).unwrap_err();
        th.join().unwrap();
        assert!(
            err.contains("exceeded") && err.contains("4096"),
            "expected bounded response limit error, got: {err}"
        );
    }
}
