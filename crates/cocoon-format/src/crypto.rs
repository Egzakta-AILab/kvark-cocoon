//! OS-delegated FFI cryptography & canonical hashing (`cocoon-format::crypto`).
//!
//! Zero external Rust crates — all cryptographic primitives delegate directly to the host
//! operating system's cryptographic module via FFI (FIPS status depends on the host's
//! configuration):
//! - **Windows:** Microsoft CNG (`bcrypt.dll`: `BCrypt*` SHA-256, HMAC-SHA256, AES-256-GCM, ECDSA P-256, `BCryptGenRandom`)
//! - **Linux / Unix:** Runtime `dlopen("libcrypto.so.3")` / `"libcrypto.so.1.1"` OpenSSL EVP (inherits host OS provider while keeping `ldd` free of link-time OpenSSL coupling) + `/dev/urandom`
//! - **macOS:** Apple `CommonCrypto` (`libSystem`: `CC_SHA256`, `CCHmac`, `CCCryptorGCMOneshot*`) + `/dev/urandom`
//!
//! Shared by:
//! - `cocoon-rashomon` (Apache-2.0 tamper-evident `run_sha256` / `report_sha256`)
//! - `cocoon-record` (Tier 1 decision recorder + GDPR Art. 17 AES-256-GCM crypto-shredding)
//! - `cocoon-verify` (Apache-2.0 offline cryptographic verifier)

use crate::json::{escape_json_str, JsonValue};
use std::time::{SystemTime, UNIX_EPOCH};

/// Returns the identifier of the active OS-validated cryptographic provider.
pub fn crypto_provider_name() -> &'static str {
    #[cfg(windows)]
    {
        "windows-cng-bcrypt"
    }
    #[cfg(target_os = "macos")]
    {
        "macos-commoncrypto"
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        "linux-openssl-evp-dlopen"
    }
}

// ─── Platform Backend: Windows Microsoft CNG (`bcrypt.dll`) ───────────────────────────────

#[cfg(windows)]
mod platform {
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::OnceLock;

    type NtStatus = i32;
    const BCRYPT_ALG_HANDLE_HMAC_FLAG: u32 = 0x0000_0008;
    const BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO_VERSION: u32 = 1;
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
    const STATUS_AUTH_TAG_MISMATCH: NtStatus = 0xC000_A002u32 as NtStatus;

    #[repr(C)]
    struct BcryptAuthModeInfo {
        cb_size: u32,
        dw_info_version: u32,
        pb_nonce: *mut u8,
        cb_nonce: u32,
        pb_auth_data: *mut u8,
        cb_auth_data: u32,
        pb_tag: *mut u8,
        cb_tag: u32,
        pb_mac_context: *mut u8,
        cb_mac_context: u32,
        cb_aad: u32,
        cb_data: u64,
        dw_flags: u32,
    }

    #[link(name = "bcrypt")]
    extern "system" {
        fn BCryptOpenAlgorithmProvider(
            ph_algorithm: *mut *mut c_void,
            psz_alg_id: *const u16,
            psz_implementation: *const u16,
            dw_flags: u32,
        ) -> NtStatus;
        fn BCryptGetProperty(
            h_object: *mut c_void,
            psz_property: *const u16,
            pb_output: *mut u8,
            cb_output: u32,
            pcb_result: *mut u32,
            dw_flags: u32,
        ) -> NtStatus;
        fn BCryptSetProperty(
            h_object: *mut c_void,
            psz_property: *const u16,
            pb_input: *mut u8,
            cb_input: u32,
            dw_flags: u32,
        ) -> NtStatus;
        fn BCryptCreateHash(
            h_algorithm: *mut c_void,
            ph_hash: *mut *mut c_void,
            pb_hash_object: *mut u8,
            cb_hash_object: u32,
            pb_secret: *const u8,
            cb_secret: u32,
            dw_flags: u32,
        ) -> NtStatus;
        fn BCryptHashData(
            h_hash: *mut c_void,
            pb_input: *const u8,
            cb_input: u32,
            dw_flags: u32,
        ) -> NtStatus;
        fn BCryptFinishHash(
            h_hash: *mut c_void,
            pb_output: *mut u8,
            cb_output: u32,
            dw_flags: u32,
        ) -> NtStatus;
        fn BCryptDuplicateHash(
            h_hash: *mut c_void,
            ph_new_hash: *mut *mut c_void,
            pb_hash_object: *mut u8,
            cb_hash_object: u32,
            dw_flags: u32,
        ) -> NtStatus;
        fn BCryptDestroyHash(h_hash: *mut c_void) -> NtStatus;
        fn BCryptGenerateSymmetricKey(
            h_algorithm: *mut c_void,
            ph_key: *mut *mut c_void,
            pb_key_object: *mut u8,
            cb_key_object: u32,
            pb_secret: *const u8,
            cb_secret: u32,
            dw_flags: u32,
        ) -> NtStatus;
        fn BCryptDestroyKey(h_key: *mut c_void) -> NtStatus;
        fn BCryptEncrypt(
            h_key: *mut c_void,
            pb_input: *const u8,
            cb_input: u32,
            p_padding_info: *mut c_void,
            pb_iv: *mut u8,
            cb_iv: u32,
            pb_output: *mut u8,
            cb_output: u32,
            pcb_result: *mut u32,
            dw_flags: u32,
        ) -> NtStatus;
        fn BCryptDecrypt(
            h_key: *mut c_void,
            pb_input: *const u8,
            cb_input: u32,
            p_padding_info: *mut c_void,
            pb_iv: *mut u8,
            cb_iv: u32,
            pb_output: *mut u8,
            cb_output: u32,
            pcb_result: *mut u32,
            dw_flags: u32,
        ) -> NtStatus;
        fn BCryptGenRandom(
            h_algorithm: *mut c_void,
            pb_buffer: *mut u8,
            cb_buffer: u32,
            dw_flags: u32,
        ) -> NtStatus;
        fn BCryptGenerateKeyPair(
            h_algorithm: *mut c_void,
            ph_key: *mut *mut c_void,
            dw_length: u32,
            dw_flags: u32,
        ) -> NtStatus;
        fn BCryptFinalizeKeyPair(h_key: *mut c_void, dw_flags: u32) -> NtStatus;
        fn BCryptExportKey(
            h_key: *mut c_void,
            h_export_key: *mut c_void,
            psz_blob_type: *const u16,
            pb_output: *mut u8,
            cb_output: u32,
            pcb_result: *mut u32,
            dw_flags: u32,
        ) -> NtStatus;
        fn BCryptImportKeyPair(
            h_algorithm: *mut c_void,
            h_import_key: *mut c_void,
            psz_blob_type: *const u16,
            ph_key: *mut *mut c_void,
            pb_input: *mut u8,
            cb_input: u32,
            dw_flags: u32,
        ) -> NtStatus;
        fn BCryptSignHash(
            h_key: *mut c_void,
            p_padding_info: *mut c_void,
            pb_input: *mut u8,
            cb_input: u32,
            pb_output: *mut u8,
            cb_output: u32,
            pcb_result: *mut u32,
            dw_flags: u32,
        ) -> NtStatus;
        fn BCryptVerifySignature(
            h_key: *mut c_void,
            p_padding_info: *mut c_void,
            pb_hash: *mut u8,
            cb_hash: u32,
            pb_signature: *mut u8,
            cb_signature: u32,
            dw_flags: u32,
        ) -> NtStatus;
    }

    const ECDSA_P256_UTF16: &[u16] = &[
        b'E' as u16, b'C' as u16, b'D' as u16, b'S' as u16, b'A' as u16, b'_' as u16,
        b'P' as u16, b'2' as u16, b'5' as u16, b'6' as u16, 0,
    ];
    const ECCPUBLICBLOB_UTF16: &[u16] = &[
        b'E' as u16, b'C' as u16, b'C' as u16, b'P' as u16, b'U' as u16, b'B' as u16,
        b'L' as u16, b'I' as u16, b'C' as u16, b'B' as u16, b'L' as u16, b'O' as u16,
        b'B' as u16, 0,
    ];
    const ECCPRIVATEBLOB_UTF16: &[u16] = &[
        b'E' as u16, b'C' as u16, b'C' as u16, b'P' as u16, b'R' as u16, b'I' as u16,
        b'V' as u16, b'A' as u16, b'T' as u16, b'E' as u16, b'B' as u16, b'L' as u16,
        b'O' as u16, b'B' as u16, 0,
    ];
    const BCRYPT_ECDSA_PUBLIC_P256_MAGIC: u32 = 0x3153_4345; // "ECS1"
    const BCRYPT_ECDSA_PRIVATE_P256_MAGIC: u32 = 0x3253_4345; // "ECS2"

    const SHA256_UTF16: &[u16] = &[b'S' as u16, b'H' as u16, b'A' as u16, b'2' as u16, b'5' as u16, b'6' as u16, 0];
    const AES_UTF16: &[u16] = &[b'A' as u16, b'E' as u16, b'S' as u16, 0];
    const OBJ_LEN_UTF16: &[u16] = &[
        b'O' as u16, b'b' as u16, b'j' as u16, b'e' as u16, b'c' as u16, b't' as u16,
        b'L' as u16, b'e' as u16, b'n' as u16, b'g' as u16, b't' as u16, b'h' as u16, 0,
    ];
    const CHAINING_MODE_UTF16: &[u16] = &[
        b'C' as u16, b'h' as u16, b'a' as u16, b'i' as u16, b'n' as u16, b'i' as u16,
        b'n' as u16, b'g' as u16, b'M' as u16, b'o' as u16, b'd' as u16, b'e' as u16, 0,
    ];
    const CHAINING_MODE_GCM_UTF16: &[u16] = &[
        b'C' as u16, b'h' as u16, b'a' as u16, b'i' as u16, b'n' as u16, b'i' as u16,
        b'n' as u16, b'g' as u16, b'M' as u16, b'o' as u16, b'd' as u16, b'e' as u16,
        b'G' as u16, b'C' as u16, b'M' as u16, 0,
    ];

    struct AlgProvider {
        handle: *mut c_void,
        obj_len: usize,
    }
    // SAFETY: CNG algorithm provider handles are thread-safe and live for process duration.
    unsafe impl Send for AlgProvider {}
    unsafe impl Sync for AlgProvider {}

    fn query_obj_len(handle: *mut c_void) -> usize {
        let mut obj_len: u32 = 0;
        let mut res_len: u32 = 0;
        let st = unsafe {
            BCryptGetProperty(
                handle,
                OBJ_LEN_UTF16.as_ptr(),
                (&mut obj_len as *mut u32).cast::<u8>(),
                4,
                &mut res_len,
                0,
            )
        };
        assert_eq!(st, 0, "BCryptGetProperty(ObjectLength) failed: 0x{st:08x}");
        obj_len as usize
    }

    fn sha256_alg() -> &'static AlgProvider {
        static ALG: OnceLock<AlgProvider> = OnceLock::new();
        ALG.get_or_init(|| {
            let mut h: *mut c_void = ptr::null_mut();
            let st = unsafe { BCryptOpenAlgorithmProvider(&mut h, SHA256_UTF16.as_ptr(), ptr::null(), 0) };
            assert_eq!(st, 0, "BCryptOpenAlgorithmProvider(SHA256) failed: 0x{st:08x}");
            AlgProvider { handle: h, obj_len: query_obj_len(h) }
        })
    }

    fn hmac_sha256_alg() -> &'static AlgProvider {
        static ALG: OnceLock<AlgProvider> = OnceLock::new();
        ALG.get_or_init(|| {
            let mut h: *mut c_void = ptr::null_mut();
            let st = unsafe {
                BCryptOpenAlgorithmProvider(&mut h, SHA256_UTF16.as_ptr(), ptr::null(), BCRYPT_ALG_HANDLE_HMAC_FLAG)
            };
            assert_eq!(st, 0, "BCryptOpenAlgorithmProvider(HMAC-SHA256) failed: 0x{st:08x}");
            AlgProvider { handle: h, obj_len: query_obj_len(h) }
        })
    }

    fn aes_gcm_alg() -> &'static AlgProvider {
        static ALG: OnceLock<AlgProvider> = OnceLock::new();
        ALG.get_or_init(|| {
            let mut h: *mut c_void = ptr::null_mut();
            let st = unsafe { BCryptOpenAlgorithmProvider(&mut h, AES_UTF16.as_ptr(), ptr::null(), 0) };
            assert_eq!(st, 0, "BCryptOpenAlgorithmProvider(AES) failed: 0x{st:08x}");
            let mut mode = CHAINING_MODE_GCM_UTF16.to_vec();
            let st2 = unsafe {
                BCryptSetProperty(
                    h,
                    CHAINING_MODE_UTF16.as_ptr(),
                    mode.as_mut_ptr().cast::<u8>(),
                    (mode.len() * 2) as u32,
                    0,
                )
            };
            assert_eq!(st2, 0, "BCryptSetProperty(ChainingModeGCM) failed: 0x{st2:08x}");
            AlgProvider { handle: h, obj_len: query_obj_len(h) }
        })
    }

    pub struct OsSha256 {
        handle: *mut c_void,
        // Kept alive until after BCryptDestroyHash runs in Drop.
        _obj: Box<[u8]>,
    }

    // SAFETY: Each OsSha256 exclusively owns its hash handle and backing object buffer.
    unsafe impl Send for OsSha256 {}

    impl Drop for OsSha256 {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe {
                    BCryptDestroyHash(self.handle);
                }
                self.handle = ptr::null_mut();
            }
        }
    }

    impl Clone for OsSha256 {
        fn clone(&self) -> Self {
            let alg = sha256_alg();
            let mut obj = vec![0u8; alg.obj_len].into_boxed_slice();
            let mut new_h: *mut c_void = ptr::null_mut();
            let st = unsafe { BCryptDuplicateHash(self.handle, &mut new_h, obj.as_mut_ptr(), obj.len() as u32, 0) };
            assert_eq!(st, 0, "BCryptDuplicateHash failed: 0x{st:08x}");
            Self { handle: new_h, _obj: obj }
        }
    }

    impl OsSha256 {
        pub fn new() -> Self {
            let alg = sha256_alg();
            let mut obj = vec![0u8; alg.obj_len].into_boxed_slice();
            let mut h: *mut c_void = ptr::null_mut();
            let st = unsafe {
                BCryptCreateHash(alg.handle, &mut h, obj.as_mut_ptr(), obj.len() as u32, ptr::null(), 0, 0)
            };
            assert_eq!(st, 0, "BCryptCreateHash(SHA256) failed: 0x{st:08x}");
            Self { handle: h, _obj: obj }
        }

        pub fn update(&mut self, data: &[u8]) {
            const CHUNK: usize = 1 << 30;
            for slice in data.chunks(CHUNK) {
                let st = unsafe { BCryptHashData(self.handle, slice.as_ptr(), slice.len() as u32, 0) };
                assert_eq!(st, 0, "BCryptHashData failed: 0x{st:08x}");
            }
        }

        pub fn finalize(self) -> [u8; 32] {
            let mut out = [0u8; 32];
            let st = unsafe { BCryptFinishHash(self.handle, out.as_mut_ptr(), 32, 0) };
            assert_eq!(st, 0, "BCryptFinishHash failed: 0x{st:08x}");
            // Drop destroys handle before freeing _obj.
            out
        }
    }

    pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
        let alg = hmac_sha256_alg();
        let mut obj = vec![0u8; alg.obj_len].into_boxed_slice();
        let mut h: *mut c_void = ptr::null_mut();
        let dummy = [0u8; 1];
        let (kptr, klen) = if key.is_empty() {
            (dummy.as_ptr(), 0u32)
        } else {
            let len = u32::try_from(key.len()).expect("HMAC key exceeds u32::MAX");
            (key.as_ptr(), len)
        };
        let st = unsafe {
            BCryptCreateHash(alg.handle, &mut h, obj.as_mut_ptr(), obj.len() as u32, kptr, klen, 0)
        };
        assert_eq!(st, 0, "BCryptCreateHash(HMAC-SHA256) failed: 0x{st:08x}");

        const CHUNK: usize = 1 << 30;
        for slice in data.chunks(CHUNK) {
            let st2 = unsafe { BCryptHashData(h, slice.as_ptr(), slice.len() as u32, 0) };
            if st2 != 0 {
                unsafe { BCryptDestroyHash(h) };
                panic!("BCryptHashData(HMAC-SHA256) failed: 0x{st2:08x}");
            }
        }
        let mut out = [0u8; 32];
        let st3 = unsafe { BCryptFinishHash(h, out.as_mut_ptr(), 32, 0) };
        unsafe { BCryptDestroyHash(h) };
        assert_eq!(st3, 0, "BCryptFinishHash(HMAC-SHA256) failed: 0x{st3:08x}");
        out
    }

    struct KeyGuard {
        handle: *mut c_void,
        _obj: Box<[u8]>,
    }

    impl Drop for KeyGuard {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe { BCryptDestroyKey(self.handle) };
                self.handle = ptr::null_mut();
            }
        }
    }

    fn make_aes_key(key: &[u8; 32]) -> KeyGuard {
        let alg = aes_gcm_alg();
        let mut obj = vec![0u8; alg.obj_len].into_boxed_slice();
        let mut h: *mut c_void = ptr::null_mut();
        let st = unsafe {
            BCryptGenerateSymmetricKey(alg.handle, &mut h, obj.as_mut_ptr(), obj.len() as u32, key.as_ptr(), 32, 0)
        };
        assert_eq!(st, 0, "BCryptGenerateSymmetricKey(AES-256) failed: 0x{st:08x}");
        KeyGuard { handle: h, _obj: obj }
    }

    pub fn aes256_gcm_encrypt(
        key: &[u8; 32],
        nonce: &[u8; 12],
        aad: &[u8],
        plaintext: &[u8],
    ) -> (Vec<u8>, [u8; 16]) {
        let kg = make_aes_key(key);
        let mut nonce_buf = *nonce;
        let mut tag = [0u8; 16];
        let (aad_ptr, aad_len) = if aad.is_empty() {
            (ptr::null_mut(), 0u32)
        } else {
            (
                aad.as_ptr() as *mut u8,
                u32::try_from(aad.len()).expect("AES-GCM AAD exceeds u32::MAX"),
            )
        };
        let mut info = BcryptAuthModeInfo {
            cb_size: std::mem::size_of::<BcryptAuthModeInfo>() as u32,
            dw_info_version: BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO_VERSION,
            pb_nonce: nonce_buf.as_mut_ptr(),
            cb_nonce: 12,
            pb_auth_data: aad_ptr,
            cb_auth_data: aad_len,
            pb_tag: tag.as_mut_ptr(),
            cb_tag: 16,
            pb_mac_context: ptr::null_mut(),
            cb_mac_context: 0,
            cb_aad: 0,
            cb_data: 0,
            dw_flags: 0,
        };
        let pt_len = u32::try_from(plaintext.len()).expect("AES-GCM plaintext exceeds u32::MAX");
        let mut ct = vec![0u8; plaintext.len()];
        let mut dummy_in = [0u8; 1];
        let mut dummy_out = [0u8; 1];
        let in_ptr = if plaintext.is_empty() { dummy_in.as_mut_ptr() } else { plaintext.as_ptr() };
        let out_ptr = if ct.is_empty() { dummy_out.as_mut_ptr() } else { ct.as_mut_ptr() };
        let mut written: u32 = 0;
        let st = unsafe {
            BCryptEncrypt(
                kg.handle,
                in_ptr,
                pt_len,
                (&mut info as *mut BcryptAuthModeInfo).cast::<c_void>(),
                ptr::null_mut(),
                0,
                out_ptr,
                pt_len,
                &mut written,
                0,
            )
        };
        assert_eq!(st, 0, "BCryptEncrypt(AES-256-GCM) failed: 0x{st:08x}");
        ct.truncate(written as usize);
        (ct, tag)
    }

    pub fn aes256_gcm_decrypt(
        key: &[u8; 32],
        nonce: &[u8; 12],
        aad: &[u8],
        ciphertext: &[u8],
        tag: &[u8; 16],
    ) -> Result<Vec<u8>, String> {
        let kg = make_aes_key(key);
        let mut nonce_buf = *nonce;
        let mut tag_buf = *tag;
        let (aad_ptr, aad_len) = if aad.is_empty() {
            (ptr::null_mut(), 0u32)
        } else {
            (
                aad.as_ptr() as *mut u8,
                u32::try_from(aad.len()).map_err(|_| "AES-GCM AAD exceeds u32::MAX".to_string())?,
            )
        };
        let mut info = BcryptAuthModeInfo {
            cb_size: std::mem::size_of::<BcryptAuthModeInfo>() as u32,
            dw_info_version: BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO_VERSION,
            pb_nonce: nonce_buf.as_mut_ptr(),
            cb_nonce: 12,
            pb_auth_data: aad_ptr,
            cb_auth_data: aad_len,
            pb_tag: tag_buf.as_mut_ptr(),
            cb_tag: 16,
            pb_mac_context: ptr::null_mut(),
            cb_mac_context: 0,
            cb_aad: 0,
            cb_data: 0,
            dw_flags: 0,
        };
        let ct_len = u32::try_from(ciphertext.len())
            .map_err(|_| "AES-GCM ciphertext exceeds u32::MAX".to_string())?;
        let mut pt = vec![0u8; ciphertext.len()];
        let mut dummy_in = [0u8; 1];
        let mut dummy_out = [0u8; 1];
        let in_ptr = if ciphertext.is_empty() { dummy_in.as_mut_ptr() } else { ciphertext.as_ptr() };
        let out_ptr = if pt.is_empty() { dummy_out.as_mut_ptr() } else { pt.as_mut_ptr() };
        let mut written: u32 = 0;
        let st = unsafe {
            BCryptDecrypt(
                kg.handle,
                in_ptr,
                ct_len,
                (&mut info as *mut BcryptAuthModeInfo).cast::<c_void>(),
                ptr::null_mut(),
                0,
                out_ptr,
                ct_len,
                &mut written,
                0,
            )
        };
        if st == STATUS_AUTH_TAG_MISMATCH {
            pt.fill(0);
            return Err("AES-256-GCM authentication tag mismatch".into());
        }
        if st != 0 {
            pt.fill(0);
            return Err(format!("BCryptDecrypt(AES-256-GCM) failed with NTSTATUS 0x{st:08x}"));
        }
        pt.truncate(written as usize);
        Ok(pt)
    }

    pub fn csprng_bytes(out: &mut [u8]) -> Result<(), String> {
        let len_u32 = u32::try_from(out.len())
            .map_err(|_| "OS CSPRNG request exceeds u32::MAX".to_string())?;
        let status = unsafe {
            BCryptGenRandom(
                ptr::null_mut(),
                out.as_mut_ptr(),
                len_u32,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(format!("OS CSPRNG BCryptGenRandom failed with NTSTATUS 0x{status:08x}"))
        }
    }

    fn ecdsa_p256_alg() -> &'static AlgProvider {
        static ALG: OnceLock<AlgProvider> = OnceLock::new();
        ALG.get_or_init(|| {
            let mut h: *mut c_void = ptr::null_mut();
            let st = unsafe {
                BCryptOpenAlgorithmProvider(&mut h, ECDSA_P256_UTF16.as_ptr(), ptr::null(), 0)
            };
            assert_eq!(st, 0, "BCryptOpenAlgorithmProvider(ECDSA_P256) failed: 0x{st:08x}");
            AlgProvider { handle: h, obj_len: 0 }
        })
    }

    struct EccKeyGuard(*mut c_void);
    impl Drop for EccKeyGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    BCryptDestroyKey(self.0);
                }
                self.0 = ptr::null_mut();
            }
        }
    }

    pub fn ecdsa_p256_generate_keypair() -> Result<([u8; 65], [u8; 96]), String> {
        let alg = ecdsa_p256_alg();
        let mut h_key: *mut c_void = ptr::null_mut();
        let st = unsafe { BCryptGenerateKeyPair(alg.handle, &mut h_key, 256, 0) };
        if st != 0 {
            return Err(format!("BCryptGenerateKeyPair(ECDSA_P256) failed: 0x{st:08x}"));
        }
        let kg = EccKeyGuard(h_key);
        let st2 = unsafe { BCryptFinalizeKeyPair(kg.0, 0) };
        if st2 != 0 {
            return Err(format!("BCryptFinalizeKeyPair(ECDSA_P256) failed: 0x{st2:08x}"));
        }
        let mut blob = [0u8; 104];
        let mut written: u32 = 0;
        let st3 = unsafe {
            BCryptExportKey(
                kg.0,
                ptr::null_mut(),
                ECCPRIVATEBLOB_UTF16.as_ptr(),
                blob.as_mut_ptr(),
                blob.len() as u32,
                &mut written,
                0,
            )
        };
        if st3 != 0 || written != 104 {
            return Err(format!("BCryptExportKey(ECCPRIVATEBLOB) failed: 0x{st3:08x}, len={written}"));
        }
        let mut priv96 = [0u8; 96];
        priv96.copy_from_slice(&blob[8..104]);
        let mut pub65 = [0u8; 65];
        pub65[0] = 0x04;
        pub65[1..65].copy_from_slice(&blob[8..72]);
        blob.fill(0);
        Ok((pub65, priv96))
    }

    pub fn ecdsa_p256_sign(priv96: &[u8; 96], message: &[u8]) -> Result<[u8; 64], String> {
        let alg = ecdsa_p256_alg();
        let mut blob = [0u8; 104];
        blob[0..4].copy_from_slice(&BCRYPT_ECDSA_PRIVATE_P256_MAGIC.to_le_bytes());
        blob[4..8].copy_from_slice(&32u32.to_le_bytes());
        blob[8..104].copy_from_slice(priv96);
        let mut h_key: *mut c_void = ptr::null_mut();
        let st = unsafe {
            BCryptImportKeyPair(
                alg.handle,
                ptr::null_mut(),
                ECCPRIVATEBLOB_UTF16.as_ptr(),
                &mut h_key,
                blob.as_mut_ptr(),
                blob.len() as u32,
                0,
            )
        };
        blob.fill(0);
        if st != 0 {
            return Err(format!("BCryptImportKeyPair(ECCPRIVATEBLOB) failed: 0x{st:08x}"));
        }
        let kg = EccKeyGuard(h_key);
        let mut digest = {
            let mut h = OsSha256::new();
            h.update(message);
            h.finalize()
        };
        let mut sig = [0u8; 64];
        let mut written: u32 = 0;
        let st2 = unsafe {
            BCryptSignHash(
                kg.0,
                ptr::null_mut(),
                digest.as_mut_ptr(),
                32,
                sig.as_mut_ptr(),
                64,
                &mut written,
                0,
            )
        };
        if st2 != 0 || written != 64 {
            return Err(format!("BCryptSignHash(ECDSA_P256) failed: 0x{st2:08x}, len={written}"));
        }
        Ok(sig)
    }

    pub fn ecdsa_p256_verify(pub65: &[u8; 65], message: &[u8], sig64: &[u8; 64]) -> Result<bool, String> {
        if pub65[0] != 0x04 {
            return Err("ECDSA P-256 public key must be uncompressed SEC1 (0x04 || X || Y)".into());
        }
        let alg = ecdsa_p256_alg();
        let mut blob = [0u8; 72];
        blob[0..4].copy_from_slice(&BCRYPT_ECDSA_PUBLIC_P256_MAGIC.to_le_bytes());
        blob[4..8].copy_from_slice(&32u32.to_le_bytes());
        blob[8..72].copy_from_slice(&pub65[1..65]);
        let mut h_key: *mut c_void = ptr::null_mut();
        let st = unsafe {
            BCryptImportKeyPair(
                alg.handle,
                ptr::null_mut(),
                ECCPUBLICBLOB_UTF16.as_ptr(),
                &mut h_key,
                blob.as_mut_ptr(),
                blob.len() as u32,
                0,
            )
        };
        if st != 0 {
            return Err(format!("BCryptImportKeyPair(ECCPUBLICBLOB) failed: 0x{st:08x}"));
        }
        let kg = EccKeyGuard(h_key);
        let mut digest = {
            let mut h = OsSha256::new();
            h.update(message);
            h.finalize()
        };
        let mut sig_buf = *sig64;
        let st2 = unsafe {
            BCryptVerifySignature(
                kg.0,
                ptr::null_mut(),
                digest.as_mut_ptr(),
                32,
                sig_buf.as_mut_ptr(),
                64,
                0,
            )
        };
        Ok(st2 == 0)
    }
}

// ─── Platform Backend: Linux / Non-macOS Unix OpenSSL EVP (`dlopen("libcrypto.so.3")`) ────

#[cfg(all(unix, not(target_os = "macos")))]
mod platform {
    use std::ffi::{c_char, c_int, c_void, CString};
    use std::io::Read;
    use std::ptr;
    use std::sync::OnceLock;

    const EVP_CTRL_GCM_SET_IVLEN: c_int = 0x09;
    const EVP_CTRL_GCM_GET_TAG: c_int = 0x10;
    const EVP_CTRL_GCM_SET_TAG: c_int = 0x11;

    struct OpenSslFns {
        evp_md_ctx_new: unsafe extern "C" fn() -> *mut c_void,
        evp_md_ctx_free: unsafe extern "C" fn(*mut c_void),
        evp_md_ctx_copy_ex: unsafe extern "C" fn(*mut c_void, *const c_void) -> c_int,
        evp_sha256: unsafe extern "C" fn() -> *const c_void,
        evp_digest_init_ex: unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void) -> c_int,
        evp_digest_update: unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> c_int,
        evp_digest_final_ex: unsafe extern "C" fn(*mut c_void, *mut u8, *mut u32) -> c_int,
        hmac: unsafe extern "C" fn(
            *const c_void,
            *const c_void,
            c_int,
            *const u8,
            usize,
            *mut u8,
            *mut u32,
        ) -> *mut u8,
        evp_cipher_ctx_new: unsafe extern "C" fn() -> *mut c_void,
        evp_cipher_ctx_free: unsafe extern "C" fn(*mut c_void),
        evp_aes_256_gcm: unsafe extern "C" fn() -> *const c_void,
        evp_encrypt_init_ex:
            unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void, *const u8, *const u8) -> c_int,
        evp_encrypt_update:
            unsafe extern "C" fn(*mut c_void, *mut u8, *mut c_int, *const u8, c_int) -> c_int,
        evp_encrypt_final_ex: unsafe extern "C" fn(*mut c_void, *mut u8, *mut c_int) -> c_int,
        evp_decrypt_init_ex:
            unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void, *const u8, *const u8) -> c_int,
        evp_decrypt_update:
            unsafe extern "C" fn(*mut c_void, *mut u8, *mut c_int, *const u8, c_int) -> c_int,
        evp_decrypt_final_ex: unsafe extern "C" fn(*mut c_void, *mut u8, *mut c_int) -> c_int,
        evp_cipher_ctx_ctrl: unsafe extern "C" fn(*mut c_void, c_int, c_int, *mut c_void) -> c_int,
        evp_pkey_ctx_new_id: unsafe extern "C" fn(c_int, *mut c_void) -> *mut c_void,
        evp_pkey_ctx_free: unsafe extern "C" fn(*mut c_void),
        evp_pkey_keygen_init: unsafe extern "C" fn(*mut c_void) -> c_int,
        evp_pkey_keygen: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> c_int,
        evp_pkey_ctx_ctrl:
            unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, c_int, *mut c_void) -> c_int,
        evp_pkey_free: unsafe extern "C" fn(*mut c_void),
        i2d_private_key: unsafe extern "C" fn(*const c_void, *mut *mut u8) -> c_int,
        d2i_private_key:
            unsafe extern "C" fn(c_int, *mut *mut c_void, *mut *const u8, std::ffi::c_long) -> *mut c_void,
        d2i_pubkey:
            unsafe extern "C" fn(*mut *mut c_void, *mut *const u8, std::ffi::c_long) -> *mut c_void,
        evp_digest_sign_init: unsafe extern "C" fn(
            *mut c_void,
            *mut *mut c_void,
            *const c_void,
            *mut c_void,
            *mut c_void,
        ) -> c_int,
        evp_digest_sign:
            unsafe extern "C" fn(*mut c_void, *mut u8, *mut usize, *const u8, usize) -> c_int,
        evp_digest_verify_init: unsafe extern "C" fn(
            *mut c_void,
            *mut *mut c_void,
            *const c_void,
            *mut c_void,
            *mut c_void,
        ) -> c_int,
        evp_digest_verify:
            unsafe extern "C" fn(*mut c_void, *const u8, usize, *const u8, usize) -> c_int,
    }

    // SAFETY: Resolved OpenSSL function pointers are immutable process-wide symbols.
    unsafe impl Send for OpenSslFns {}
    unsafe impl Sync for OpenSslFns {}

    fn load_sym<T: Copy>(handle: *mut c_void, name: &str) -> T {
        extern "C" {
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        }
        let c = CString::new(name).unwrap();
        let p = unsafe { dlsym(handle, c.as_ptr()) };
        assert!(!p.is_null(), "OpenSSL libcrypto missing required symbol: {name}");
        unsafe { std::mem::transmute_copy(&p) }
    }

    fn openssl() -> &'static OpenSslFns {
        static FNS: OnceLock<OpenSslFns> = OnceLock::new();
        FNS.get_or_init(|| {
            extern "C" {
                fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
            }
            const CANDIDATES: &[&str] = &[
                "libcrypto.so.3",
                "libcrypto.so.1.1",
                "libcrypto.so",
                "/lib/x86_64-linux-gnu/libcrypto.so.3",
                "/usr/lib/x86_64-linux-gnu/libcrypto.so.3",
                "/lib/aarch64-linux-gnu/libcrypto.so.3",
                "/usr/lib/aarch64-linux-gnu/libcrypto.so.3",
                "/lib64/libcrypto.so.3",
                "/usr/lib64/libcrypto.so.3",
            ];
            let mut h: *mut c_void = ptr::null_mut();
            for cand in CANDIDATES {
                let c = CString::new(*cand).unwrap();
                h = unsafe { dlopen(c.as_ptr(), 1 /* RTLD_LAZY */) };
                if !h.is_null() {
                    break;
                }
            }
            assert!(
                !h.is_null(),
                "OS crypto library unavailable: failed to dlopen libcrypto.so.3 or libcrypto.so.1.1"
            );
            OpenSslFns {
                evp_md_ctx_new: load_sym(h, "EVP_MD_CTX_new"),
                evp_md_ctx_free: load_sym(h, "EVP_MD_CTX_free"),
                evp_md_ctx_copy_ex: load_sym(h, "EVP_MD_CTX_copy_ex"),
                evp_sha256: load_sym(h, "EVP_sha256"),
                evp_digest_init_ex: load_sym(h, "EVP_DigestInit_ex"),
                evp_digest_update: load_sym(h, "EVP_DigestUpdate"),
                evp_digest_final_ex: load_sym(h, "EVP_DigestFinal_ex"),
                hmac: load_sym(h, "HMAC"),
                evp_cipher_ctx_new: load_sym(h, "EVP_CIPHER_CTX_new"),
                evp_cipher_ctx_free: load_sym(h, "EVP_CIPHER_CTX_free"),
                evp_aes_256_gcm: load_sym(h, "EVP_aes_256_gcm"),
                evp_encrypt_init_ex: load_sym(h, "EVP_EncryptInit_ex"),
                evp_encrypt_update: load_sym(h, "EVP_EncryptUpdate"),
                evp_encrypt_final_ex: load_sym(h, "EVP_EncryptFinal_ex"),
                evp_decrypt_init_ex: load_sym(h, "EVP_DecryptInit_ex"),
                evp_decrypt_update: load_sym(h, "EVP_DecryptUpdate"),
                evp_decrypt_final_ex: load_sym(h, "EVP_DecryptFinal_ex"),
                evp_cipher_ctx_ctrl: load_sym(h, "EVP_CIPHER_CTX_ctrl"),
                evp_pkey_ctx_new_id: load_sym(h, "EVP_PKEY_CTX_new_id"),
                evp_pkey_ctx_free: load_sym(h, "EVP_PKEY_CTX_free"),
                evp_pkey_keygen_init: load_sym(h, "EVP_PKEY_keygen_init"),
                evp_pkey_keygen: load_sym(h, "EVP_PKEY_keygen"),
                evp_pkey_ctx_ctrl: load_sym(h, "EVP_PKEY_CTX_ctrl"),
                evp_pkey_free: load_sym(h, "EVP_PKEY_free"),
                i2d_private_key: load_sym(h, "i2d_PrivateKey"),
                d2i_private_key: load_sym(h, "d2i_PrivateKey"),
                d2i_pubkey: load_sym(h, "d2i_PUBKEY"),
                evp_digest_sign_init: load_sym(h, "EVP_DigestSignInit"),
                evp_digest_sign: load_sym(h, "EVP_DigestSign"),
                evp_digest_verify_init: load_sym(h, "EVP_DigestVerifyInit"),
                evp_digest_verify: load_sym(h, "EVP_DigestVerify"),
            }
        })
    }

    pub struct OsSha256 {
        ctx: *mut c_void,
    }

    // SAFETY: Each OsSha256 exclusively owns its EVP_MD_CTX pointer.
    unsafe impl Send for OsSha256 {}

    impl Drop for OsSha256 {
        fn drop(&mut self) {
            if !self.ctx.is_null() {
                unsafe { (openssl().evp_md_ctx_free)(self.ctx) };
                self.ctx = ptr::null_mut();
            }
        }
    }

    impl Clone for OsSha256 {
        fn clone(&self) -> Self {
            let api = openssl();
            let new_ctx = unsafe { (api.evp_md_ctx_new)() };
            assert!(!new_ctx.is_null(), "EVP_MD_CTX_new returned NULL");
            let ok = unsafe { (api.evp_md_ctx_copy_ex)(new_ctx, self.ctx) };
            if ok != 1 {
                unsafe { (api.evp_md_ctx_free)(new_ctx) };
                panic!("EVP_MD_CTX_copy_ex failed");
            }
            Self { ctx: new_ctx }
        }
    }

    impl OsSha256 {
        pub fn new() -> Self {
            let api = openssl();
            let ctx = unsafe { (api.evp_md_ctx_new)() };
            assert!(!ctx.is_null(), "EVP_MD_CTX_new returned NULL");
            let ok = unsafe { (api.evp_digest_init_ex)(ctx, (api.evp_sha256)(), ptr::null_mut()) };
            if ok != 1 {
                unsafe { (api.evp_md_ctx_free)(ctx) };
                panic!("EVP_DigestInit_ex(SHA256) failed");
            }
            Self { ctx }
        }

        pub fn update(&mut self, data: &[u8]) {
            if data.is_empty() {
                return;
            }
            let api = openssl();
            let ok = unsafe { (api.evp_digest_update)(self.ctx, data.as_ptr().cast::<c_void>(), data.len()) };
            assert_eq!(ok, 1, "EVP_DigestUpdate failed");
        }

        pub fn finalize(self) -> [u8; 32] {
            let api = openssl();
            let mut out = [0u8; 32];
            let mut out_len: u32 = 0;
            let ok = unsafe { (api.evp_digest_final_ex)(self.ctx, out.as_mut_ptr(), &mut out_len) };
            assert_eq!(ok, 1, "EVP_DigestFinal_ex failed");
            assert_eq!(out_len, 32, "unexpected SHA-256 digest length: {out_len}");
            out
        }
    }

    pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
        let api = openssl();
        let mut out = [0u8; 32];
        let mut out_len: u32 = 0;
        let dummy = [0u8; 1];
        let kptr = if key.is_empty() { dummy.as_ptr() } else { key.as_ptr() };
        let klen = c_int::try_from(key.len()).expect("HMAC key exceeds c_int::MAX");
        let dptr = if data.is_empty() { dummy.as_ptr() } else { data.as_ptr() };
        let res = unsafe {
            (api.hmac)(
                (api.evp_sha256)(),
                kptr.cast::<c_void>(),
                klen,
                dptr,
                data.len(),
                out.as_mut_ptr(),
                &mut out_len,
            )
        };
        assert!(!res.is_null() && out_len == 32, "OpenSSL HMAC(SHA256) failed");
        out
    }

    struct CipherCtxGuard(*mut c_void);
    impl Drop for CipherCtxGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { (openssl().evp_cipher_ctx_free)(self.0) };
                self.0 = ptr::null_mut();
            }
        }
    }

    pub fn aes256_gcm_encrypt(
        key: &[u8; 32],
        nonce: &[u8; 12],
        aad: &[u8],
        plaintext: &[u8],
    ) -> (Vec<u8>, [u8; 16]) {
        let api = openssl();
        let ctx = CipherCtxGuard(unsafe { (api.evp_cipher_ctx_new)() });
        assert!(!ctx.0.is_null(), "EVP_CIPHER_CTX_new returned NULL");
        unsafe {
            assert_eq!((api.evp_encrypt_init_ex)(ctx.0, (api.evp_aes_256_gcm)(), ptr::null_mut(), ptr::null(), ptr::null()), 1);
            assert_eq!((api.evp_cipher_ctx_ctrl)(ctx.0, EVP_CTRL_GCM_SET_IVLEN, 12, ptr::null_mut()), 1);
            assert_eq!((api.evp_encrypt_init_ex)(ctx.0, ptr::null(), ptr::null_mut(), key.as_ptr(), nonce.as_ptr()), 1);
        }
        const CHUNK: usize = 1 << 29;
        let mut outl: c_int = 0;
        for chunk in aad.chunks(CHUNK) {
            let ok = unsafe {
                (api.evp_encrypt_update)(ctx.0, ptr::null_mut(), &mut outl, chunk.as_ptr(), chunk.len() as c_int)
            };
            assert_eq!(ok, 1, "EVP_EncryptUpdate(AAD) failed");
        }
        let mut ct = vec![0u8; plaintext.len()];
        let mut written = 0usize;
        for chunk in plaintext.chunks(CHUNK) {
            let ok = unsafe {
                (api.evp_encrypt_update)(
                    ctx.0,
                    ct[written..].as_mut_ptr(),
                    &mut outl,
                    chunk.as_ptr(),
                    chunk.len() as c_int,
                )
            };
            assert_eq!(ok, 1, "EVP_EncryptUpdate(PT) failed");
            written += outl as usize;
        }
        let mut fin = [0u8; 16];
        let mut fin_len: c_int = 0;
        assert_eq!(unsafe { (api.evp_encrypt_final_ex)(ctx.0, fin.as_mut_ptr(), &mut fin_len) }, 1);
        if fin_len > 0 {
            ct.truncate(written);
            ct.extend_from_slice(&fin[..fin_len as usize]);
        } else {
            ct.truncate(written);
        }
        let mut tag = [0u8; 16];
        assert_eq!(
            unsafe { (api.evp_cipher_ctx_ctrl)(ctx.0, EVP_CTRL_GCM_GET_TAG, 16, tag.as_mut_ptr().cast::<c_void>()) },
            1
        );
        (ct, tag)
    }

    pub fn aes256_gcm_decrypt(
        key: &[u8; 32],
        nonce: &[u8; 12],
        aad: &[u8],
        ciphertext: &[u8],
        tag: &[u8; 16],
    ) -> Result<Vec<u8>, String> {
        let api = openssl();
        let ctx = CipherCtxGuard(unsafe { (api.evp_cipher_ctx_new)() });
        if ctx.0.is_null() {
            return Err("EVP_CIPHER_CTX_new returned NULL".into());
        }
        unsafe {
            if (api.evp_decrypt_init_ex)(ctx.0, (api.evp_aes_256_gcm)(), ptr::null_mut(), ptr::null(), ptr::null()) != 1 {
                return Err("EVP_DecryptInit_ex(cipher) failed".into());
            }
            if (api.evp_cipher_ctx_ctrl)(ctx.0, EVP_CTRL_GCM_SET_IVLEN, 12, ptr::null_mut()) != 1 {
                return Err("EVP_CTRL_GCM_SET_IVLEN failed".into());
            }
            if (api.evp_decrypt_init_ex)(ctx.0, ptr::null(), ptr::null_mut(), key.as_ptr(), nonce.as_ptr()) != 1 {
                return Err("EVP_DecryptInit_ex(key/iv) failed".into());
            }
        }
        const CHUNK: usize = 1 << 29;
        let mut outl: c_int = 0;
        for chunk in aad.chunks(CHUNK) {
            if unsafe {
                (api.evp_decrypt_update)(ctx.0, ptr::null_mut(), &mut outl, chunk.as_ptr(), chunk.len() as c_int)
            } != 1
            {
                return Err("EVP_DecryptUpdate(AAD) failed".into());
            }
        }
        let mut pt = vec![0u8; ciphertext.len()];
        let mut written = 0usize;
        for chunk in ciphertext.chunks(CHUNK) {
            if unsafe {
                (api.evp_decrypt_update)(
                    ctx.0,
                    pt[written..].as_mut_ptr(),
                    &mut outl,
                    chunk.as_ptr(),
                    chunk.len() as c_int,
                )
            } != 1
            {
                pt.fill(0);
                return Err("EVP_DecryptUpdate(CT) failed".into());
            }
            written += outl as usize;
        }
        let mut tag_buf = *tag;
        if unsafe {
            (api.evp_cipher_ctx_ctrl)(ctx.0, EVP_CTRL_GCM_SET_TAG, 16, tag_buf.as_mut_ptr().cast::<c_void>())
        } != 1
        {
            pt.fill(0);
            return Err("EVP_CTRL_GCM_SET_TAG failed".into());
        }
        let mut fin = [0u8; 16];
        let mut fin_len: c_int = 0;
        let ok = unsafe { (api.evp_decrypt_final_ex)(ctx.0, fin.as_mut_ptr(), &mut fin_len) };
        if ok <= 0 {
            pt.fill(0);
            return Err("AES-256-GCM authentication tag mismatch".into());
        }
        pt.truncate(written);
        if fin_len > 0 {
            pt.extend_from_slice(&fin[..fin_len as usize]);
        }
        Ok(pt)
    }

    pub fn csprng_bytes(out: &mut [u8]) -> Result<(), String> {
        let mut f = std::fs::File::open("/dev/urandom")
            .map_err(|e| format!("OS CSPRNG /dev/urandom open failed: {e}"))?;
        f.read_exact(out)
            .map_err(|e| format!("OS CSPRNG /dev/urandom read failed: {e}"))
    }

    const EVP_PKEY_EC: c_int = 408;
    const EVP_PKEY_CTRL_EC_PARAMGEN_CURVE_NID: c_int = 0x1001;
    const EVP_PKEY_CTRL_EC_PARAM_ENC: c_int = 0x1002;
    const OPENSSL_EC_NAMED_CURVE: c_int = 1;
    const NID_X9_62_PRIME256V1: c_int = 415;

    struct PkeyGuard(*mut c_void);
    impl Drop for PkeyGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { (openssl().evp_pkey_free)(self.0) };
                self.0 = ptr::null_mut();
            }
        }
    }

    struct PkeyCtxGuard(*mut c_void);
    impl Drop for PkeyCtxGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { (openssl().evp_pkey_ctx_free)(self.0) };
                self.0 = ptr::null_mut();
            }
        }
    }

    struct MdCtxGuard(*mut c_void);
    impl Drop for MdCtxGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { (openssl().evp_md_ctx_free)(self.0) };
                self.0 = ptr::null_mut();
            }
        }
    }

    fn read_asn1_len(buf: &[u8], pos: &mut usize) -> Result<usize, String> {
        if *pos >= buf.len() {
            return Err("DER truncated length".into());
        }
        let b = buf[*pos];
        *pos += 1;
        if b < 0x80 {
            return Ok(b as usize);
        }
        let n = (b & 0x7F) as usize;
        if n == 0 || n > 4 || *pos + n > buf.len() {
            return Err("DER invalid length encoding".into());
        }
        let mut v = 0usize;
        for _ in 0..n {
            v = (v << 8) | (buf[*pos] as usize);
            *pos += 1;
        }
        Ok(v)
    }

    fn parse_sec1_ec_private_der(der: &[u8]) -> Result<([u8; 65], [u8; 96]), String> {
        let mut pos = 0usize;
        if der.get(pos) != Some(&0x30) {
            return Err("SEC1 ECPrivateKey missing SEQUENCE".into());
        }
        pos += 1;
        let seq_len = read_asn1_len(der, &mut pos)?;
        let end = (pos + seq_len).min(der.len());
        if der.get(pos) != Some(&0x02) {
            return Err("SEC1 ECPrivateKey missing version".into());
        }
        pos += 1;
        let vlen = read_asn1_len(der, &mut pos)?;
        pos += vlen;
        if der.get(pos) != Some(&0x04) {
            return Err("SEC1 ECPrivateKey missing privateKey OCTET STRING".into());
        }
        pos += 1;
        let dlen = read_asn1_len(der, &mut pos)?;
        if dlen == 0 || dlen > 32 || pos + dlen > end {
            return Err(format!("SEC1 ECPrivateKey invalid privateKey length {dlen}"));
        }
        let mut d32 = [0u8; 32];
        d32[32 - dlen..32].copy_from_slice(&der[pos..pos + dlen]);
        pos += dlen;
        let mut pub65_opt: Option<[u8; 65]> = None;
        while pos < end {
            let tag = der[pos];
            pos += 1;
            let flen = read_asn1_len(der, &mut pos)?;
            if pos + flen > end {
                return Err("SEC1 ECPrivateKey field overflow".into());
            }
            if tag == 0xA1 {
                let mut p2 = pos;
                if der.get(p2) != Some(&0x03) {
                    return Err("SEC1 [1] missing BIT STRING".into());
                }
                p2 += 1;
                let blen = read_asn1_len(der, &mut p2)?;
                if blen != 66 || der.get(p2) != Some(&0x00) || der.get(p2 + 1) != Some(&0x04) {
                    return Err(format!("SEC1 publicKey unexpected format len={blen}"));
                }
                let mut pub65 = [0u8; 65];
                pub65.copy_from_slice(&der[p2 + 1..p2 + 66]);
                pub65_opt = Some(pub65);
            }
            pos += flen;
        }
        let pub65 = pub65_opt.ok_or_else(|| "SEC1 ECPrivateKey missing [1] publicKey".to_string())?;
        let mut priv96 = [0u8; 96];
        priv96[0..64].copy_from_slice(&pub65[1..65]);
        priv96[64..96].copy_from_slice(&d32);
        d32.fill(0);
        Ok((pub65, priv96))
    }

    fn encode_sec1_ec_private_der(priv96: &[u8; 96]) -> [u8; 121] {
        let mut out = [0u8; 121];
        out[0..7].copy_from_slice(&[0x30, 0x77, 0x02, 0x01, 0x01, 0x04, 0x20]);
        out[7..39].copy_from_slice(&priv96[64..96]);
        out[39..56].copy_from_slice(&[
            0xA0, 0x0A, 0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07,
            0xA1, 0x44, 0x03, 0x42, 0x00,
        ]);
        out[56] = 0x04;
        out[57..121].copy_from_slice(&priv96[0..64]);
        out
    }

    fn der_sig_to_p1363(der: &[u8]) -> Result<[u8; 64], String> {
        let mut pos = 0usize;
        if der.get(pos) != Some(&0x30) {
            return Err("ECDSA DER sig missing SEQUENCE".into());
        }
        pos += 1;
        let _slen = read_asn1_len(der, &mut pos)?;
        let mut out = [0u8; 64];
        for comp in 0..2 {
            if der.get(pos) != Some(&0x02) {
                return Err("ECDSA DER sig missing INTEGER".into());
            }
            pos += 1;
            let ilen = read_asn1_len(der, &mut pos)?;
            if pos + ilen > der.len() {
                return Err("ECDSA DER sig truncated INTEGER".into());
            }
            let mut s = &der[pos..pos + ilen];
            pos += ilen;
            while s.len() > 32 && s[0] == 0 {
                s = &s[1..];
            }
            if s.len() > 32 {
                return Err("ECDSA DER integer > 32 bytes".into());
            }
            out[comp * 32 + (32 - s.len())..(comp + 1) * 32].copy_from_slice(s);
        }
        Ok(out)
    }

    fn p1363_sig_to_der(sig64: &[u8; 64]) -> Vec<u8> {
        let encode_int = |bytes: &[u8]| -> Vec<u8> {
            let mut i = 0;
            while i + 1 < bytes.len() && bytes[i] == 0 {
                i += 1;
            }
            let slice = &bytes[i..];
            let need_pad = (slice[0] & 0x80) != 0;
            let mut v = Vec::with_capacity(2 + slice.len() + usize::from(need_pad));
            v.push(0x02);
            v.push((slice.len() + usize::from(need_pad)) as u8);
            if need_pad {
                v.push(0x00);
            }
            v.extend_from_slice(slice);
            v
        };
        let r_der = encode_int(&sig64[0..32]);
        let s_der = encode_int(&sig64[32..64]);
        let mut out = Vec::with_capacity(2 + r_der.len() + s_der.len());
        out.push(0x30);
        out.push((r_der.len() + s_der.len()) as u8);
        out.extend_from_slice(&r_der);
        out.extend_from_slice(&s_der);
        out
    }

    pub fn ecdsa_p256_generate_keypair() -> Result<([u8; 65], [u8; 96]), String> {
        let api = openssl();
        let pctx = PkeyCtxGuard(unsafe { (api.evp_pkey_ctx_new_id)(EVP_PKEY_EC, ptr::null_mut()) });
        if pctx.0.is_null() {
            return Err("EVP_PKEY_CTX_new_id(EC) returned NULL".into());
        }
        unsafe {
            if (api.evp_pkey_keygen_init)(pctx.0) != 1 {
                return Err("EVP_PKEY_keygen_init failed".into());
            }
            if (api.evp_pkey_ctx_ctrl)(
                pctx.0,
                EVP_PKEY_EC,
                -1,
                EVP_PKEY_CTRL_EC_PARAMGEN_CURVE_NID,
                NID_X9_62_PRIME256V1,
                ptr::null_mut(),
            ) <= 0
            {
                return Err("EVP_PKEY_CTX_ctrl(P-256 curve) failed".into());
            }
            let _ = (api.evp_pkey_ctx_ctrl)(
                pctx.0,
                EVP_PKEY_EC,
                -1,
                EVP_PKEY_CTRL_EC_PARAM_ENC,
                OPENSSL_EC_NAMED_CURVE,
                ptr::null_mut(),
            );
        }
        let mut raw_pkey: *mut c_void = ptr::null_mut();
        if unsafe { (api.evp_pkey_keygen)(pctx.0, &mut raw_pkey) } != 1 || raw_pkey.is_null() {
            return Err("EVP_PKEY_keygen(P-256) failed".into());
        }
        let pkey = PkeyGuard(raw_pkey);
        let need = unsafe { (api.i2d_private_key)(pkey.0, ptr::null_mut()) };
        if need <= 0 || need > 1024 {
            return Err(format!("i2d_PrivateKey size invalid: {need}"));
        }
        let mut der = vec![0u8; need as usize];
        let mut ptr_out = der.as_mut_ptr();
        let written = unsafe { (api.i2d_private_key)(pkey.0, &mut ptr_out) };
        if written != need {
            der.fill(0);
            return Err(format!("i2d_PrivateKey write mismatch: {written} vs {need}"));
        }
        let res = parse_sec1_ec_private_der(&der);
        der.fill(0);
        res
    }

    pub fn ecdsa_p256_sign(priv96: &[u8; 96], message: &[u8]) -> Result<[u8; 64], String> {
        let api = openssl();
        let mut der = encode_sec1_ec_private_der(priv96);
        let mut ptr_in = der.as_ptr();
        let raw_pkey = unsafe {
            (api.d2i_private_key)(EVP_PKEY_EC, ptr::null_mut(), &mut ptr_in, der.len() as std::ffi::c_long)
        };
        der.fill(0);
        if raw_pkey.is_null() {
            return Err("d2i_PrivateKey(EC P-256) failed".into());
        }
        let pkey = PkeyGuard(raw_pkey);
        let mctx = MdCtxGuard(unsafe { (api.evp_md_ctx_new)() });
        if mctx.0.is_null() {
            return Err("EVP_MD_CTX_new failed".into());
        }
        if unsafe {
            (api.evp_digest_sign_init)(mctx.0, ptr::null_mut(), (api.evp_sha256)(), ptr::null_mut(), pkey.0)
        } != 1
        {
            return Err("EVP_DigestSignInit(SHA256, P-256) failed".into());
        }
        let mut sig_len: usize = 0;
        let dummy = [0u8; 1];
        let mptr = if message.is_empty() { dummy.as_ptr() } else { message.as_ptr() };
        if unsafe { (api.evp_digest_sign)(mctx.0, ptr::null_mut(), &mut sig_len, mptr, message.len()) } != 1 {
            return Err("EVP_DigestSign(size) failed".into());
        }
        let mut der_sig = vec![0u8; sig_len];
        if unsafe { (api.evp_digest_sign)(mctx.0, der_sig.as_mut_ptr(), &mut sig_len, mptr, message.len()) } != 1 {
            return Err("EVP_DigestSign failed".into());
        }
        der_sig.truncate(sig_len);
        der_sig_to_p1363(&der_sig)
    }

    pub fn ecdsa_p256_verify(pub65: &[u8; 65], message: &[u8], sig64: &[u8; 64]) -> Result<bool, String> {
        if pub65[0] != 0x04 {
            return Err("ECDSA P-256 public key must be uncompressed SEC1 (0x04 || X || Y)".into());
        }
        let api = openssl();
        let spki = super::ecdsa_p256_pubkey_to_spki_der(pub65);
        let mut ptr_in = spki.as_ptr();
        let raw_pkey = unsafe { (api.d2i_pubkey)(ptr::null_mut(), &mut ptr_in, spki.len() as std::ffi::c_long) };
        if raw_pkey.is_null() {
            return Err("d2i_PUBKEY(EC P-256) failed".into());
        }
        let pkey = PkeyGuard(raw_pkey);
        let mctx = MdCtxGuard(unsafe { (api.evp_md_ctx_new)() });
        if mctx.0.is_null() {
            return Err("EVP_MD_CTX_new failed".into());
        }
        if unsafe {
            (api.evp_digest_verify_init)(mctx.0, ptr::null_mut(), (api.evp_sha256)(), ptr::null_mut(), pkey.0)
        } != 1
        {
            return Err("EVP_DigestVerifyInit(SHA256, P-256) failed".into());
        }
        let der_sig = p1363_sig_to_der(sig64);
        let dummy = [0u8; 1];
        let mptr = if message.is_empty() { dummy.as_ptr() } else { message.as_ptr() };
        let rc = unsafe {
            (api.evp_digest_verify)(mctx.0, der_sig.as_ptr(), der_sig.len(), mptr, message.len())
        };
        Ok(rc == 1)
    }
}

// ─── Platform Backend: macOS Apple CommonCrypto (`libSystem`) ─────────────────────────────

#[cfg(target_os = "macos")]
mod platform {
    use std::ffi::c_void;
    use std::io::Read;

    const K_CC_ALG_AES: u32 = 0;
    const K_CC_HMAC_ALG_SHA256: u32 = 2;

    #[repr(C)]
    #[derive(Clone)]
    struct CcSha256Ctx {
        count: [u32; 2],
        hash: [u32; 8],
        wbuf: [u32; 16],
    }

    extern "C" {
        fn CC_SHA256_Init(c: *mut CcSha256Ctx) -> i32;
        fn CC_SHA256_Update(c: *mut CcSha256Ctx, data: *const c_void, len: u32) -> i32;
        fn CC_SHA256_Final(md: *mut u8, c: *mut CcSha256Ctx) -> i32;
        fn CCHmac(
            algorithm: u32,
            key: *const c_void,
            key_len: usize,
            data: *const c_void,
            data_len: usize,
            mac_out: *mut c_void,
        );
        fn CCCryptorGCMOneshotEncrypt(
            alg: u32,
            key: *const c_void,
            key_len: usize,
            iv: *const c_void,
            iv_len: usize,
            a_data: *const c_void,
            a_data_len: usize,
            data_in: *const c_void,
            data_in_len: usize,
            cipher_out: *mut c_void,
            tag: *mut c_void,
            tag_len: usize,
        ) -> i32;
        fn CCCryptorGCMOneshotDecrypt(
            alg: u32,
            key: *const c_void,
            key_len: usize,
            iv: *const c_void,
            iv_len: usize,
            a_data: *const c_void,
            a_data_len: usize,
            data_in: *const c_void,
            data_in_len: usize,
            data_out: *mut c_void,
            tag_in: *const c_void,
            tag_len: usize,
        ) -> i32;
    }

    #[derive(Clone)]
    pub struct OsSha256 {
        ctx: CcSha256Ctx,
    }

    impl OsSha256 {
        pub fn new() -> Self {
            let mut ctx = CcSha256Ctx { count: [0; 2], hash: [0; 8], wbuf: [0; 16] };
            let ok = unsafe { CC_SHA256_Init(&mut ctx) };
            assert_eq!(ok, 1, "CC_SHA256_Init failed");
            Self { ctx }
        }

        pub fn update(&mut self, data: &[u8]) {
            const CHUNK: usize = 1 << 30;
            for slice in data.chunks(CHUNK) {
                let ok = unsafe { CC_SHA256_Update(&mut self.ctx, slice.as_ptr().cast::<c_void>(), slice.len() as u32) };
                assert_eq!(ok, 1, "CC_SHA256_Update failed");
            }
        }

        pub fn finalize(mut self) -> [u8; 32] {
            let mut out = [0u8; 32];
            let ok = unsafe { CC_SHA256_Final(out.as_mut_ptr(), &mut self.ctx) };
            assert_eq!(ok, 1, "CC_SHA256_Final failed");
            out
        }
    }

    pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
        let mut out = [0u8; 32];
        let dummy = [0u8; 1];
        let kptr = if key.is_empty() { dummy.as_ptr() } else { key.as_ptr() };
        let dptr = if data.is_empty() { dummy.as_ptr() } else { data.as_ptr() };
        unsafe {
            CCHmac(
                K_CC_HMAC_ALG_SHA256,
                kptr.cast::<c_void>(),
                key.len(),
                dptr.cast::<c_void>(),
                data.len(),
                out.as_mut_ptr().cast::<c_void>(),
            );
        }
        out
    }

    pub fn aes256_gcm_encrypt(
        key: &[u8; 32],
        nonce: &[u8; 12],
        aad: &[u8],
        plaintext: &[u8],
    ) -> (Vec<u8>, [u8; 16]) {
        let mut ct = vec![0u8; plaintext.len()];
        let mut tag = [0u8; 16];
        let dummy = [0u8; 1];
        let mut dummy_out = [0u8; 1];
        let aad_ptr = if aad.is_empty() { dummy.as_ptr() } else { aad.as_ptr() };
        let pt_ptr = if plaintext.is_empty() { dummy.as_ptr() } else { plaintext.as_ptr() };
        let ct_ptr = if ct.is_empty() { dummy_out.as_mut_ptr() } else { ct.as_mut_ptr() };
        let st = unsafe {
            CCCryptorGCMOneshotEncrypt(
                K_CC_ALG_AES,
                key.as_ptr().cast::<c_void>(),
                32,
                nonce.as_ptr().cast::<c_void>(),
                12,
                aad_ptr.cast::<c_void>(),
                aad.len(),
                pt_ptr.cast::<c_void>(),
                plaintext.len(),
                ct_ptr.cast::<c_void>(),
                tag.as_mut_ptr().cast::<c_void>(),
                16,
            )
        };
        assert_eq!(st, 0, "CCCryptorGCMOneshotEncrypt failed with status {st}");
        (ct, tag)
    }

    pub fn aes256_gcm_decrypt(
        key: &[u8; 32],
        nonce: &[u8; 12],
        aad: &[u8],
        ciphertext: &[u8],
        tag: &[u8; 16],
    ) -> Result<Vec<u8>, String> {
        let mut pt = vec![0u8; ciphertext.len()];
        let dummy = [0u8; 1];
        let mut dummy_out = [0u8; 1];
        let aad_ptr = if aad.is_empty() { dummy.as_ptr() } else { aad.as_ptr() };
        let ct_ptr = if ciphertext.is_empty() { dummy.as_ptr() } else { ciphertext.as_ptr() };
        let pt_ptr = if pt.is_empty() { dummy_out.as_mut_ptr() } else { pt.as_mut_ptr() };
        let st = unsafe {
            CCCryptorGCMOneshotDecrypt(
                K_CC_ALG_AES,
                key.as_ptr().cast::<c_void>(),
                32,
                nonce.as_ptr().cast::<c_void>(),
                12,
                aad_ptr.cast::<c_void>(),
                aad.len(),
                ct_ptr.cast::<c_void>(),
                ciphertext.len(),
                pt_ptr.cast::<c_void>(),
                tag.as_ptr().cast::<c_void>(),
                16,
            )
        };
        if st != 0 {
            pt.fill(0);
            return Err("AES-256-GCM authentication tag mismatch".into());
        }
        Ok(pt)
    }

    pub fn csprng_bytes(out: &mut [u8]) -> Result<(), String> {
        let mut f = std::fs::File::open("/dev/urandom")
            .map_err(|e| format!("OS CSPRNG /dev/urandom open failed: {e}"))?;
        f.read_exact(out)
            .map_err(|e| format!("OS CSPRNG /dev/urandom read failed: {e}"))
    }

    pub fn ecdsa_p256_generate_keypair() -> Result<([u8; 65], [u8; 96]), String> {
        Err("OS-native ECDSA P-256 signing is currently implemented on Windows CNG and Linux OpenSSL".into())
    }

    pub fn ecdsa_p256_sign(_priv96: &[u8; 96], _message: &[u8]) -> Result<[u8; 64], String> {
        Err("OS-native ECDSA P-256 signing is currently implemented on Windows CNG and Linux OpenSSL".into())
    }

    pub fn ecdsa_p256_verify(_pub65: &[u8; 65], _message: &[u8], _sig64: &[u8; 64]) -> Result<bool, String> {
        Err("OS-native ECDSA P-256 verification is currently implemented on Windows CNG and Linux OpenSSL".into())
    }
}

// ─── Public Safe API ──────────────────────────────────────────────────────────────────────

/// Fixed 26-byte ASN.1 DER SubjectPublicKeyInfo header for uncompressed NIST P-256 (`prime256v1`).
const P256_SPKI_PREFIX: [u8; 26] = [
    0x30, 0x59, 0x30, 0x13, 0x06, 0x07, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01,
    0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07, 0x03, 0x42, 0x00,
];

/// Generate an OS-native ECDSA P-256 keypair: `(public_sec1_65B, private_xy_d_96B)`.
pub fn ecdsa_p256_generate_keypair() -> Result<([u8; 65], [u8; 96]), String> {
    platform::ecdsa_p256_generate_keypair()
}

/// Sign `message` with SHA-256 + ECDSA P-256, returning a portable 64-byte IEEE P1363 `(r || s)` signature.
pub fn ecdsa_p256_sign(priv96: &[u8; 96], message: &[u8]) -> Result<[u8; 64], String> {
    platform::ecdsa_p256_sign(priv96, message)
}

/// Verify a 64-byte IEEE P1363 `(r || s)` ECDSA P-256 signature over `SHA-256(message)`.
pub fn ecdsa_p256_verify(pub65: &[u8; 65], message: &[u8], sig64: &[u8; 64]) -> Result<bool, String> {
    platform::ecdsa_p256_verify(pub65, message, sig64)
}

/// Extract the 65-byte uncompressed SEC1 public key (`0x04 || X || Y`) from a 96-byte private key blob.
pub fn ecdsa_p256_public_from_private(priv96: &[u8; 96]) -> [u8; 65] {
    let mut pub65 = [0u8; 65];
    pub65[0] = 0x04;
    pub65[1..65].copy_from_slice(&priv96[0..64]);
    pub65
}

/// Encode a 65-byte uncompressed P-256 public key into standard 91-byte X.509 SPKI DER.
pub fn ecdsa_p256_pubkey_to_spki_der(pub65: &[u8; 65]) -> [u8; 91] {
    let mut der = [0u8; 91];
    der[0..26].copy_from_slice(&P256_SPKI_PREFIX);
    der[26..91].copy_from_slice(pub65);
    der
}

fn b64_encode(input: &[u8]) -> String {
    const TAB: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let v = (b0 << 16) | (b1 << 8) | b2;
        out.push(TAB[((v >> 18) & 63) as usize] as char);
        out.push(TAB[((v >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { TAB[((v >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TAB[(v & 63) as usize] as char } else { '=' });
    }
    out
}

fn b64_decode(input: &str) -> Result<Vec<u8>, String> {
    let mut vals: Vec<u8> = Vec::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            vals.push(64);
            continue;
        }
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(format!("invalid base64 byte 0x{b:02x}")),
        };
        vals.push(v);
    }
    if !vals.len().is_multiple_of(4) {
        return Err("base64 length must be a multiple of 4".into());
    }
    let mut out = Vec::with_capacity((vals.len() / 4) * 3);
    for q in vals.as_chunks::<4>().0 {
        if q[0] >= 64 || q[1] >= 64 {
            return Err("invalid base64 padding".into());
        }
        out.push((q[0] << 2) | (q[1] >> 4));
        if q[2] < 64 {
            out.push((q[1] << 4) | (q[2] >> 2));
            if q[3] < 64 {
                out.push((q[2] << 6) | q[3]);
            }
        }
    }
    Ok(out)
}

/// Encode a 65-byte uncompressed P-256 public key as standard `-----BEGIN PUBLIC KEY-----` PEM.
pub fn ecdsa_p256_pubkey_to_pem(pub65: &[u8; 65]) -> String {
    let der = ecdsa_p256_pubkey_to_spki_der(pub65);
    let b64 = b64_encode(&der);
    let mut pem = String::from("-----BEGIN PUBLIC KEY-----\n");
    for chunk in b64.as_bytes().chunks(64) {
        pem.push_str(std::str::from_utf8(chunk).unwrap_or(""));
        pem.push('\n');
    }
    pem.push_str("-----END PUBLIC KEY-----\n");
    pem
}

/// Parse an ECDSA P-256 public key from PEM SPKI (`-----BEGIN PUBLIC KEY-----`), raw 91-byte SPKI DER,
/// raw 65-byte SEC1, or 130-char hex string.
pub fn ecdsa_p256_parse_pubkey(raw: &[u8]) -> Result<[u8; 65], String> {
    if raw.len() == 65 && raw[0] == 0x04 {
        let mut p = [0u8; 65];
        p.copy_from_slice(raw);
        return Ok(p);
    }
    if raw.len() == 91 && raw[0..26] == P256_SPKI_PREFIX && raw[26] == 0x04 {
        let mut p = [0u8; 65];
        p.copy_from_slice(&raw[26..91]);
        return Ok(p);
    }
    let s = std::str::from_utf8(raw)
        .map_err(|_| "public key is neither raw SEC1/SPKI nor valid UTF-8".to_string())?
        .trim();
    if s.contains("-----BEGIN PUBLIC KEY-----") {
        let body: String = s
            .lines()
            .filter(|l| !l.trim().starts_with("-----"))
            .collect();
        let der = b64_decode(&body)?;
        if der.len() == 91 && der[0..26] == P256_SPKI_PREFIX && der[26] == 0x04 {
            let mut p = [0u8; 65];
            p.copy_from_slice(&der[26..91]);
            return Ok(p);
        }
        return Err(format!("PEM PUBLIC KEY is not an uncompressed NIST P-256 SPKI (len={})", der.len()));
    }
    let dec = hex_decode(s)?;
    if dec.len() == 65 && dec[0] == 0x04 {
        let mut p = [0u8; 65];
        p.copy_from_slice(&dec);
        return Ok(p);
    }
    Err("expected 65-byte uncompressed P-256 public key (PEM or 130-char hex starting with 04)".into())
}

/// Parse a 96-byte P-256 private key blob (`X(32) || Y(32) || D(32)`) from raw bytes or 192-char hex.
pub fn ecdsa_p256_parse_privkey(raw: &[u8]) -> Result<[u8; 96], String> {
    if raw.len() == 96 {
        let mut k = [0u8; 96];
        k.copy_from_slice(raw);
        return Ok(k);
    }
    let s = std::str::from_utf8(raw)
        .map_err(|_| "private key is neither 96 raw bytes nor valid UTF-8 hex".to_string())?
        .trim();
    let dec = hex_decode(s)?;
    dec.try_into()
        .map_err(|_| "P-256 private key must be 96 raw bytes or 192 hex chars".to_string())
}

/// Streaming FIPS 180-4 SHA-256 hasher backed by the OS cryptographic provider.
#[derive(Clone)]
pub struct Sha256 {
    inner: platform::OsSha256,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self { inner: platform::OsSha256::new() }
    }

    pub fn update(&mut self, data: &[u8]) {
        self.inner.update(data);
    }

    pub fn finalize(self) -> [u8; 32] {
        self.inner.finalize()
    }

    pub fn finalize_hex(self) -> String {
        hex_encode(&self.finalize())
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

pub fn sha256_hex(data: &[u8]) -> String {
    hex_encode(&sha256(data))
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

pub fn hex_decode(s: &str) -> Result<Vec<u8>, String> {
    let b = s.as_bytes();
    if (b.len() & 1) != 0 {
        return Err("odd hex length".into());
    }
    let val = |c: u8| -> Result<u8, String> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err(format!("invalid hex char {}", c as char)),
        }
    };
    let mut out = Vec::with_capacity(b.len() / 2);
    for pair in b.as_chunks::<2>().0 {
        out.push((val(pair[0])? << 4) | val(pair[1])?);
    }
    Ok(out)
}

/// Encrypt `plaintext` with NIST SP 800-38D AES-256-GCM via the OS cryptographic provider.
/// Returns `(ciphertext, tag16)`.
pub fn aes256_gcm_encrypt(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
) -> (Vec<u8>, [u8; 16]) {
    platform::aes256_gcm_encrypt(key, nonce, aad, plaintext)
}

/// Authenticated NIST SP 800-38D AES-256-GCM decryption via the OS cryptographic provider.
/// Returns `Err` if authentication tag verification fails.
pub fn aes256_gcm_decrypt(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    ciphertext: &[u8],
    tag: &[u8; 16],
) -> Result<Vec<u8>, String> {
    platform::aes256_gcm_decrypt(key, nonce, aad, ciphertext, tag)
}

/// Constant-time byte-slice comparison (prevents timing side-channels on MACs & API tokens).
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// RFC 2104 HMAC-SHA256 backed by the OS cryptographic provider.
pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    platform::hmac_sha256(key, data)
}

pub fn hmac_sha256_hex(key: &[u8], data: &[u8]) -> String {
    hex_encode(&hmac_sha256(key, data))
}

/// Fill `out` exclusively from the OS cryptographic RNG (`/dev/urandom` on Unix,
/// `BCryptGenRandom` on Windows). Never falls back to wall-clock/time seeds.
pub fn csprng_bytes(out: &mut [u8]) -> Result<(), String> {
    if out.is_empty() {
        return Ok(());
    }
    platform::csprng_bytes(out)
}

/// Fill `out` from OS CSPRNG; panics rather than silently falling back to insecure entropy.
pub fn random_bytes(out: &mut [u8]) {
    csprng_bytes(out).expect("OS CSPRNG unavailable; refusing insecure fallback");
}

/// Generate a Crockford Base32 ULID prefixed with `prefix` (e.g. `rec_` or `frm_`).
pub fn new_ulid(prefix: &str) -> String {
    const CROCKFORD: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let mut rnd = [0u8; 10];
    random_bytes(&mut rnd);
    let mut val = (ms & 0xffff_ffff_ffffu128) << 80;
    let mut r_u128 = 0u128;
    for &b in &rnd {
        r_u128 = (r_u128 << 8) | (b as u128);
    }
    val |= r_u128;
    let mut chars = [0u8; 26];
    for i in (0..26).rev() {
        chars[i] = CROCKFORD[(val & 31) as usize];
        val >>= 5;
    }
    let mut s = String::with_capacity(prefix.len() + 26);
    s.push_str(prefix);
    s.push_str(std::str::from_utf8(&chars).unwrap_or("00000000000000000000000000"));
    s
}

/// Deterministic canonical JSON (sorted object keys, compact separators, no trailing whitespace).
pub fn canonical_json(v: &JsonValue) -> String {
    let mut out = String::new();
    write_canonical(v, &mut out);
    out
}

fn write_canonical(v: &JsonValue, out: &mut String) {
    match v {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Number(n) => {
            if n.is_finite() {
                if n.fract() == 0.0 && n.abs() < 9_007_199_254_740_992.0 {
                    out.push_str(&format!("{}", *n as i64));
                } else {
                    out.push_str(&format!("{n}"));
                }
            } else {
                out.push_str("null");
            }
        }
        JsonValue::String(s) => {
            out.push_str(&escape_json_str(s));
        }
        JsonValue::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            out.push('{');
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&escape_json_str(k));
                out.push(':');
                write_canonical(val, out);
            }
            out.push('}');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn os_crypto_provider_active() {
        let name = crypto_provider_name();
        assert!(!name.is_empty());
        #[cfg(windows)]
        assert_eq!(name, "windows-cng-bcrypt");
        #[cfg(target_os = "macos")]
        assert_eq!(name, "macos-commoncrypto");
        #[cfg(all(unix, not(target_os = "macos")))]
        assert_eq!(name, "linux-openssl-evp-dlopen");
    }

    #[test]
    fn sha256_nist_kat_vectors_and_streaming_clone() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let msg = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        assert_eq!(
            sha256_hex(msg),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // Streaming + clone verification
        let mut h = Sha256::new();
        h.update(&msg[..20]);
        let mut h_clone = h.clone();
        h.update(&msg[20..]);
        h_clone.update(&msg[20..]);
        assert_eq!(
            h.finalize_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            h_clone.finalize_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn aes256_gcm_nist_kat_vectors() {
        // NIST SP 800-38D Test Case 13 (empty PT, empty AAD)
        let key0 = [0u8; 32];
        let nonce0 = [0u8; 12];
        let (ct0, tag0) = aes256_gcm_encrypt(&key0, &nonce0, &[], &[]);
        assert!(ct0.is_empty());
        assert_eq!(hex_encode(&tag0), "530f8afbc74536b9a963b4f1c4cb738b");
        assert_eq!(aes256_gcm_decrypt(&key0, &nonce0, &[], &ct0, &tag0).unwrap(), Vec::<u8>::new());

        // NIST SP 800-38D Test Case 14 (AES-256-GCM, 0-byte key, 0-byte nonce, 16-byte zero PT)
        let pt = [0u8; 16];
        let (ct, tag) = aes256_gcm_encrypt(&key0, &nonce0, &[], &pt);
        assert_eq!(hex_encode(&ct), "cea7403d4d606b6e074ec5d3baf39d18");
        assert_eq!(hex_encode(&tag), "d0d1c8a799996bf0265b98b5d48ab919");
        let dec = aes256_gcm_decrypt(&key0, &nonce0, &[], &ct, &tag).unwrap();
        assert_eq!(dec, pt);

        // NIST SP 800-38D Test Case 16 (AES-256-GCM with AAD + 60-byte PT)
        let key16: [u8; 32] = hex_decode("feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308")
            .unwrap()
            .try_into()
            .unwrap();
        let iv16: [u8; 12] = hex_decode("cafebabefacedbaddecaf888")
            .unwrap()
            .try_into()
            .unwrap();
        let aad16 = hex_decode("feedfacedeadbeeffeedfacedeadbeefabaddad2").unwrap();
        let pt16 = hex_decode(
            "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39",
        )
        .unwrap();
        let (ct16, tag16) = aes256_gcm_encrypt(&key16, &iv16, &aad16, &pt16);
        assert_eq!(
            hex_encode(&ct16),
            "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662"
        );
        assert_eq!(hex_encode(&tag16), "76fc6ece0f4e1768cddf8853bb2d551b");
        assert_eq!(aes256_gcm_decrypt(&key16, &iv16, &aad16, &ct16, &tag16).unwrap(), pt16);
        // Flip 1 bit in CT -> MUST fail auth!
        let mut bad_ct = ct16.clone();
        bad_ct[0] ^= 1;
        assert!(aes256_gcm_decrypt(&key16, &iv16, &aad16, &bad_ct, &tag16).is_err());
        // Flip 1 bit in AAD -> MUST fail auth!
        let mut bad_aad = aad16.clone();
        bad_aad[0] ^= 1;
        assert!(aes256_gcm_decrypt(&key16, &iv16, &bad_aad, &ct16, &tag16).is_err());
        // Flip 1 bit in tag -> MUST fail auth!
        let mut bad_tag = tag16;
        bad_tag[15] ^= 1;
        assert!(aes256_gcm_decrypt(&key16, &iv16, &aad16, &ct16, &bad_tag).is_err());
    }

    #[test]
    fn ulid_format_valid() {
        let id = new_ulid("rec_");
        assert_eq!(id.len(), 30);
        assert!(id.starts_with("rec_"));
    }

    #[test]
    fn hmac_sha256_rfc4231_vectors_and_ct_eq() {
        // RFC 4231 Test Case 1
        let k1 = [0x0bu8; 20];
        assert_eq!(
            hmac_sha256_hex(&k1, b"Hi There"),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        // RFC 4231 Test Case 2
        assert_eq!(
            hmac_sha256_hex(b"Jefe", b"what do ya want for nothing?"),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        // RFC 4231 Test Case 6 (131-byte key > 64B SHA-256 block size)
        let k6 = [0xaau8; 131];
        assert_eq!(
            hmac_sha256_hex(&k6, b"Test Using Larger Than Block-Size Key - Hash Key First"),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
        // Empty key + empty message
        assert_eq!(
            hmac_sha256_hex(b"", b""),
            "b613679a0814d9ec772f95d778c35fc5ff1697c493715653c6c712144292c5ad"
        );
        assert!(ct_eq(b"secret-token", b"secret-token"));
        assert!(!ct_eq(b"secret-token", b"secret-tokeN"));
        assert!(!ct_eq(b"short", b"longer"));

        let mut buf = [0u8; 32];
        csprng_bytes(&mut buf).unwrap();
        assert_ne!(buf, [0u8; 32]);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn ecdsa_p256_sign_verify_pem_and_tamper_rejection() {
        let (pub65, priv96) = ecdsa_p256_generate_keypair().unwrap();
        assert_eq!(pub65[0], 0x04);
        assert_eq!(ecdsa_p256_public_from_private(&priv96), pub65);

        let pem = ecdsa_p256_pubkey_to_pem(&pub65);
        assert!(pem.starts_with("-----BEGIN PUBLIC KEY-----\n"));
        let parsed_pem = ecdsa_p256_parse_pubkey(pem.as_bytes()).unwrap();
        assert_eq!(parsed_pem, pub65);
        let parsed_hex = ecdsa_p256_parse_pubkey(hex_encode(&pub65).as_bytes()).unwrap();
        assert_eq!(parsed_hex, pub65);

        let msg = b"cocoon-checkpoint/3|42|43|abcdef0123456789|1733660000000";
        let sig = ecdsa_p256_sign(&priv96, msg).unwrap();
        assert!(ecdsa_p256_verify(&pub65, msg, &sig).unwrap());

        assert!(!ecdsa_p256_verify(&pub65, b"cocoon-checkpoint/3|42|43|abcdef0123456788|1733660000000", &sig).unwrap());
        let mut bad_sig = sig;
        bad_sig[0] ^= 0x01;
        assert!(!ecdsa_p256_verify(&pub65, msg, &bad_sig).unwrap());
        let (other_pub, _) = ecdsa_p256_generate_keypair().unwrap();
        assert!(!ecdsa_p256_verify(&other_pub, msg, &sig).unwrap());
    }
}
