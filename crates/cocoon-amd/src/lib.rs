//! Product Line 2: **`cocoon-amd`** — AMD Enterprise & Workstation Backend (CDNA3 MI300X, CDNA4 MI355X, RDNA3/4).
//!
//! Zero-dependency dynamic probe of `amdhip64.dll` / `libamdhip64.so`.

use cocoon_core::{BackendError, CocoonBackend, DeviceCapabilities, KernelStats, ProductLine};
use cocoon_format::{StratumATensor, TcaTbeTensor};
use std::ffi::{c_char, c_void, CString};

pub struct CocoonAmdBackend {
    handle: *mut c_void,
    caps: DeviceCapabilities,
}

unsafe impl Send for CocoonAmdBackend {}
unsafe impl Sync for CocoonAmdBackend {}

impl Drop for CocoonAmdBackend {
    fn drop(&mut self) {
        if self.handle.is_null() {
            return;
        }
        #[cfg(windows)]
        unsafe {
            extern "system" {
                fn FreeLibrary(h: *mut c_void) -> i32;
            }
            FreeLibrary(self.handle);
        }
        #[cfg(not(windows))]
        unsafe {
            extern "C" {
                fn dlclose(h: *mut c_void) -> i32;
            }
            dlclose(self.handle);
        }
    }
}

impl CocoonAmdBackend {
    pub fn probe() -> Result<Self, BackendError> {
        let lib_name = if cfg!(windows) {
            "amdhip64.dll"
        } else {
            "libamdhip64.so"
        };
        let cname = CString::new(lib_name).unwrap();
        #[cfg(windows)]
        let h = unsafe {
            extern "system" {
                fn LoadLibraryA(name: *const c_char) -> *mut c_void;
            }
            LoadLibraryA(cname.as_ptr())
        };
        #[cfg(not(windows))]
        let h = unsafe {
            extern "C" {
                fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
            }
            dlopen(cname.as_ptr(), 1)
        };
        if h.is_null() {
            return Err(BackendError::Unavailable(format!(
                "AMD ROCm/HIP runtime ({lib_name}) not present"
            )));
        }
        Ok(Self {
            handle: h,
            caps: DeviceCapabilities {
                product_line: ProductLine::CocoonAmd,
                name: "AMD ROCm/HIP Device (Wave64)".into(),
                total_memory_bytes: 0,
                compute_capability: (0, 0),
                supports_fp4: true,
                supports_tma: false,
                driver_version: "unknown".into(),
                cuda_driver_api: "rocm".into(),
            },
        })
    }
}

impl CocoonBackend for CocoonAmdBackend {
    fn capabilities(&self) -> &DeviceCapabilities {
        &self.caps
    }

    fn run_stratum_a_gemv(
        &self,
        _weights: &StratumATensor,
        _x: &[f32],
        _iters: usize,
    ) -> Result<(Vec<f32>, KernelStats), BackendError> {
        Err(BackendError::Unavailable(
            "cocoon-amd Wave64 Stratum A kernel scheduled for Milestone 2".into(),
        ))
    }

    fn run_stratum_b_zip_gemm(
        &self,
        _weights: &TcaTbeTensor,
        _x_batch: &[f32],
        _batch_k: usize,
        _iters: usize,
    ) -> Result<(Vec<f32>, KernelStats), BackendError> {
        Err(BackendError::Unavailable(
            "cocoon-amd Wave64 TCA-TBE ZipGEMM scheduled for Milestone 2".into(),
        ))
    }
}
