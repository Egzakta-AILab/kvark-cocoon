//! Zero-dependency pure-Rust dynamic NVIDIA CUDA Driver API loader (`nvcuda.dll` / `libcuda.so.1`).
//!
//! Includes full **Async CUDA Streams (`cuStreamCreate`, `cuStreamWaitEvent`)** and
//! **Page-Locked Pinned Host Memory (`cuMemHostAlloc`, `cuMemcpyHtoDAsync_v2`)** for
//! overlapping PCIe Stratum B expert DMA with Blackwell SM120 compute!

use cocoon_core::BackendError;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr;

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuDevicePtr = u64;

macro_rules! define_cu_handle {
    ($name:ident) => {
        #[repr(transparent)]
        #[derive(Copy, Clone, Debug, PartialEq, Eq)]
        pub struct $name(pub *mut c_void);
        impl $name {
            #[inline]
            pub const fn null() -> Self {
                Self(ptr::null_mut())
            }
            #[inline]
            pub fn is_null(self) -> bool {
                self.0.is_null()
            }
        }
        impl Default for $name {
            #[inline]
            fn default() -> Self {
                Self::null()
            }
        }
        unsafe impl Send for $name {}
        unsafe impl Sync for $name {}
    };
}

define_cu_handle!(CuContext);
define_cu_handle!(CuModule);
define_cu_handle!(CuFunction);
define_cu_handle!(CuStream);
define_cu_handle!(CuEvent);
define_cu_handle!(CuGraph);
define_cu_handle!(CuGraphExec);

pub const CUDA_SUCCESS: CuResult = 0;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_INTEGRATED: c_int = 18;
pub const CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY: c_int = 19;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;
pub const CU_MEMHOSTREGISTER_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTREGISTER_DEVICEMAP: c_uint = 0x02;
pub const CU_JIT_INFO_LOG_BUFFER: c_int = 3;
pub const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
pub const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
pub const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;
pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 2;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_uint = 1;
/// Hopper+ (SM90/SM100/SM120) Programmatic Dependent Launch attribute ID (`cuda.h`).
pub const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: u32 = 6;
/// CUDA Driver P2P attributes (`cuda.h`, `CUdevice_P2PAttribute`).
pub const CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK: c_int = 1;
pub const CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED: c_int = 2;
pub const CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED: c_int = 3;
/// `CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS` (`cuda.h`).
pub const CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS: c_uint = 0x1;

/// Opaque 64-byte CUDA Driver IPC memory handle (`CUipcMemHandle`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CuIpcMemHandle {
    pub reserved: [u8; 64],
}

impl Default for CuIpcMemHandle {
    fn default() -> Self {
        Self { reserved: [0u8; 64] }
    }
}

/// Opaque 128-byte Hopper+ TMA Tensor Map descriptor (`CUtensorMap`, 64-byte aligned).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct CuTensorMap {
    pub opaque: [u64; 16],
}

impl Default for CuTensorMap {
    fn default() -> Self {
        Self { opaque: [0u64; 16] }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CuLaunchAttribute {
    pub id: u32,
    pub pad: [u8; 4],
    pub value: [u64; 8],
}

#[repr(C)]
pub struct CuLaunchConfig {
    pub grid_dim_x: u32,
    pub grid_dim_y: u32,
    pub grid_dim_z: u32,
    pub block_dim_x: u32,
    pub block_dim_y: u32,
    pub block_dim_z: u32,
    pub shared_mem_bytes: u32,
    pub h_stream: CuStream,
    pub attrs: *mut CuLaunchAttribute,
    pub num_attrs: u32,
}

type FnCuInit = unsafe extern "C" fn(c_uint) -> CuResult;
type FnCuDriverGetVersion = unsafe extern "C" fn(*mut c_int) -> CuResult;
type FnCuDeviceGetCount = unsafe extern "C" fn(*mut c_int) -> CuResult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult;
type FnCuDeviceTotalMem = unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult;
type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult;
type FnCuCtxCreate = unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult;
type FnCuCtxDestroy = unsafe extern "C" fn(CuContext) -> CuResult;
type FnCuCtxSynchronize = unsafe extern "C" fn() -> CuResult;
type FnCuMemAlloc = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
type FnCuMemFree = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
type FnCuMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult;
type FnCuMemHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult;
type FnCuMemFreeHost = unsafe extern "C" fn(*mut c_void) -> CuResult;
type FnCuMemHostRegister = unsafe extern "C" fn(*mut c_void, usize, c_uint) -> CuResult;
type FnCuMemHostUnregister = unsafe extern "C" fn(*mut c_void) -> CuResult;
type FnCuMemHostGetDevicePointer =
    unsafe extern "C" fn(*mut CuDevicePtr, *mut c_void, c_uint) -> CuResult;
type FnCuMemcpyHtoD = unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
type FnCuMemcpyHtoDAsync =
    unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult;
type FnCuMemcpyDtoHAsync =
    unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult;
type FnCuMemcpyDtoDAsync =
    unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult;
type FnCuMemsetD8Async = unsafe extern "C" fn(CuDevicePtr, u8, usize, CuStream) -> CuResult;
type FnCuStreamCreate = unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult;
type FnCuStreamCreateWithPriority =
    unsafe extern "C" fn(*mut CuStream, c_uint, c_int) -> CuResult;
type FnCuCtxGetStreamPriorityRange = unsafe extern "C" fn(*mut c_int, *mut c_int) -> CuResult;
type FnCuStreamDestroy = unsafe extern "C" fn(CuStream) -> CuResult;
type FnCuStreamSynchronize = unsafe extern "C" fn(CuStream) -> CuResult;
type FnCuStreamQuery = unsafe extern "C" fn(CuStream) -> CuResult;
type FnCuStreamWaitEvent = unsafe extern "C" fn(CuStream, CuEvent, c_uint) -> CuResult;
type FnCuModuleLoadDataEx = unsafe extern "C" fn(
    *mut CuModule,
    *const c_void,
    c_uint,
    *mut c_int,
    *mut *mut c_void,
) -> CuResult;
type FnCuModuleUnload = unsafe extern "C" fn(CuModule) -> CuResult;
type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type FnCuFuncSetAttribute = unsafe extern "C" fn(CuFunction, c_int, c_int) -> CuResult;
type FnCuFuncGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CuFunction) -> CuResult;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CuFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
type FnCuLaunchKernelEx = unsafe extern "C" fn(
    *const CuLaunchConfig,
    CuFunction,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
type FnCuTensorMapEncodeTiled = unsafe extern "C" fn(
    *mut CuTensorMap,
    c_uint,
    c_uint,
    *mut c_void,
    *const u64,
    *const u64,
    *const c_uint,
    *const c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
) -> CuResult;
type FnCuEventCreate = unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult;
type FnCuEventDestroy = unsafe extern "C" fn(CuEvent) -> CuResult;
type FnCuEventRecord = unsafe extern "C" fn(CuEvent, CuStream) -> CuResult;
type FnCuEventSynchronize = unsafe extern "C" fn(CuEvent) -> CuResult;
type FnCuEventQuery = unsafe extern "C" fn(CuEvent) -> CuResult;
type FnCuEventElapsedTime = unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> CuResult;
type FnCuStreamBeginCapture = unsafe extern "C" fn(CuStream, c_uint) -> CuResult;
type FnCuStreamEndCapture = unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult;
type FnCuGraphInstantiateWithFlags =
    unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult;
type FnCuGraphLaunch = unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult;
type FnCuGraphDestroy = unsafe extern "C" fn(CuGraph) -> CuResult;
type FnCuGraphExecDestroy = unsafe extern "C" fn(CuGraphExec) -> CuResult;
type FnCuDeviceCanAccessPeer = unsafe extern "C" fn(*mut c_int, CuDevice, CuDevice) -> CuResult;
type FnCuDeviceGetP2PAttribute =
    unsafe extern "C" fn(*mut c_int, c_int, CuDevice, CuDevice) -> CuResult;
type FnCuCtxEnablePeerAccess = unsafe extern "C" fn(CuContext, c_uint) -> CuResult;
type FnCuMemcpyPeerAsync = unsafe extern "C" fn(
    CuDevicePtr,
    CuContext,
    CuDevicePtr,
    CuContext,
    usize,
    CuStream,
) -> CuResult;
type FnCuIpcGetMemHandle = unsafe extern "C" fn(*mut CuIpcMemHandle, CuDevicePtr) -> CuResult;
type FnCuIpcOpenMemHandle =
    unsafe extern "C" fn(*mut CuDevicePtr, CuIpcMemHandle, c_uint) -> CuResult;
type FnCuIpcCloseMemHandle = unsafe extern "C" fn(CuDevicePtr) -> CuResult;

struct DynLib {
    handle: *mut c_void,
}

unsafe impl Send for DynLib {}
unsafe impl Sync for DynLib {}

impl DynLib {
    #[cfg(windows)]
    fn open(name: &str) -> Result<Self, BackendError> {
        extern "system" {
            fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
        }
        let c = CString::new(name).unwrap();
        let h = unsafe { LoadLibraryA(c.as_ptr()) };
        if h.is_null() {
            return Err(BackendError::Unavailable(format!(
                "LoadLibraryA({name}) failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(Self { handle: h })
    }

    #[cfg(not(windows))]
    fn open(name: &str) -> Result<Self, BackendError> {
        extern "C" {
            fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        }
        let c = CString::new(name).unwrap();
        let h = unsafe { dlopen(c.as_ptr(), 1) };
        if h.is_null() {
            return Err(BackendError::Unavailable(format!("dlopen({name}) failed")));
        }
        Ok(Self { handle: h })
    }

    #[cfg(windows)]
    unsafe fn sym<T: Copy>(&self, name: &str) -> Result<T, BackendError> {
        extern "system" {
            fn GetProcAddress(hmodule: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        }
        let c = CString::new(name).unwrap();
        let p = GetProcAddress(self.handle, c.as_ptr());
        if p.is_null() {
            return Err(BackendError::Device(format!("missing CUDA symbol {name}")));
        }
        Ok(std::mem::transmute_copy(&p))
    }

    #[cfg(not(windows))]
    unsafe fn sym<T: Copy>(&self, name: &str) -> Result<T, BackendError> {
        extern "C" {
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        }
        let c = CString::new(name).unwrap();
        let p = dlsym(self.handle, c.as_ptr());
        if p.is_null() {
            return Err(BackendError::Device(format!("missing CUDA symbol {name}")));
        }
        Ok(std::mem::transmute_copy(&p))
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        if self.handle.is_null() {
            return;
        }
        #[cfg(windows)]
        unsafe {
            extern "system" {
                fn FreeLibrary(hmodule: *mut c_void) -> c_int;
            }
            FreeLibrary(self.handle);
        }
        #[cfg(not(windows))]
        unsafe {
            extern "C" {
                fn dlclose(handle: *mut c_void) -> c_int;
            }
            dlclose(self.handle);
        }
    }
}

pub struct CudaDriver {
    _lib: DynLib,
    _cu_init: FnCuInit,
    cu_driver_get_version: Option<FnCuDriverGetVersion>,
    cu_device_get_count: FnCuDeviceGetCount,
    cu_device_get: FnCuDeviceGet,
    cu_device_get_name: FnCuDeviceGetName,
    cu_device_total_mem: FnCuDeviceTotalMem,
    cu_device_get_attribute: FnCuDeviceGetAttribute,
    cu_ctx_create: FnCuCtxCreate,
    cu_ctx_destroy: FnCuCtxDestroy,
    cu_ctx_synchronize: FnCuCtxSynchronize,
    cu_mem_alloc: FnCuMemAlloc,
    cu_mem_free: FnCuMemFree,
    cu_mem_get_info: FnCuMemGetInfo,
    cu_mem_host_alloc: FnCuMemHostAlloc,
    cu_mem_free_host: FnCuMemFreeHost,
    cu_mem_host_register: FnCuMemHostRegister,
    cu_mem_host_unregister: FnCuMemHostUnregister,
    cu_mem_host_get_device_pointer: Option<FnCuMemHostGetDevicePointer>,
    cu_memcpy_htod: FnCuMemcpyHtoD,
    cu_memcpy_dtoh: FnCuMemcpyDtoH,
    cu_memcpy_htod_async: FnCuMemcpyHtoDAsync,
    cu_memcpy_dtoh_async: FnCuMemcpyDtoHAsync,
    cu_memcpy_dtod_async: FnCuMemcpyDtoDAsync,
    cu_memset_d8_async: FnCuMemsetD8Async,
    cu_stream_create: FnCuStreamCreate,
    cu_stream_create_with_priority: Option<FnCuStreamCreateWithPriority>,
    cu_ctx_get_stream_priority_range: Option<FnCuCtxGetStreamPriorityRange>,
    cu_stream_destroy: FnCuStreamDestroy,
    cu_stream_synchronize: FnCuStreamSynchronize,
    cu_stream_query: Option<FnCuStreamQuery>,
    cu_stream_wait_event: FnCuStreamWaitEvent,
    cu_module_load_data_ex: FnCuModuleLoadDataEx,
    cu_module_unload: FnCuModuleUnload,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_func_set_attribute: Option<FnCuFuncSetAttribute>,
    cu_func_get_attribute: Option<FnCuFuncGetAttribute>,
    cu_launch_kernel: FnCuLaunchKernel,
    cu_launch_kernel_ex: Option<FnCuLaunchKernelEx>,
    cu_tensor_map_encode_tiled: Option<FnCuTensorMapEncodeTiled>,
    pdl_enabled: bool,
    pdl_wait_funcs: std::collections::HashSet<usize>,
    launch_count: std::sync::atomic::AtomicU64,
    func_names: std::sync::Mutex<std::collections::HashMap<usize, String>>,
    trace_active: std::sync::atomic::AtomicBool,
    trace_records: std::sync::Mutex<Vec<(usize, u32, u32, u32, u32, CuEvent, CuEvent)>>,
    cu_event_create: FnCuEventCreate,
    cu_event_destroy: FnCuEventDestroy,
    cu_event_record: FnCuEventRecord,
    cu_event_synchronize: FnCuEventSynchronize,
    cu_event_query: Option<FnCuEventQuery>,
    cu_event_elapsed_time: FnCuEventElapsedTime,
    cu_stream_begin_capture: Option<FnCuStreamBeginCapture>,
    cu_stream_end_capture: Option<FnCuStreamEndCapture>,
    cu_graph_instantiate_with_flags: Option<FnCuGraphInstantiateWithFlags>,
    cu_graph_launch: Option<FnCuGraphLaunch>,
    cu_graph_destroy: Option<FnCuGraphDestroy>,
    cu_graph_exec_destroy: Option<FnCuGraphExecDestroy>,
    cu_device_can_access_peer: Option<FnCuDeviceCanAccessPeer>,
    cu_device_get_p2p_attribute: Option<FnCuDeviceGetP2PAttribute>,
    cu_ctx_enable_peer_access: Option<FnCuCtxEnablePeerAccess>,
    cu_memcpy_peer_async: Option<FnCuMemcpyPeerAsync>,
    cu_ipc_get_mem_handle: Option<FnCuIpcGetMemHandle>,
    cu_ipc_open_mem_handle: Option<FnCuIpcOpenMemHandle>,
    cu_ipc_close_mem_handle: Option<FnCuIpcCloseMemHandle>,
}

unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

fn check(res: CuResult, ctx: &str) -> Result<(), BackendError> {
    if res == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(BackendError::Device(format!(
            "{ctx} failed with CUDA error code {res}"
        )))
    }
}

/// Page-locked (pinned) host memory buffer enabling full-speed async PCIe DMA!
pub struct PinnedHostBuf {
    ptr: *mut u8,
    len: usize,
    dev_ptr: CuDevicePtr,
    free_fn: FnCuMemFreeHost,
}

unsafe impl Send for PinnedHostBuf {}
unsafe impl Sync for PinnedHostBuf {}

impl PinnedHostBuf {
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    pub fn as_ptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }

    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr as *mut c_void
    }

    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn dev_ptr(&self) -> CuDevicePtr {
        self.dev_ptr
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.free_fn)(self.ptr as *mut c_void);
            }
        }
    }
}

/// Page-aligned OS host memory slab (`VirtualAlloc` on Windows, `mmap` on Unix) that can be
/// page-locked in-place via `cuMemHostRegister_v2` for **ZERO-COPY direct PCIe HtoD DMA**
/// (`17.6+ GB/s`, 0% CPU `memcpy`)!
///
/// Safety: if `is_registered()` is true, caller MUST call `unregister(&drv)` before dropping
/// the slab or destroying the CUDA context.
pub struct AlignedHostSlab {
    ptr: *mut u8,
    len: usize,
    registered: bool,
    dev_ptr: CuDevicePtr,
    cuda_free_fn: Option<FnCuMemFreeHost>,
}

unsafe impl Send for AlignedHostSlab {}
unsafe impl Sync for AlignedHostSlab {}

impl AlignedHostSlab {
    #[cfg(windows)]
    pub fn alloc(bytes: usize) -> Result<Self, BackendError> {
        extern "system" {
            fn VirtualAlloc(
                lp_address: *mut c_void,
                dw_size: usize,
                fl_allocation_type: u32,
                fl_protect: u32,
            ) -> *mut c_void;
        }
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_RESERVE: u32 = 0x2000;
        const PAGE_READWRITE: u32 = 0x04;
        let alloc_bytes = bytes.max(4096);
        let p = unsafe { VirtualAlloc(ptr::null_mut(), alloc_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        if p.is_null() {
            return Err(BackendError::Device(format!(
                "VirtualAlloc({alloc_bytes} bytes) failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(Self {
            ptr: p as *mut u8,
            len: bytes,
            registered: false,
            dev_ptr: 0,
            cuda_free_fn: None,
        })
    }

    #[cfg(not(windows))]
    pub fn alloc(bytes: usize) -> Result<Self, BackendError> {
        extern "C" {
            fn mmap(
                addr: *mut c_void,
                length: usize,
                prot: c_int,
                flags: c_int,
                fd: c_int,
                offset: isize,
            ) -> *mut c_void;
        }
        const PROT_READ: c_int = 1;
        const PROT_WRITE: c_int = 2;
        const MAP_PRIVATE: c_int = 0x02;
        #[cfg(target_os = "macos")]
        const MAP_ANON: c_int = 0x1000;
        #[cfg(not(target_os = "macos"))]
        const MAP_ANON: c_int = 0x20;
        let alloc_bytes = bytes.max(4096);
        let p = unsafe {
            mmap(
                ptr::null_mut(),
                alloc_bytes,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANON,
                -1,
                0,
            )
        };
        if p.is_null() || p == (!0usize as *mut c_void) {
            return Err(BackendError::Device(format!(
                "mmap({alloc_bytes} bytes) failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(Self {
            ptr: p as *mut u8,
            len: bytes,
            registered: false,
            dev_ptr: 0,
            cuda_free_fn: None,
        })
    }

    /// Allocate native CUDA page-locked + DEVICEMAP host memory via `cuMemHostAlloc(DEVICEMAP)`.
    /// Delivers ~23% higher PCIe HtoD DMA bandwidth on Windows WDDM (~24.0 GB/s vs ~19.4 GB/s
    /// for `VirtualAlloc` + `cuMemHostRegister_v2`) while keeping a normal CPU pointer and GPU UVA ptr.
    pub fn alloc_pinned_mapped(drv: &CudaDriver, bytes: usize) -> Result<Self, BackendError> {
        let mut p = ptr::null_mut();
        let alloc_bytes = bytes.max(4096);
        check(
            unsafe { (drv.cu_mem_host_alloc)(&mut p, alloc_bytes, CU_MEMHOSTALLOC_DEVICEMAP) },
            "cuMemHostAlloc(DEVICEMAP)",
        )?;
        let dev_ptr = unsafe { drv.host_get_device_pointer(p) }.unwrap_or(0);
        Ok(Self {
            ptr: p as *mut u8,
            len: bytes,
            registered: true,
            dev_ptr,
            cuda_free_fn: Some(drv.cu_mem_free_host),
        })
    }

    /// Attempt to page-lock this slab in-place for zero-copy direct PCIe DMA and GPU UVA mapping.
    /// First requests `CU_MEMHOSTREGISTER_DEVICEMAP` so GPU kernels can read cold slots directly
    /// via `dev_ptr()` inside captured CUDA graphs; falls back to DMA-only pinning if rejected.
    pub fn try_register(&mut self, drv: &CudaDriver) -> bool {
        if self.registered || self.len == 0 || self.ptr.is_null() {
            return self.registered;
        }
        if unsafe {
            drv.host_register_flags(
                self.ptr as *mut c_void,
                self.len,
                CU_MEMHOSTREGISTER_DEVICEMAP,
            )
        }
        .is_ok()
        {
            self.registered = true;
            self.dev_ptr = unsafe { drv.host_get_device_pointer(self.ptr as *mut c_void) }
                .unwrap_or(0);
            return true;
        }
        if unsafe { drv.host_register(self.ptr as *mut c_void, self.len) }.is_ok() {
            self.registered = true;
            self.dev_ptr = 0;
            true
        } else {
            false
        }
    }

    /// Unregister page-locked CUDA mapping (or free native `cuMemHostAlloc` slab) BEFORE
    /// destroying the CUDA context.
    pub fn unregister(&mut self, drv: &CudaDriver) {
        if let Some(free_fn) = self.cuda_free_fn.take() {
            if !self.ptr.is_null() {
                unsafe {
                    let _ = free_fn(self.ptr as *mut c_void);
                }
                self.ptr = ptr::null_mut();
            }
            self.registered = false;
            self.dev_ptr = 0;
            return;
        }
        if self.registered && !self.ptr.is_null() {
            unsafe {
                drv.host_unregister(self.ptr as *mut c_void);
            }
            self.registered = false;
            self.dev_ptr = 0;
        }
    }

    #[inline]
    pub fn is_registered(&self) -> bool {
        self.registered
    }

    #[inline]
    pub fn dev_ptr(&self) -> CuDevicePtr {
        self.dev_ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    /// Raw mutable base pointer without forming a `&mut [u8]` over the whole slab,
    /// enabling sound concurrent writes to disjoint per-slot regions.
    #[inline]
    pub fn raw_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }

    /// Execute `f` on a disjoint `&mut [u8]` subrange `[off..off + len]` while other slots may be in flight.
    ///
    /// # Safety
    /// Caller must ensure `[off..off + len]` is in bounds and does not alias any concurrent access.
    #[inline]
    pub unsafe fn with_disjoint_mut_slice<R, F: FnOnce(&mut [u8]) -> R>(
        &self,
        off: usize,
        len: usize,
        f: F,
    ) -> R {
        debug_assert!(off + len <= self.len);
        let slice = std::slice::from_raw_parts_mut(self.ptr.add(off), len);
        f(slice)
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedHostSlab {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        if let Some(free_fn) = self.cuda_free_fn.take() {
            unsafe {
                let _ = free_fn(self.ptr as *mut c_void);
            }
            self.ptr = ptr::null_mut();
            return;
        }
        #[cfg(windows)]
        unsafe {
            extern "system" {
                fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> c_int;
            }
            const MEM_RELEASE: u32 = 0x8000;
            let _ = VirtualFree(self.ptr as *mut c_void, 0, MEM_RELEASE);
        }
        #[cfg(not(windows))]
        unsafe {
            extern "C" {
                fn munmap(addr: *mut c_void, length: usize) -> c_int;
            }
            let _ = munmap(self.ptr as *mut c_void, self.len.max(4096));
        }
        self.ptr = ptr::null_mut();
    }
}

impl CudaDriver {
    pub fn load() -> Result<Self, BackendError> {
        let lib_name = if cfg!(windows) {
            "nvcuda.dll"
        } else {
            "libcuda.so.1"
        };
        let lib = DynLib::open(lib_name)?;
        unsafe {
            let cu_init: FnCuInit = lib.sym("cuInit")?;
            let cu_driver_get_version: Option<FnCuDriverGetVersion> =
                lib.sym("cuDriverGetVersion").ok();
            let cu_device_get_count: FnCuDeviceGetCount = lib.sym("cuDeviceGetCount")?;
            let cu_device_get: FnCuDeviceGet = lib.sym("cuDeviceGet")?;
            let cu_device_get_name: FnCuDeviceGetName = lib.sym("cuDeviceGetName")?;
            let cu_device_total_mem: FnCuDeviceTotalMem = lib.sym("cuDeviceTotalMem_v2")?;
            let cu_device_get_attribute: FnCuDeviceGetAttribute =
                lib.sym("cuDeviceGetAttribute")?;
            let cu_ctx_create: FnCuCtxCreate = lib.sym("cuCtxCreate_v2")?;
            let cu_ctx_destroy: FnCuCtxDestroy = lib.sym("cuCtxDestroy_v2")?;
            let cu_ctx_synchronize: FnCuCtxSynchronize = lib.sym("cuCtxSynchronize")?;
            let cu_mem_alloc: FnCuMemAlloc = lib.sym("cuMemAlloc_v2")?;
            let cu_mem_free: FnCuMemFree = lib.sym("cuMemFree_v2")?;
            let cu_mem_get_info: FnCuMemGetInfo = lib.sym("cuMemGetInfo_v2")?;
            let cu_mem_host_alloc: FnCuMemHostAlloc = lib.sym("cuMemHostAlloc")?;
            let cu_mem_free_host: FnCuMemFreeHost = lib.sym("cuMemFreeHost")?;
            let cu_mem_host_register: FnCuMemHostRegister = lib.sym("cuMemHostRegister_v2")?;
            let cu_mem_host_unregister: FnCuMemHostUnregister = lib.sym("cuMemHostUnregister")?;
            let cu_mem_host_get_device_pointer: Option<FnCuMemHostGetDevicePointer> = lib
                .sym("cuMemHostGetDevicePointer_v2")
                .or_else(|_| lib.sym("cuMemHostGetDevicePointer"))
                .ok();
            let cu_memcpy_htod: FnCuMemcpyHtoD = lib.sym("cuMemcpyHtoD_v2")?;
            let cu_memcpy_dtoh: FnCuMemcpyDtoH = lib.sym("cuMemcpyDtoH_v2")?;
            let cu_memcpy_htod_async: FnCuMemcpyHtoDAsync = lib.sym("cuMemcpyHtoDAsync_v2")?;
            let cu_memcpy_dtoh_async: FnCuMemcpyDtoHAsync = lib.sym("cuMemcpyDtoHAsync_v2")?;
            let cu_memcpy_dtod_async: FnCuMemcpyDtoDAsync = lib.sym("cuMemcpyDtoDAsync_v2")?;
            let cu_memset_d8_async: FnCuMemsetD8Async = lib.sym("cuMemsetD8Async")?;
            let cu_stream_create: FnCuStreamCreate = lib.sym("cuStreamCreate")?;
            let cu_stream_create_with_priority: Option<FnCuStreamCreateWithPriority> =
                lib.sym("cuStreamCreateWithPriority").ok();
            let cu_ctx_get_stream_priority_range: Option<FnCuCtxGetStreamPriorityRange> =
                lib.sym("cuCtxGetStreamPriorityRange").ok();
            let cu_stream_destroy: FnCuStreamDestroy = lib.sym("cuStreamDestroy_v2")?;
            let cu_stream_synchronize: FnCuStreamSynchronize = lib.sym("cuStreamSynchronize")?;
            let cu_stream_query: Option<FnCuStreamQuery> = lib.sym("cuStreamQuery").ok();
            let cu_stream_wait_event: FnCuStreamWaitEvent = lib.sym("cuStreamWaitEvent")?;
            let cu_module_load_data_ex: FnCuModuleLoadDataEx = lib.sym("cuModuleLoadDataEx")?;
            let cu_module_unload: FnCuModuleUnload = lib.sym("cuModuleUnload")?;
            let cu_module_get_function: FnCuModuleGetFunction = lib.sym("cuModuleGetFunction")?;
            let cu_func_set_attribute: Option<FnCuFuncSetAttribute> =
                lib.sym("cuFuncSetAttribute").ok();
            let cu_func_get_attribute: Option<FnCuFuncGetAttribute> =
                lib.sym("cuFuncGetAttribute").ok();
            let cu_launch_kernel: FnCuLaunchKernel = lib.sym("cuLaunchKernel")?;
            let cu_launch_kernel_ex: Option<FnCuLaunchKernelEx> = lib.sym("cuLaunchKernelEx").ok();
            let cu_tensor_map_encode_tiled: Option<FnCuTensorMapEncodeTiled> =
                lib.sym("cuTensorMapEncodeTiled").ok();
            let cu_event_create: FnCuEventCreate = lib.sym("cuEventCreate")?;
            let cu_event_destroy: FnCuEventDestroy = lib.sym("cuEventDestroy_v2")?;
            let cu_event_record: FnCuEventRecord = lib.sym("cuEventRecord")?;
            let cu_event_synchronize: FnCuEventSynchronize = lib.sym("cuEventSynchronize")?;
            let cu_event_query: Option<FnCuEventQuery> = lib.sym("cuEventQuery").ok();
            let cu_event_elapsed_time: FnCuEventElapsedTime = lib.sym("cuEventElapsedTime")?;
            let cu_stream_begin_capture: Option<FnCuStreamBeginCapture> = lib
                .sym("cuStreamBeginCapture_v2")
                .or_else(|_| lib.sym("cuStreamBeginCapture"))
                .ok();
            let cu_stream_end_capture: Option<FnCuStreamEndCapture> =
                lib.sym("cuStreamEndCapture").ok();
            let cu_graph_instantiate_with_flags: Option<FnCuGraphInstantiateWithFlags> =
                lib.sym("cuGraphInstantiateWithFlags").ok();
            let cu_graph_launch: Option<FnCuGraphLaunch> = lib.sym("cuGraphLaunch").ok();
            let cu_graph_destroy: Option<FnCuGraphDestroy> = lib.sym("cuGraphDestroy").ok();
            let cu_graph_exec_destroy: Option<FnCuGraphExecDestroy> =
                lib.sym("cuGraphExecDestroy").ok();
            let cu_device_can_access_peer: Option<FnCuDeviceCanAccessPeer> =
                lib.sym("cuDeviceCanAccessPeer").ok();
            let cu_device_get_p2p_attribute: Option<FnCuDeviceGetP2PAttribute> =
                lib.sym("cuDeviceGetP2PAttribute").ok();
            let cu_ctx_enable_peer_access: Option<FnCuCtxEnablePeerAccess> =
                lib.sym("cuCtxEnablePeerAccess").ok();
            let cu_memcpy_peer_async: Option<FnCuMemcpyPeerAsync> =
                lib.sym("cuMemcpyPeerAsync").ok();
            let cu_ipc_get_mem_handle: Option<FnCuIpcGetMemHandle> =
                lib.sym("cuIpcGetMemHandle").ok();
            let cu_ipc_open_mem_handle: Option<FnCuIpcOpenMemHandle> = lib
                .sym("cuIpcOpenMemHandle_v2")
                .or_else(|_| lib.sym("cuIpcOpenMemHandle"))
                .ok();
            let cu_ipc_close_mem_handle: Option<FnCuIpcCloseMemHandle> =
                lib.sym("cuIpcCloseMemHandle").ok();

            check((cu_init)(0), "cuInit")?;

            Ok(Self {
                _lib: lib,
                _cu_init: cu_init,
                cu_driver_get_version,
                cu_device_get_count,
                cu_device_get,
                cu_device_get_name,
                cu_device_total_mem,
                cu_device_get_attribute,
                cu_ctx_create,
                cu_ctx_destroy,
                cu_ctx_synchronize,
                cu_mem_alloc,
                cu_mem_free,
                cu_mem_get_info,
                cu_mem_host_alloc,
                cu_mem_free_host,
                cu_mem_host_register,
                cu_mem_host_unregister,
                cu_mem_host_get_device_pointer,
                cu_memcpy_htod,
                cu_memcpy_dtoh,
                cu_memcpy_htod_async,
                cu_memcpy_dtoh_async,
                cu_memcpy_dtod_async,
                cu_memset_d8_async,
                cu_stream_create,
                cu_stream_create_with_priority,
                cu_ctx_get_stream_priority_range,
                cu_stream_destroy,
                cu_stream_synchronize,
                cu_stream_query,
                cu_stream_wait_event,
                cu_module_load_data_ex,
                cu_module_unload,
                cu_module_get_function,
                cu_func_set_attribute,
                cu_func_get_attribute,
                cu_launch_kernel,
                cu_launch_kernel_ex,
                cu_tensor_map_encode_tiled,
                pdl_enabled: false,
                pdl_wait_funcs: std::collections::HashSet::new(),
                launch_count: std::sync::atomic::AtomicU64::new(0),
                func_names: std::sync::Mutex::new(std::collections::HashMap::new()),
                trace_active: std::sync::atomic::AtomicBool::new(false),
                trace_records: std::sync::Mutex::new(Vec::new()),
                cu_event_create,
                cu_event_destroy,
                cu_event_record,
                cu_event_synchronize,
                cu_event_query,
                cu_event_elapsed_time,
                cu_stream_begin_capture,
                cu_stream_end_capture,
                cu_graph_instantiate_with_flags,
                cu_graph_launch,
                cu_graph_destroy,
                cu_graph_exec_destroy,
                cu_device_can_access_peer,
                cu_device_get_p2p_attribute,
                cu_ctx_enable_peer_access,
                cu_memcpy_peer_async,
                cu_ipc_get_mem_handle,
                cu_ipc_open_mem_handle,
                cu_ipc_close_mem_handle,
            })
        }
    }

    pub fn device_count(&self) -> Result<i32, BackendError> {
        let mut count = 0;
        check(
            unsafe { (self.cu_device_get_count)(&mut count) },
            "cuDeviceGetCount",
        )?;
        Ok(count)
    }

    /// Query the CUDA Driver API version via `cuDriverGetVersion` (e.g. `"13.0"`).
    pub fn driver_api_version(&self) -> String {
        if let Some(f) = self.cu_driver_get_version {
            let mut v: c_int = 0;
            if unsafe { f(&mut v) } == CUDA_SUCCESS && v > 0 {
                let maj = v / 1000;
                let min = (v % 1000) / 10;
                return format!("{maj}.{min}");
            }
        }
        "unknown".into()
    }

    /// Query the real host NVIDIA driver version string (e.g. `"580.178.04"`) via
    /// dynamic NVML (`libnvidia-ml.so.1` / `nvml.dll`), falling back to
    /// `/proc/driver/nvidia/version` on Linux.
    pub fn query_nvidia_driver_version() -> String {
        type FnNvmlInit = unsafe extern "C" fn() -> c_int;
        type FnNvmlShutdown = unsafe extern "C" fn() -> c_int;
        type FnNvmlSysDriverVer = unsafe extern "C" fn(*mut c_char, c_uint) -> c_int;

        let candidates: &[&str] = if cfg!(windows) {
            &["nvml.dll", "C:\\Windows\\System32\\nvml.dll"]
        } else {
            &["libnvidia-ml.so.1", "libnvidia-ml.so"]
        };
        for name in candidates {
            if let Ok(lib) = DynLib::open(name) {
                unsafe {
                    let init_fn: Result<FnNvmlInit, _> =
                        lib.sym("nvmlInit_v2").or_else(|_| lib.sym("nvmlInit"));
                    let ver_fn: Result<FnNvmlSysDriverVer, _> =
                        lib.sym("nvmlSystemGetDriverVersion");
                    let shut_fn: Result<FnNvmlShutdown, _> = lib.sym("nvmlShutdown");
                    if let (Ok(init), Ok(get_ver)) = (init_fn, ver_fn) {
                        if init() == 0 {
                            let mut buf = [0u8; 96];
                            let rc = get_ver(buf.as_mut_ptr() as *mut c_char, buf.len() as c_uint);
                            if let Ok(shut) = shut_fn {
                                let _ = shut();
                            }
                            if rc == 0 {
                                let s = CStr::from_ptr(buf.as_ptr() as *const c_char)
                                    .to_string_lossy()
                                    .trim()
                                    .to_string();
                                if !s.is_empty() {
                                    return s;
                                }
                            }
                        }
                    }
                }
            }
        }
        #[cfg(target_os = "linux")]
        if let Ok(txt) = std::fs::read_to_string("/proc/driver/nvidia/version") {
            if let Some(pos) = txt.find("Kernel Module") {
                let tail = &txt[pos + "Kernel Module".len()..];
                if let Some(tok) = tail.split_whitespace().next() {
                    if tok.chars().next().is_some_and(|c| c.is_ascii_digit()) {
                        return tok.to_string();
                    }
                }
            }
        }
        "unknown".into()
    }

    pub fn device_get(&self, ordinal: i32) -> Result<CuDevice, BackendError> {
        let mut dev = 0;
        check(unsafe { (self.cu_device_get)(&mut dev, ordinal) }, "cuDeviceGet")?;
        Ok(dev)
    }

    pub fn device_name(&self, dev: CuDevice) -> Result<String, BackendError> {
        let mut buf = [0u8; 256];
        check(
            unsafe { (self.cu_device_get_name)(buf.as_mut_ptr() as *mut c_char, 256, dev) },
            "cuDeviceGetName",
        )?;
        let cstr = unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) };
        Ok(cstr.to_string_lossy().into_owned())
    }

    pub fn device_total_mem(&self, dev: CuDevice) -> Result<u64, BackendError> {
        let mut bytes = 0usize;
        check(
            unsafe { (self.cu_device_total_mem)(&mut bytes, dev) },
            "cuDeviceTotalMem_v2",
        )?;
        Ok(bytes as u64)
    }

    /// Whether the loaded CUDA Driver exposes peer-to-peer NVLink/PCIe direct transfer symbols.
    pub fn has_p2p(&self) -> bool {
        self.cu_device_can_access_peer.is_some()
            && self.cu_ctx_enable_peer_access.is_some()
            && self.cu_memcpy_peer_async.is_some()
    }

    pub fn device_can_access_peer(&self, dev: CuDevice, peer: CuDevice) -> Result<bool, BackendError> {
        let f = self
            .cu_device_can_access_peer
            .ok_or_else(|| BackendError::Unavailable("cuDeviceCanAccessPeer unavailable".into()))?;
        let mut can: c_int = 0;
        check(unsafe { f(&mut can, dev, peer) }, "cuDeviceCanAccessPeer")?;
        Ok(can != 0)
    }

    pub fn device_get_p2p_attribute(
        &self,
        attrib: c_int,
        src_dev: CuDevice,
        dst_dev: CuDevice,
    ) -> Result<i32, BackendError> {
        let f = self.cu_device_get_p2p_attribute.ok_or_else(|| {
            BackendError::Unavailable("cuDeviceGetP2PAttribute unavailable".into())
        })?;
        let mut val: c_int = 0;
        check(
            unsafe { f(&mut val, attrib, src_dev, dst_dev) },
            "cuDeviceGetP2PAttribute",
        )?;
        Ok(val)
    }

    pub fn ctx_enable_peer_access(&self, peer_ctx: CuContext) -> Result<(), BackendError> {
        let f = self
            .cu_ctx_enable_peer_access
            .ok_or_else(|| BackendError::Unavailable("cuCtxEnablePeerAccess unavailable".into()))?;
        let rc = unsafe { f(peer_ctx, 0) };
        // CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED = 704 -> idempotent success
        if rc == CUDA_SUCCESS || rc == 704 {
            Ok(())
        } else {
            check(rc, "cuCtxEnablePeerAccess")
        }
    }

    pub fn memcpy_peer_async(
        &self,
        dst_ptr: CuDevicePtr,
        dst_ctx: CuContext,
        src_ptr: CuDevicePtr,
        src_ctx: CuContext,
        bytes: usize,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let f = self
            .cu_memcpy_peer_async
            .ok_or_else(|| BackendError::Unavailable("cuMemcpyPeerAsync unavailable".into()))?;
        check(
            unsafe { f(dst_ptr, dst_ctx, src_ptr, src_ctx, bytes, stream) },
            "cuMemcpyPeerAsync",
        )
    }

    pub fn ipc_get_mem_handle(&self, d_ptr: CuDevicePtr) -> Result<CuIpcMemHandle, BackendError> {
        let f = self
            .cu_ipc_get_mem_handle
            .ok_or_else(|| BackendError::Unavailable("cuIpcGetMemHandle unavailable".into()))?;
        let mut h = CuIpcMemHandle::default();
        check(unsafe { f(&mut h, d_ptr) }, "cuIpcGetMemHandle")?;
        Ok(h)
    }

    pub fn ipc_open_mem_handle(&self, handle: CuIpcMemHandle) -> Result<CuDevicePtr, BackendError> {
        let f = self
            .cu_ipc_open_mem_handle
            .ok_or_else(|| BackendError::Unavailable("cuIpcOpenMemHandle unavailable".into()))?;
        let mut p: CuDevicePtr = 0;
        check(
            unsafe { f(&mut p, handle, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS) },
            "cuIpcOpenMemHandle",
        )?;
        Ok(p)
    }

    pub fn ipc_close_mem_handle(&self, d_ptr: CuDevicePtr) -> Result<(), BackendError> {
        let f = self
            .cu_ipc_close_mem_handle
            .ok_or_else(|| BackendError::Unavailable("cuIpcCloseMemHandle unavailable".into()))?;
        check(unsafe { f(d_ptr) }, "cuIpcCloseMemHandle")
    }

    /// Returns `(free_bytes, total_bytes)` of current CUDA context memory (`cuMemGetInfo_v2`).
    pub fn mem_get_info(&self) -> Result<(usize, usize), BackendError> {
        let mut free = 0usize;
        let mut total = 0usize;
        check(
            unsafe { (self.cu_mem_get_info)(&mut free, &mut total) },
            "cuMemGetInfo_v2",
        )?;
        Ok((free, total))
    }

    pub fn compute_capability(&self, dev: CuDevice) -> Result<(u32, u32), BackendError> {
        let mut major = 0;
        let mut minor = 0;
        check(
            unsafe {
                (self.cu_device_get_attribute)(
                    &mut major,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    dev,
                )
            },
            "cuDeviceGetAttribute(major)",
        )?;
        check(
            unsafe {
                (self.cu_device_get_attribute)(
                    &mut minor,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    dev,
                )
            },
            "cuDeviceGetAttribute(minor)",
        )?;
        Ok((major as u32, minor as u32))
    }

    pub fn is_integrated(&self, dev: CuDevice) -> bool {
        let mut val: c_int = 0;
        let rc = unsafe {
            (self.cu_device_get_attribute)(&mut val, CU_DEVICE_ATTRIBUTE_INTEGRATED, dev)
        };
        rc == CUDA_SUCCESS && val != 0
    }

    pub fn multiprocessor_count(&self, dev: CuDevice) -> u32 {
        let mut val: c_int = 0;
        let rc = unsafe {
            (self.cu_device_get_attribute)(
                &mut val,
                CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                dev,
            )
        };
        if rc == CUDA_SUCCESS && val > 0 {
            val as u32
        } else {
            0
        }
    }

    pub fn can_map_host_memory(&self, dev: CuDevice) -> bool {
        let mut val: c_int = 0;
        let rc = unsafe {
            (self.cu_device_get_attribute)(&mut val, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, dev)
        };
        rc == CUDA_SUCCESS && val != 0
    }

    pub fn create_context(&self, dev: CuDevice) -> Result<CuContext, BackendError> {
        let mut ctx = CuContext::null();
        // Use CU_CTX_SCHED_SPIN (1) for multi-GPU DP+EP (or explicit COCOON_CUDA_SPIN=1) so
        // `cuStreamSynchronize` never puts worker threads to sleep under Linux `schedutil`!
        let use_spin = std::env::var("COCOON_CUDA_SPIN").ok().as_deref() == Some("1")
            || (std::env::var("COCOON_CUDA_SPIN").ok().as_deref() != Some("0")
                && std::env::var("COCOON_DPEP_GPUS").ok().map(|s| !s.trim().is_empty()).unwrap_or(false));
        let flags: c_uint = if use_spin { 1 } else { 0 };
        check(unsafe { (self.cu_ctx_create)(&mut ctx, flags, dev) }, "cuCtxCreate_v2")?;
        Ok(ctx)
    }

    pub fn destroy_context(&self, ctx: CuContext) {
        if !ctx.is_null() {
            unsafe {
                let _ = (self.cu_ctx_destroy)(ctx);
            }
        }
    }

    pub fn synchronize(&self) -> Result<(), BackendError> {
        check(unsafe { (self.cu_ctx_synchronize)() }, "cuCtxSynchronize")
    }

    pub fn alloc(&self, bytes: usize) -> Result<CuDevicePtr, BackendError> {
        let mut ptr = 0u64;
        let alloc_bytes = bytes.max(16);
        check(
            unsafe { (self.cu_mem_alloc)(&mut ptr, alloc_bytes) },
            "cuMemAlloc_v2",
        )?;
        Ok(ptr)
    }

    pub fn free(&self, ptr: CuDevicePtr) {
        if ptr != 0 {
            unsafe {
                let _ = (self.cu_mem_free)(ptr);
            }
        }
    }

    pub fn alloc_pinned_host(&self, bytes: usize) -> Result<PinnedHostBuf, BackendError> {
        let mut p = ptr::null_mut();
        let alloc_bytes = bytes.max(16);
        check(
            unsafe { (self.cu_mem_host_alloc)(&mut p, alloc_bytes, 0) },
            "cuMemHostAlloc",
        )?;
        Ok(PinnedHostBuf {
            ptr: p as *mut u8,
            len: bytes,
            dev_ptr: 0,
            free_fn: self.cu_mem_free_host,
        })
    }

    pub fn alloc_pinned_host_mapped(&self, bytes: usize) -> Result<PinnedHostBuf, BackendError> {
        let mut p = ptr::null_mut();
        let alloc_bytes = bytes.max(16);
        check(
            unsafe {
                (self.cu_mem_host_alloc)(&mut p, alloc_bytes, CU_MEMHOSTALLOC_DEVICEMAP)
            },
            "cuMemHostAlloc(DEVICEMAP)",
        )?;
        let dev_ptr = unsafe { self.host_get_device_pointer(p) }.unwrap_or(0);
        Ok(PinnedHostBuf {
            ptr: p as *mut u8,
            len: bytes,
            dev_ptr,
            free_fn: self.cu_mem_free_host,
        })
    }

    /// Allocate pinned host memory mapped into ALL CUDA contexts in this process
    /// (`CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP`) for zero-sync PCIe TP AllReduce.
    pub fn alloc_pinned_host_portable_mapped(&self, bytes: usize) -> Result<PinnedHostBuf, BackendError> {
        let mut p = ptr::null_mut();
        let alloc_bytes = bytes.max(16);
        check(
            unsafe {
                (self.cu_mem_host_alloc)(
                    &mut p,
                    alloc_bytes,
                    CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP,
                )
            },
            "cuMemHostAlloc(PORTABLE|DEVICEMAP)",
        )?;
        let dev_ptr = unsafe { self.host_get_device_pointer(p) }?;
        Ok(PinnedHostBuf {
            ptr: p as *mut u8,
            len: bytes,
            dev_ptr,
            free_fn: self.cu_mem_free_host,
        })
    }

    pub unsafe fn host_register(&self, ptr: *mut c_void, bytes: usize) -> Result<(), BackendError> {
        self.host_register_flags(ptr, bytes, 0)
    }

    pub unsafe fn host_register_flags(
        &self,
        ptr: *mut c_void,
        bytes: usize,
        flags: c_uint,
    ) -> Result<(), BackendError> {
        if bytes == 0 || ptr.is_null() {
            return Ok(());
        }
        check(
            (self.cu_mem_host_register)(ptr, bytes, flags),
            "cuMemHostRegister_v2",
        )
    }

    pub unsafe fn host_get_device_pointer(
        &self,
        ptr: *mut c_void,
    ) -> Result<CuDevicePtr, BackendError> {
        let Some(f) = self.cu_mem_host_get_device_pointer else {
            return Err(BackendError::Unavailable(
                "cuMemHostGetDevicePointer_v2 unavailable".into(),
            ));
        };
        let mut dptr: CuDevicePtr = 0;
        check(f(&mut dptr, ptr, 0), "cuMemHostGetDevicePointer_v2")?;
        Ok(dptr)
    }

    pub unsafe fn host_unregister(&self, ptr: *mut c_void) {
        if !ptr.is_null() {
            let _ = (self.cu_mem_host_unregister)(ptr);
        }
    }

    pub fn upload<T>(&self, data: &[T]) -> Result<CuDevicePtr, BackendError> {
        let bytes = std::mem::size_of_val(data);
        let dptr = self.alloc(bytes)?;
        if bytes > 0 {
            if let Err(e) = check(
                unsafe { (self.cu_memcpy_htod)(dptr, data.as_ptr() as *const c_void, bytes) },
                "cuMemcpyHtoD_v2",
            ) {
                self.free(dptr);
                return Err(e);
            }
            // Ensure default-stream DMA completes before any CU_STREAM_NON_BLOCKING stream reads it!
            self.sync_stream(CuStream::null())?;
        }
        Ok(dptr)
    }

    pub fn upload_into<T>(&self, dptr: CuDevicePtr, data: &[T]) -> Result<(), BackendError> {
        let bytes = std::mem::size_of_val(data);
        if bytes > 0 {
            check(
                unsafe { (self.cu_memcpy_htod)(dptr, data.as_ptr() as *const c_void, bytes) },
                "cuMemcpyHtoD_v2",
            )?;
            self.sync_stream(CuStream::null())?;
        }
        Ok(())
    }

    /// Stream-ordered HtoD upload (copies pageable `data` into driver staging buffer before returning,
    /// and strictly orders the GPU DMA on `stream` before subsequent kernels on `stream`).
    pub fn upload_into_stream<T>(
        &self,
        dptr: CuDevicePtr,
        data: &[T],
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let bytes = std::mem::size_of_val(data);
        if bytes > 0 {
            check(
                unsafe {
                    (self.cu_memcpy_htod_async)(dptr, data.as_ptr() as *const c_void, bytes, stream)
                },
                "cuMemcpyHtoDAsync_v2",
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// Caller must ensure `src` points to at least `bytes` readable host bytes that remain valid
    /// until `stream` completes the asynchronous transfer.
    pub unsafe fn upload_async_raw(
        &self,
        dptr: CuDevicePtr,
        src: *const c_void,
        bytes: usize,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if bytes > 0 {
            check(
                (self.cu_memcpy_htod_async)(dptr, src, bytes, stream),
                "cuMemcpyHtoDAsync_v2",
            )?;
        }
        Ok(())
    }

    pub fn copy_dtod_async(
        &self,
        dst: CuDevicePtr,
        src: CuDevicePtr,
        bytes: usize,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if bytes > 0 {
            check(
                unsafe { (self.cu_memcpy_dtod_async)(dst, src, bytes, stream) },
                "cuMemcpyDtoDAsync_v2",
            )?;
        }
        Ok(())
    }

    pub fn memset_zero_async(
        &self,
        dptr: CuDevicePtr,
        bytes: usize,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if bytes > 0 {
            check(
                unsafe { (self.cu_memset_d8_async)(dptr, 0, bytes, stream) },
                "cuMemsetD8Async",
            )?;
        }
        Ok(())
    }

    pub fn download<T>(&self, dptr: CuDevicePtr, dst: &mut [T]) -> Result<(), BackendError> {
        let bytes = std::mem::size_of_val(dst);
        if bytes > 0 {
            check(
                unsafe { (self.cu_memcpy_dtoh)(dst.as_mut_ptr() as *mut c_void, dptr, bytes) },
                "cuMemcpyDtoH_v2",
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// Caller must ensure `dst` points to at least `bytes` writable host bytes that remain valid
    /// until `stream` completes the asynchronous transfer.
    pub unsafe fn download_async_raw(
        &self,
        dst: *mut c_void,
        dptr: CuDevicePtr,
        bytes: usize,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if bytes > 0 {
            check(
                (self.cu_memcpy_dtoh_async)(dst, dptr, bytes, stream),
                "cuMemcpyDtoHAsync_v2",
            )?;
        }
        Ok(())
    }

    pub fn create_stream(&self) -> Result<CuStream, BackendError> {
        let mut s = CuStream::null();
        check(
            unsafe { (self.cu_stream_create)(&mut s, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate",
        )?;
        Ok(s)
    }

    /// Wave-12c: create a non-blocking stream with highest (`high = true`) or lowest/normal (`high = false`)
    /// hardware scheduling priority, so compute WGMMA streams always preempt concurrent A2A streams on Hopper HWS.
    pub fn create_stream_with_priority(&self, high: bool) -> Result<CuStream, BackendError> {
        if let (Some(f_rng), Some(f_new)) = (
            self.cu_ctx_get_stream_priority_range,
            self.cu_stream_create_with_priority,
        ) {
            let (mut least, mut greatest) = (0 as c_int, 0 as c_int);
            if unsafe { f_rng(&mut least, &mut greatest) } == CUDA_SUCCESS && greatest < least {
                let prio = if high { greatest } else { least };
                let mut s = CuStream::null();
                if unsafe { f_new(&mut s, CU_STREAM_NON_BLOCKING, prio) } == CUDA_SUCCESS {
                    return Ok(s);
                }
            }
        }
        self.create_stream()
    }

    pub fn destroy_stream(&self, stream: CuStream) {
        if !stream.is_null() {
            unsafe {
                let _ = (self.cu_stream_destroy)(stream);
            }
        }
    }

    pub fn sync_stream(&self, stream: CuStream) -> Result<(), BackendError> {
        check(
            unsafe { (self.cu_stream_synchronize)(stream) },
            "cuStreamSynchronize",
        )
    }

    /// Non-blocking stream query (`cuStreamQuery`). On Windows WDDM this also forces an immediate
    /// flush of batched user-mode command packets to the GPU without blocking the host thread.
    /// Returns `Ok(true)` if all work on `stream` has finished, `Ok(false)` if still in flight.
    pub fn stream_query(&self, stream: CuStream) -> Result<bool, BackendError> {
        const CUDA_ERROR_NOT_READY: c_int = 600;
        let Some(f) = self.cu_stream_query else {
            return Ok(false);
        };
        let res = unsafe { f(stream) };
        if res == CUDA_SUCCESS {
            Ok(true)
        } else if res == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            Err(BackendError::Device(format!(
                "cuStreamQuery failed with CUDA error code {res}"
            )))
        }
    }

    pub fn stream_wait_event(&self, stream: CuStream, ev: CuEvent) -> Result<(), BackendError> {
        check(
            unsafe { (self.cu_stream_wait_event)(stream, ev, 0) },
            "cuStreamWaitEvent",
        )
    }

    pub fn load_ptx(&self, ptx_source: &str) -> Result<CuModule, BackendError> {
        let c_ptx = CString::new(ptx_source)
            .map_err(|_| BackendError::Device("PTX source contained interior NUL byte".into()))?;
        let mut info_log = vec![0u8; 8192];
        let mut err_log = vec![0u8; 8192];
        let mut opts = [
            CU_JIT_INFO_LOG_BUFFER,
            CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        ];
        let mut vals: [*mut c_void; 4] = [
            info_log.as_mut_ptr() as *mut c_void,
            info_log.len() as *mut c_void,
            err_log.as_mut_ptr() as *mut c_void,
            err_log.len() as *mut c_void,
        ];
        let mut module = CuModule::null();
        let res = unsafe {
            (self.cu_module_load_data_ex)(
                &mut module,
                c_ptx.as_ptr() as *const c_void,
                opts.len() as c_uint,
                opts.as_mut_ptr(),
                vals.as_mut_ptr(),
            )
        };
        if res != CUDA_SUCCESS {
            let err_str = unsafe { CStr::from_ptr(err_log.as_ptr() as *const c_char) }
                .to_string_lossy()
                .into_owned();
            return Err(BackendError::Device(format!(
                "PTX JIT compile failed (code {res}): {err_str}"
            )));
        }
        Ok(module)
    }

    pub fn unload_module(&self, module: CuModule) {
        if !module.is_null() {
            unsafe {
                let _ = (self.cu_module_unload)(module);
            }
        }
    }

    pub fn get_function(&self, module: CuModule, name: &str) -> Result<CuFunction, BackendError> {
        let cname = CString::new(name).unwrap();
        let mut func = CuFunction::null();
        check(
            unsafe { (self.cu_module_get_function)(&mut func, module, cname.as_ptr()) },
            &format!("cuModuleGetFunction({name})"),
        )?;
        if let Ok(mut map) = self.func_names.lock() {
            map.insert(func.0 as usize, name.to_string());
        }
        Ok(func)
    }

    pub unsafe fn launch(
        &self,
        func: CuFunction,
        grid_x: u32,
        block_x: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), BackendError> {
        self.launch_on_stream(func, grid_x, block_x, CuStream::null(), params)
    }

    pub unsafe fn launch_on_stream(
        &self,
        func: CuFunction,
        grid_x: u32,
        block_x: u32,
        stream: CuStream,
        params: &mut [*mut c_void],
    ) -> Result<(), BackendError> {
        self.launch_2d_on_stream(func, grid_x, 1, block_x, stream, params)
    }

    pub unsafe fn launch_2d_on_stream(
        &self,
        func: CuFunction,
        grid_x: u32,
        grid_y: u32,
        block_x: u32,
        stream: CuStream,
        params: &mut [*mut c_void],
    ) -> Result<(), BackendError> {
        self.launch_3d_on_stream(func, grid_x, grid_y, 1, block_x, stream, params)
    }

    pub fn set_func_max_dynamic_smem(
        &self,
        func: CuFunction,
        bytes: u32,
    ) -> Result<(), BackendError> {
        const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
        let f = self.cu_func_set_attribute.ok_or_else(|| {
            BackendError::Unavailable("cuFuncSetAttribute unavailable".into())
        })?;
        check(
            unsafe { f(func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes as c_int) },
            "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
        )
    }

    pub fn func_resource_info(&self, func: CuFunction) -> Option<(i32, i32, i32)> {
        let f = self.cu_func_get_attribute?;
        let mut regs: c_int = 0;
        let mut local_b: c_int = 0;
        let mut smem_b: c_int = 0;
        unsafe {
            if f(&mut regs, 4, func) != CUDA_SUCCESS {
                return None;
            }
            let _ = f(&mut local_b, 3, func);
            let _ = f(&mut smem_b, 1, func);
        }
        Some((regs, local_b, smem_b))
    }

    pub fn set_func_preferred_smem_carveout(
        &self,
        func: CuFunction,
        pct: u32,
    ) -> Result<(), BackendError> {
        const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: c_int = 9;
        let f = self.cu_func_set_attribute.ok_or_else(|| {
            BackendError::Unavailable("cuFuncSetAttribute unavailable".into())
        })?;
        check(
            unsafe {
                f(
                    func,
                    CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    pct.min(100) as c_int,
                )
            },
            "cuFuncSetAttribute(PREFERRED_SHARED_MEMORY_CARVEOUT)",
        )
    }

    pub fn enable_pdl(&mut self, enable: bool) -> bool {
        self.pdl_enabled = enable && self.cu_launch_kernel_ex.is_some();
        self.pdl_enabled
    }

    pub fn pdl_enabled(&self) -> bool {
        self.pdl_enabled
    }

    pub fn launch_count(&self) -> u64 {
        self.launch_count.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn trace_begin(&self) {
        if let Ok(mut recs) = self.trace_records.lock() {
            for (_, _, _, _, _, e0, e1) in recs.drain(..) {
                self.destroy_event(e0);
                self.destroy_event(e1);
            }
        }
        self.trace_active.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn trace_end_and_report(&self, stream: CuStream, label: &str) -> Result<(), BackendError> {
        self.trace_active.store(false, std::sync::atomic::Ordering::Relaxed);
        self.sync_stream(stream)?;
        let recs = if let Ok(mut g) = self.trace_records.lock() {
            std::mem::take(&mut *g)
        } else {
            Vec::new()
        };
        if recs.is_empty() {
            return Ok(());
        }
        let wall_ms = self.elapsed_ms(recs.first().unwrap().5, recs.last().unwrap().6).unwrap_or(0.0) as f64;
        let names = self.func_names.lock().ok();
        let mut agg: std::collections::HashMap<String, (u64, f64, String, usize)> = std::collections::HashMap::new();
        let mut sum_ms = 0.0f64;
        let total_launches = recs.len();
        for (fptr, gx, gy, gz, bx, e0, e1) in recs {
            let dt = self.elapsed_ms(e0, e1).unwrap_or(0.0) as f64;
            self.destroy_event(e0);
            self.destroy_event(e1);
            sum_ms += dt;
            let kname = names
                .as_ref()
                .and_then(|m| m.get(&fptr).cloned())
                .unwrap_or_else(|| format!("fn_{fptr:#x}"));
            let entry = agg.entry(kname).or_insert_with(|| (0, 0.0, format!("{gx}x{gy}x{gz}/{bx}"), fptr));
            entry.0 += 1;
            entry.1 += dt;
        }
        let mut rows: Vec<(String, u64, f64, String, usize)> = agg
            .into_iter()
            .map(|(k, (c, t, g, fptr))| (k, c, t, g, fptr))
            .collect();
        rows.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        eprintln!(
            "[KERNEL-TRACE {label}] launches={total_launches} sum_kernel_ms={sum_ms:.3} wall_ms={wall_ms:.3} gap_ms={:.3}",
            (wall_ms - sum_ms).max(0.0)
        );
        for (k, c, t, g, fptr) in rows.iter().take(40) {
            let avg_us = (t * 1000.0) / (*c as f64);
            let pct = if sum_ms > 0.0 { t * 100.0 / sum_ms } else { 0.0 };
            let rinfo = if let Some((regs, loc, sm)) = self.func_resource_info(CuFunction(*fptr as *mut c_void)) {
                format!(" regs={regs} spill={loc}B smem={sm}B")
            } else {
                String::new()
            };
            eprintln!(
                "  {k:<46} n={c:>4} sum={t:>6.3}ms avg={avg_us:>6.2}us share={pct:>5.2}% grid={g}{rinfo}"
            );
        }
        Ok(())
    }

    /// Register a kernel that executes `griddepcontrol.wait;` before reading any
    /// producer-written global memory. Only registered functions receive
    /// `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 1`, guaranteeing
    /// mathematically zero PDL data races across the entire CUDA graph.
    pub fn register_pdl_wait(&mut self, func: CuFunction) {
        if self.pdl_enabled && !func.is_null() {
            self.pdl_wait_funcs.insert(func.0 as usize);
        }
    }

    pub unsafe fn launch_2d_on_stream_smem(
        &self,
        func: CuFunction,
        grid_x: u32,
        grid_y: u32,
        block_x: u32,
        smem_bytes: u32,
        stream: CuStream,
        params: &mut [*mut c_void],
    ) -> Result<(), BackendError> {
        self.launch_3d_on_stream_smem(func, grid_x, grid_y, 1, block_x, smem_bytes, stream, params)
    }

    pub unsafe fn launch_3d_on_stream_smem(
        &self,
        func: CuFunction,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        block_x: u32,
        smem_bytes: u32,
        stream: CuStream,
        params: &mut [*mut c_void],
    ) -> Result<(), BackendError> {
        self.launch_count
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tracing = self.trace_active.load(std::sync::atomic::Ordering::Relaxed);
        let ev0 = if tracing {
            let e = self.create_event()?;
            self.record_event_on_stream(e, stream)?;
            Some(e)
        } else {
            None
        };
        let res = if self.pdl_enabled && self.pdl_wait_funcs.contains(&(func.0 as usize)) {
            if let Some(f_ex) = self.cu_launch_kernel_ex {
                let mut attr = CuLaunchAttribute {
                    id: CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
                    pad: [0u8; 4],
                    value: [1u64, 0, 0, 0, 0, 0, 0, 0],
                };
                let cfg = CuLaunchConfig {
                    grid_dim_x: grid_x,
                    grid_dim_y: grid_y,
                    grid_dim_z: grid_z,
                    block_dim_x: block_x,
                    block_dim_y: 1,
                    block_dim_z: 1,
                    shared_mem_bytes: smem_bytes,
                    h_stream: stream,
                    attrs: &mut attr as *mut CuLaunchAttribute,
                    num_attrs: 1,
                };
                check(
                    f_ex(&cfg, func, params.as_mut_ptr(), ptr::null_mut()),
                    "cuLaunchKernelEx(PDL smem)",
                )
            } else {
                check(
                    (self.cu_launch_kernel)(
                        func,
                        grid_x,
                        grid_y,
                        grid_z,
                        block_x,
                        1,
                        1,
                        smem_bytes,
                        stream,
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel(smem)",
                )
            }
        } else {
            check(
                (self.cu_launch_kernel)(
                    func,
                    grid_x,
                    grid_y,
                    grid_z,
                    block_x,
                    1,
                    1,
                    smem_bytes,
                    stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(smem)",
            )
        };
        if let Some(e0) = ev0 {
            let e1 = self.create_event()?;
            self.record_event_on_stream(e1, stream)?;
            if let Ok(mut recs) = self.trace_records.lock() {
                recs.push((func.0 as usize, grid_x, grid_y, grid_z, block_x, e0, e1));
            }
        }
        res
    }

    pub unsafe fn launch_3d_on_stream(
        &self,
        func: CuFunction,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        block_x: u32,
        stream: CuStream,
        params: &mut [*mut c_void],
    ) -> Result<(), BackendError> {
        self.launch_count
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tracing = self.trace_active.load(std::sync::atomic::Ordering::Relaxed);
        let ev0 = if tracing {
            let e = self.create_event()?;
            self.record_event_on_stream(e, stream)?;
            Some(e)
        } else {
            None
        };
        let res = if self.pdl_enabled && self.pdl_wait_funcs.contains(&(func.0 as usize)) {
            if let Some(f_ex) = self.cu_launch_kernel_ex {
                let mut attr = CuLaunchAttribute {
                    id: CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
                    pad: [0u8; 4],
                    value: [1u64, 0, 0, 0, 0, 0, 0, 0],
                };
                let cfg = CuLaunchConfig {
                    grid_dim_x: grid_x,
                    grid_dim_y: grid_y,
                    grid_dim_z: grid_z,
                    block_dim_x: block_x,
                    block_dim_y: 1,
                    block_dim_z: 1,
                    shared_mem_bytes: 0,
                    h_stream: stream,
                    attrs: &mut attr as *mut CuLaunchAttribute,
                    num_attrs: 1,
                };
                check(
                    f_ex(&cfg, func, params.as_mut_ptr(), ptr::null_mut()),
                    "cuLaunchKernelEx(PDL)",
                )
            } else {
                check(
                    (self.cu_launch_kernel)(
                        func,
                        grid_x,
                        grid_y,
                        grid_z,
                        block_x,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel",
                )
            }
        } else {
            check(
                (self.cu_launch_kernel)(
                    func,
                    grid_x,
                    grid_y,
                    grid_z,
                    block_x,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel",
            )
        };
        if let Some(e0) = ev0 {
            let e1 = self.create_event()?;
            self.record_event_on_stream(e1, stream)?;
            if let Ok(mut recs) = self.trace_records.lock() {
                recs.push((func.0 as usize, grid_x, grid_y, grid_z, block_x, e0, e1));
            }
        }
        res
    }

    pub fn create_event(&self) -> Result<CuEvent, BackendError> {
        let mut ev = CuEvent::null();
        check(unsafe { (self.cu_event_create)(&mut ev, 0) }, "cuEventCreate")?;
        Ok(ev)
    }

    pub fn create_fast_event(&self) -> Result<CuEvent, BackendError> {
        let mut ev = CuEvent::null();
        check(
            unsafe { (self.cu_event_create)(&mut ev, CU_EVENT_DISABLE_TIMING) },
            "cuEventCreate(fast)",
        )?;
        Ok(ev)
    }

    pub fn destroy_event(&self, ev: CuEvent) {
        if !ev.is_null() {
            unsafe {
                let _ = (self.cu_event_destroy)(ev);
            }
        }
    }

    pub fn record_event(&self, ev: CuEvent) -> Result<(), BackendError> {
        self.record_event_on_stream(ev, CuStream::null())
    }

    pub fn record_event_on_stream(&self, ev: CuEvent, stream: CuStream) -> Result<(), BackendError> {
        check(
            unsafe { (self.cu_event_record)(ev, stream) },
            "cuEventRecord",
        )
    }

    pub fn sync_event(&self, ev: CuEvent) -> Result<(), BackendError> {
        check(
            unsafe { (self.cu_event_synchronize)(ev) },
            "cuEventSynchronize",
        )
    }

    pub fn event_query(&self, ev: CuEvent) -> Result<bool, BackendError> {
        const CUDA_ERROR_NOT_READY: c_int = 600;
        let Some(f) = self.cu_event_query else {
            return Ok(false);
        };
        let res = unsafe { f(ev) };
        if res == CUDA_SUCCESS {
            Ok(true)
        } else if res == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            Err(BackendError::Device(format!(
                "cuEventQuery failed with CUDA error code {res}"
            )))
        }
    }

    pub fn elapsed_ms(&self, start: CuEvent, end: CuEvent) -> Result<f32, BackendError> {
        let mut ms = 0.0f32;
        check(
            unsafe { (self.cu_event_elapsed_time)(&mut ms, start, end) },
            "cuEventElapsedTime",
        )?;
        Ok(ms)
    }

    pub fn graphs_supported(&self) -> bool {
        self.cu_stream_begin_capture.is_some()
            && self.cu_stream_end_capture.is_some()
            && self.cu_graph_instantiate_with_flags.is_some()
            && self.cu_graph_launch.is_some()
            && self.cu_graph_destroy.is_some()
            && self.cu_graph_exec_destroy.is_some()
    }

    pub fn begin_capture(&self, stream: CuStream) -> Result<(), BackendError> {
        let f = self
            .cu_stream_begin_capture
            .ok_or_else(|| BackendError::Device("cuStreamBeginCapture unavailable".into()))?;
        check(
            unsafe { f(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
            "cuStreamBeginCapture_v2",
        )
    }

    pub fn end_capture(&self, stream: CuStream) -> Result<CuGraph, BackendError> {
        let f = self
            .cu_stream_end_capture
            .ok_or_else(|| BackendError::Device("cuStreamEndCapture unavailable".into()))?;
        let mut g = CuGraph::null();
        check(unsafe { f(stream, &mut g) }, "cuStreamEndCapture")?;
        Ok(g)
    }

    pub fn instantiate_graph(&self, graph: CuGraph) -> Result<CuGraphExec, BackendError> {
        let f = self
            .cu_graph_instantiate_with_flags
            .ok_or_else(|| BackendError::Device("cuGraphInstantiateWithFlags unavailable".into()))?;
        let mut exec = CuGraphExec::null();
        check(unsafe { f(&mut exec, graph, 0) }, "cuGraphInstantiateWithFlags")?;
        Ok(exec)
    }

    pub fn launch_graph(&self, exec: CuGraphExec, stream: CuStream) -> Result<(), BackendError> {
        let f = self
            .cu_graph_launch
            .ok_or_else(|| BackendError::Device("cuGraphLaunch unavailable".into()))?;
        check(unsafe { f(exec, stream) }, "cuGraphLaunch")
    }

    pub fn destroy_graph(&self, graph: CuGraph) {
        if !graph.is_null() {
            if let Some(f) = self.cu_graph_destroy {
                unsafe {
                    let _ = f(graph);
                }
            }
        }
    }

    pub fn destroy_graph_exec(&self, exec: CuGraphExec) {
        if !exec.is_null() {
            if let Some(f) = self.cu_graph_exec_destroy {
                unsafe {
                    let _ = f(exec);
                }
            }
        }
    }

    /// True when the loaded CUDA driver exposes Hopper+ TMA `cuTensorMapEncodeTiled`.
    pub fn has_tma(&self) -> bool {
        self.cu_tensor_map_encode_tiled.is_some()
    }

    /// Encode a 2D row-major `UINT8` (FP8 E4M3 / byte) tiled TMA descriptor with 128B swizzle,
    /// L2 256B promotion, and zero OOB fill for Hopper `sm_90a` WGMMA (`cp.async.bulk.tensor.2d`).
    pub fn encode_tensor_map_tiled_2d_u8_128b(
        &self,
        d_ptr: CuDevicePtr,
        rows: u64,
        cols: u64,
        box_r: u32,
        box_c: u32,
    ) -> Result<CuTensorMap, BackendError> {
        let f = self
            .cu_tensor_map_encode_tiled
            .ok_or_else(|| BackendError::Device("cuTensorMapEncodeTiled unavailable".into()))?;
        let mut tm = CuTensorMap::default();
        let gdim: [u64; 2] = [cols, rows];
        let gstr: [u64; 1] = [cols];
        let bdim: [c_uint; 2] = [box_c as c_uint, box_r as c_uint];
        let estr: [c_uint; 2] = [1, 1];
        // dataType=0 (UINT8), rank=2, interleave=0 (NONE), swizzle=3 (128B),
        // l2Promotion=3 (256B), oobFill=0 (NONE -> zero fill)
        check(
            unsafe {
                f(
                    &mut tm,
                    0,
                    2,
                    d_ptr as *mut c_void,
                    gdim.as_ptr(),
                    gstr.as_ptr(),
                    bdim.as_ptr(),
                    estr.as_ptr(),
                    0,
                    3,
                    3,
                    0,
                )
            },
            "cuTensorMapEncodeTiled",
        )?;
        Ok(tm)
    }
}
