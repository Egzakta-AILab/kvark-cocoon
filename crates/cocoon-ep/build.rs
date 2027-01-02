use std::env;
use std::path::Path;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=csrc/cocoon_rdma.c");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_RDMA");
    println!("cargo:rustc-check-cfg=cfg(cocoon_has_rdma)");

    // RDMA C FFI is gated behind the technical `rdma` feature so default builds
    // do not require a C compiler or system `libibverbs` headers.
    if env::var_os("CARGO_FEATURE_RDMA").is_none() {
        return;
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "linux" {
        return;
    }
    if !Path::new("/usr/include/infiniband/verbs.h").exists() {
        return;
    }

    let out_dir = env::var("OUT_DIR").expect("OUT_DIR");
    let obj_path = format!("{out_dir}/cocoon_rdma.o");
    let lib_path = format!("{out_dir}/libcocoon_rdma.a");

    let cc_ok = Command::new("cc")
        .args(["-O3", "-fPIC", "-Wall", "-c", "csrc/cocoon_rdma.c", "-o", &obj_path])
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !cc_ok {
        println!("cargo:warning=cocoon_rdma.c compile failed; falling back to TCP");
        return;
    }
    let ar_ok = Command::new("ar")
        .args(["rcs", &lib_path, &obj_path])
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ar_ok {
        println!("cargo:warning=libcocoon_rdma.a archive failed; falling back to TCP");
        return;
    }

    println!("cargo:rustc-link-search=native={out_dir}");
    println!("cargo:rustc-link-lib=static=cocoon_rdma");
    println!("cargo:rustc-link-lib=dylib=ibverbs");
    println!("cargo:rustc-cfg=cocoon_has_rdma");
}
