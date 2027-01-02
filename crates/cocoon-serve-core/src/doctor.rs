//! `cocoon-serve doctor` & `cocoon-serve setup` — zero-dependency hardware, PCIe, driver,
//! and model readiness diagnostics (W5 UX, D-091).

use cocoon_format::json::escape_json_str;
use cocoon_format::profile::{ENGINE_BUILD_ID, ENGINE_GIT_COMMIT, ENGINE_GIT_DIRTY};
use cocoon_nv::driver::CudaDriver;
use std::process::Command;

#[derive(Clone, Debug)]
pub struct GpuProbeInfo {
    pub index: usize,
    pub name: String,
    pub sm_major: u32,
    pub sm_minor: u32,
    pub arch: String,
    pub vram_mib: u64,
    pub multiprocessors: u32,
    pub integrated: bool,
    pub pcie_gen: Option<u32>,
    pub pcie_gen_max: Option<u32>,
    pub pcie_width: Option<u32>,
    pub pcie_width_max: Option<u32>,
    pub power_limit_w: Option<f64>,
    pub default_power_limit_w: Option<f64>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct ModelRecommendation {
    pub model_name: &'static str,
    pub hf_repo: &'static str,
    pub precision: &'static str,
    pub drafter_repo: Option<&'static str>,
    pub fit_mode: &'static str,
    pub min_vram_gib: u32,
    pub notes: &'static str,
    pub launch_cmd: String,
}

#[derive(Clone, Debug)]
pub struct DoctorReport {
    pub edition: String,
    pub git_commit: String,
    pub git_dirty: bool,
    pub engine_build_id: String,
    pub os: String,
    pub cpu_arch: String,
    pub host_ram_gib: f64,
    pub nvidia_driver_version: String,
    pub cuda_api_version: String,
    pub gpus: Vec<GpuProbeInfo>,
    pub warnings: Vec<String>,
    pub recommendations: Vec<ModelRecommendation>,
}

fn query_host_ram_gib() -> f64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
            for line in txt.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<u64>() {
                            return (kb as f64) / (1024.0 * 1024.0);
                        }
                    }
                }
            }
        }
        0.0
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut st = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut st as *mut MemoryStatusEx) };
        if ok != 0 {
            (st.ull_total_phys as f64) / (1024.0 * 1024.0 * 1024.0)
        } else {
            0.0
        }
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        0.0
    }
}

struct SmiRow {
    pcie_gen: Option<u32>,
    pcie_gen_max: Option<u32>,
    pcie_width: Option<u32>,
    pcie_width_max: Option<u32>,
    power_limit_w: Option<f64>,
    default_power_limit_w: Option<f64>,
}

fn query_nvidia_smi_rows() -> Vec<SmiRow> {
    let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,power.limit,power.default_limit",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut rows = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let p: Vec<&str> = t.split(',').map(|s| s.trim()).collect();
        if p.len() >= 6 {
            rows.push(SmiRow {
                pcie_gen: p[0].parse::<u32>().ok(),
                pcie_gen_max: p[1].parse::<u32>().ok(),
                pcie_width: p[2].parse::<u32>().ok(),
                pcie_width_max: p[3].parse::<u32>().ok(),
                power_limit_w: p[4].parse::<f64>().ok(),
                default_power_limit_w: p[5].parse::<f64>().ok(),
            });
        }
    }
    rows
}

/// Evaluate per-GPU PCIe and power warnings from probed hardware attributes.
pub fn evaluate_gpu_warnings(g: &GpuProbeInfo) -> Vec<String> {
    let mut w = Vec::new();
    if !g.integrated {
        if let Some(width) = g.pcie_width {
            let is_laptop = g.name.to_ascii_lowercase().contains("laptop");
            let min_expected = if is_laptop { 8 } else { 16 };
            if width < min_expected {
                w.push(format!(
                    "GPU {} ({}) is on PCIe x{} (expected x{}); tiered expert offload and host transfers will be bottlenecked.",
                    g.index, g.name, width, min_expected
                ));
            }
        }
        if let (Some(gen_max), Some(gen_cur)) = (g.pcie_gen_max, g.pcie_gen) {
            if gen_max < 4 {
                w.push(format!(
                    "GPU {} ({}) max PCIe generation is Gen{} (current Gen{}); below Gen4.",
                    g.index, g.name, gen_max, gen_cur
                ));
            }
        }
        if let (Some(cur), Some(def)) = (g.power_limit_w, g.default_power_limit_w) {
            if def > 0.0 && cur + 5.0 < def {
                w.push(format!(
                    "GPU {} ({}) power limit is capped at {:.0} W vs {:.0} W default.",
                    g.index, g.name, cur, def
                ));
            }
        }
    }
    if g.sm_major < 8 {
        w.push(format!(
            "GPU {} ({}) compute capability sm_{}{} is below Ampere (sm_80); native PTX fast paths require sm_80+.",
            g.index, g.name, g.sm_major, g.sm_minor
        ));
    }
    w
}

/// Produce hardware-matched model recommendations for the detected GPU/VRAM/RAM profile.
pub fn recommend_models_for_hardware(
    gpus: &[GpuProbeInfo],
    host_ram_gib: f64,
) -> Vec<ModelRecommendation> {
    let Some(primary) = gpus.first() else {
        return Vec::new();
    };
    let vram_gib = (primary.vram_mib as f64) / 1024.0;
    let is_hopper_or_higher = primary.sm_major >= 9;
    let mut recs = Vec::new();

    if vram_gib >= 76.0 {
        recs.push(ModelRecommendation {
            model_name: "Kvark-Sparkle-2.2-35B-A3B-GGUF",
            hf_repo: "Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:Q8_0",
            precision: "GGUF Q8_0 (35.6 GiB all-VRAM + 0-VRAM PLE)",
            drafter_repo: Some("Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:DFlash2-F16"),
            fit_mode: "all_vram",
            min_vram_gib: 48,
            notes: "Single-file native GGUF Q8_0 with embedded tokenizer, built-in MTP-3, and DFlash2-F16.",
            launch_cmd: "cocoon-serve --pull hf://Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:Q8_0 --dflash2 hf://Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:DFlash2-F16 --profile attested --host 127.0.0.1 --port 8080".into(),
        });
        recs.push(ModelRecommendation {
            model_name: "Qwen4-35B-A3B",
            hf_repo: "RadixArk/Qwen4-35B-A3B-NVFP4",
            precision: "NVFP4-g16 (all-VRAM)",
            drafter_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
            fit_mode: "all_vram",
            min_vram_gib: 48,
            notes: "All experts and PLE resident in VRAM; fastest high-concurrency MoE path.",
            launch_cmd: "cocoon-serve --pull hf://RadixArk/Qwen4-35B-A3B-NVFP4 --profile attested --host 127.0.0.1 --port 8080".into(),
        });
        recs.push(ModelRecommendation {
            model_name: "Kvark-Sparkle-2.1-35B-A3B-FP8",
            hf_repo: "Egzakta/Kvark-Sparkle-2.1-35B-A3B-FP8",
            precision: "FP8 E4M3 (all-VRAM)",
            drafter_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
            fit_mode: "all_vram",
            min_vram_gib: 80,
            notes: "Apache-2.0 reasoning MoE in full FP8; runs all-VRAM on 94-96+ GB GPUs with DFlash2.",
            launch_cmd: "cocoon-serve --pull hf://Egzakta/Kvark-Sparkle-2.1-35B-A3B-FP8 --profile attested --host 127.0.0.1 --port 8080".into(),
        });
        recs.push(ModelRecommendation {
            model_name: "Kvark-Sparkle-1.1-27B-FP8",
            hf_repo: "Egzakta/Kvark-Sparkle-1.1-27B-FP8",
            precision: "FP8 E4M3 (all-VRAM)",
            drafter_repo: Some("z-lab/Qwen3.8-27B-DFlash2"),
            fit_mode: "all_vram",
            min_vram_gib: 40,
            notes: "High-accuracy reasoning fine-tune of Qwen3.8-27B in full FP8.",
            launch_cmd: "cocoon-serve --pull hf://Egzakta/Kvark-Sparkle-1.1-27B-FP8 --profile attested --host 127.0.0.1 --port 8080".into(),
        });
        if is_hopper_or_higher {
            recs.push(ModelRecommendation {
                model_name: "Qwen3.8-27B-FP8",
                hf_repo: "Qwen/Qwen3.8-27B-FP8",
                precision: "FP8 E4M3 (all-VRAM)",
                drafter_repo: Some("z-lab/Qwen3.8-27B-DFlash2"),
                fit_mode: "all_vram",
                min_vram_gib: 40,
                notes: "Measured dense FP8 model with 0-ULP determinism within GPU family (see docs/public/SUPPORT_MATRIX.md).",
                launch_cmd: "cocoon-serve --pull hf://Qwen/Qwen3.8-27B-FP8 --profile attested --host 127.0.0.1 --port 8080".into(),
            });
        }
    } else if vram_gib >= 44.0 {
        recs.push(ModelRecommendation {
            model_name: "Kvark-Sparkle-2.2-35B-A3B-GGUF",
            hf_repo: "Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:Q8_0",
            precision: "GGUF Q8_0 / UD-Q6_K_XL (all-VRAM + 0-VRAM PLE)",
            drafter_repo: Some("Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:DFlash2-F16"),
            fit_mode: "all_vram",
            min_vram_gib: 48,
            notes: "Single-file native GGUF Q8_0 (35.6 GiB) or UD-Q6_K_XL (28.4 GiB) fits 100% in 48 GB VRAM.",
            launch_cmd: "cocoon-serve --pull hf://Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:UD-Q6_K_XL --dflash2 hf://Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:DFlash2-F16 --profile attested --host 127.0.0.1 --port 8080".into(),
        });
        recs.push(ModelRecommendation {
            model_name: "Qwen4-35B-A3B",
            hf_repo: "RadixArk/Qwen4-35B-A3B-NVFP4",
            precision: "NVFP4-g16 (all-VRAM)",
            drafter_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
            fit_mode: "all_vram",
            min_vram_gib: 44,
            notes: "Fits completely in 48 GB VRAM with large KV cache.",
            launch_cmd: "cocoon-serve --pull hf://RadixArk/Qwen4-35B-A3B-NVFP4 --profile attested --host 127.0.0.1 --port 8080".into(),
        });
        recs.push(ModelRecommendation {
            model_name: "Kvark-Sparkle-1.1-27B-FP8",
            hf_repo: "Egzakta/Kvark-Sparkle-1.1-27B-FP8",
            precision: "FP8 E4M3 (all-VRAM)",
            drafter_repo: Some("z-lab/Qwen3.8-27B-DFlash2"),
            fit_mode: "all_vram",
            min_vram_gib: 40,
            notes: "Fits completely in 48 GB VRAM; supports native /v1/messages for coding agents.",
            launch_cmd: "cocoon-serve --pull hf://Egzakta/Kvark-Sparkle-1.1-27B-FP8 --profile attested --host 127.0.0.1 --port 8080".into(),
        });
    } else if vram_gib >= 22.0 {
        recs.push(ModelRecommendation {
            model_name: "Kvark-Sparkle-2.2-35B-A3B-GGUF",
            hf_repo: "Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:UD-Q4_K_XL",
            precision: "GGUF UD-Q4_K_XL (23.4 GiB VRAM + 0-VRAM IQ4_NL PLE)",
            drafter_repo: Some("Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:DFlash2-Q8_0"),
            fit_mode: if vram_gib >= 30.0 { "all_vram" } else { "tiered_vram_ram" },
            min_vram_gib: 24,
            notes: "Fits 100% all-VRAM on 32 GB RTX 5090 with DFlash2-Q8_0, or zero-copy mapped VRAM+RAM on 24 GB RTX 3090/4090.",
            launch_cmd: "cocoon-serve --pull hf://Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:UD-Q4_K_XL --dflash2 hf://Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:DFlash2-Q8_0 --profile attested --host 127.0.0.1 --port 8080".into(),
        });
        recs.push(ModelRecommendation {
            model_name: "Qwen4-35B-A3B",
            hf_repo: "RadixArk/Qwen4-35B-A3B-NVFP4",
            precision: "NVFP4-g16 + pinned PLE",
            drafter_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
            fit_mode: if vram_gib >= 30.0 { "vram_experts_pinned_ple" } else { "tiered_vram_ram" },
            min_vram_gib: 24,
            notes: "Fastest consumer MoE model on 24-32 GB cards (RTX 3090, 4090, 5090).",
            launch_cmd: "cocoon-serve --pull hf://RadixArk/Qwen4-35B-A3B-NVFP4 --profile attested --host 127.0.0.1 --port 8080".into(),
        });
        recs.push(ModelRecommendation {
            model_name: "Qwen3.8-27B",
            hf_repo: "nvidia/Qwen3.8-27B-NVFP4",
            precision: "NVFP4-g16 (all-VRAM)",
            drafter_repo: Some("z-lab/Qwen3.8-27B-DFlash2"),
            fit_mode: "all_vram",
            min_vram_gib: 24,
            notes: "Dense 27B coding and reasoning model; fits 100% in 24-32 GB VRAM.",
            launch_cmd: "cocoon-serve --pull hf://nvidia/Qwen3.8-27B-NVFP4 --profile attested --host 127.0.0.1 --port 8080".into(),
        });
    } else if vram_gib >= 7.5 {
        let ram_note = if host_ram_gib > 0.0 && host_ram_gib < 28.0 {
            "Fits via tiered VRAM+RAM offload; 32+ GiB system RAM is recommended for zero disk paging."
        } else {
            "Runs via tiered VRAM+RAM expert placement on 8-16 GB cards (laptop and mid-range desktop)."
        };
        recs.push(ModelRecommendation {
            model_name: "Kvark-Sparkle-2.2-35B-A3B-GGUF",
            hf_repo: "Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:UD-Q4_K_XL",
            precision: "GGUF UD-Q4_K_XL (3-tier VRAM+RAM+NVMe + 0-VRAM PLE)",
            drafter_repo: Some("Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:DFlash2-Q8_0"),
            fit_mode: "tiered_vram_ram",
            min_vram_gib: 8,
            notes: ram_note,
            launch_cmd: "cocoon-serve --pull hf://Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:UD-Q4_K_XL --profile attested --host 127.0.0.1 --port 8080".into(),
        });
        recs.push(ModelRecommendation {
            model_name: "Qwen4-35B-A3B",
            hf_repo: "RadixArk/Qwen4-35B-A3B-NVFP4",
            precision: "NVFP4-g16 (tiered VRAM+RAM)",
            drafter_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
            fit_mode: "tiered_vram_ram",
            min_vram_gib: 8,
            notes: ram_note,
            launch_cmd: "cocoon-serve --pull hf://RadixArk/Qwen4-35B-A3B-NVFP4 --profile attested --host 127.0.0.1 --port 8080".into(),
        });
    }
    recs
}

pub fn probe_hardware(edition: &str) -> DoctorReport {
    let host_ram_gib = (query_host_ram_gib() * 100.0).round() / 100.0;
    let nvidia_driver_version = CudaDriver::query_nvidia_driver_version();
    let smi_rows = query_nvidia_smi_rows();
    let mut gpus = Vec::new();
    let mut warnings = Vec::new();
    let mut cuda_api_version = "unavailable".to_string();

    match CudaDriver::load() {
        Ok(drv) => {
            cuda_api_version = drv.driver_api_version();
            match drv.device_count() {
                Ok(n) if n > 0 => {
                    for idx in 0..(n as usize) {
                        if let Ok(dev) = drv.device_get(idx as i32) {
                            let name = drv
                                .device_name(dev)
                                .unwrap_or_else(|_| format!("NVIDIA GPU {idx}"));
                            let (sm_major, sm_minor) =
                                drv.compute_capability(dev).unwrap_or((0, 0));
                            let total_bytes = drv.device_total_mem(dev).unwrap_or(0);
                            let vram_mib = total_bytes / (1024 * 1024);
                            let mps = drv.multiprocessor_count(dev);
                            let integrated = drv.is_integrated(dev);
                            let smi = smi_rows.get(idx);
                            let mut info = GpuProbeInfo {
                                index: idx,
                                name,
                                sm_major,
                                sm_minor,
                                arch: format!("sm_{sm_major}{sm_minor}"),
                                vram_mib,
                                multiprocessors: mps,
                                integrated,
                                pcie_gen: smi.and_then(|r| r.pcie_gen),
                                pcie_gen_max: smi.and_then(|r| r.pcie_gen_max),
                                pcie_width: smi.and_then(|r| r.pcie_width),
                                pcie_width_max: smi.and_then(|r| r.pcie_width_max),
                                power_limit_w: smi.and_then(|r| r.power_limit_w),
                                default_power_limit_w: smi.and_then(|r| r.default_power_limit_w),
                                warnings: Vec::new(),
                            };
                            info.warnings = evaluate_gpu_warnings(&info);
                            warnings.extend(info.warnings.clone());
                            gpus.push(info);
                        }
                    }
                }
                Ok(_) => {
                    warnings.push("CUDA driver loaded, but 0 NVIDIA GPUs were detected.".into());
                }
                Err(e) => {
                    warnings.push(format!("cuDeviceGetCount failed: {e}"));
                }
            }
        }
        Err(e) => {
            warnings.push(format!(
                "NVIDIA CUDA driver library not found ({e}). Install a recent NVIDIA GPU driver; no CUDA toolkit is required."
            ));
        }
    }

    if host_ram_gib > 0.0 && host_ram_gib < 16.0 {
        warnings.push(format!(
            "System RAM is {:.1} GiB; 32+ GiB is recommended for tiered expert offload on 8-16 GB GPUs.",
            host_ram_gib
        ));
    }

    let recommendations = recommend_models_for_hardware(&gpus, host_ram_gib);

    DoctorReport {
        edition: edition.to_string(),
        git_commit: ENGINE_GIT_COMMIT.to_string(),
        git_dirty: ENGINE_GIT_DIRTY,
        engine_build_id: ENGINE_BUILD_ID.to_string(),
        os: std::env::consts::OS.to_string(),
        cpu_arch: std::env::consts::ARCH.to_string(),
        host_ram_gib,
        nvidia_driver_version,
        cuda_api_version,
        gpus,
        warnings,
        recommendations,
    }
}

pub fn format_doctor_json(rep: &DoctorReport) -> String {
    let mut gpus_json = Vec::new();
    for g in &rep.gpus {
        let opt_u32 = |v: Option<u32>| v.map(|x| x.to_string()).unwrap_or_else(|| "null".into());
        let opt_f64 = |v: Option<f64>| {
            v.map(|x| format!("{x:.1}"))
                .unwrap_or_else(|| "null".into())
        };
        let gw: Vec<String> = g.warnings.iter().map(|s| escape_json_str(s)).collect();
        gpus_json.push(format!(
            "{{\"index\":{},\"name\":{},\"arch\":{},\"sm_major\":{},\"sm_minor\":{},\"vram_mib\":{},\"vram_gib\":{:.2},\"multiprocessors\":{},\"integrated\":{},\"pcie_gen\":{},\"pcie_gen_max\":{},\"pcie_width\":{},\"pcie_width_max\":{},\"power_limit_w\":{},\"default_power_limit_w\":{},\"warnings\":[{}]}}",
            g.index,
            escape_json_str(&g.name),
            escape_json_str(&g.arch),
            g.sm_major,
            g.sm_minor,
            g.vram_mib,
            (g.vram_mib as f64) / 1024.0,
            g.multiprocessors,
            g.integrated,
            opt_u32(g.pcie_gen),
            opt_u32(g.pcie_gen_max),
            opt_u32(g.pcie_width),
            opt_u32(g.pcie_width_max),
            opt_f64(g.power_limit_w),
            opt_f64(g.default_power_limit_w),
            gw.join(","),
        ));
    }
    let warns_json: Vec<String> = rep.warnings.iter().map(|s| escape_json_str(s)).collect();
    let mut recs_json = Vec::new();
    for r in &rep.recommendations {
        let dr = match r.drafter_repo {
            Some(s) => escape_json_str(s),
            None => "null".into(),
        };
        recs_json.push(format!(
            "{{\"model_name\":{},\"hf_repo\":{},\"precision\":{},\"drafter_repo\":{dr},\"fit_mode\":{},\"min_vram_gib\":{},\"notes\":{},\"launch_cmd\":{}}}",
            escape_json_str(r.model_name),
            escape_json_str(r.hf_repo),
            escape_json_str(r.precision),
            escape_json_str(r.fit_mode),
            r.min_vram_gib,
            escape_json_str(r.notes),
            escape_json_str(&r.launch_cmd),
        ));
    }
    format!(
        "{{\"edition\":{},\"git_commit\":{},\"git_dirty\":{},\"engine_build_id\":{},\"os\":{},\"cpu_arch\":{},\"host_ram_gib\":{:.2},\"nvidia_driver_version\":{},\"cuda_api_version\":{},\"gpu_count\":{},\"gpus\":[{}],\"warnings\":[{}],\"recommendations\":[{}]}}",
        escape_json_str(&rep.edition),
        escape_json_str(&rep.git_commit),
        rep.git_dirty,
        escape_json_str(&rep.engine_build_id),
        escape_json_str(&rep.os),
        escape_json_str(&rep.cpu_arch),
        rep.host_ram_gib,
        escape_json_str(&rep.nvidia_driver_version),
        escape_json_str(&rep.cuda_api_version),
        rep.gpus.len(),
        gpus_json.join(","),
        warns_json.join(","),
        recs_json.join(","),
    )
}

pub fn run_doctor(edition: &str, json_mode: bool, setup_mode: bool) -> i32 {
    let rep = probe_hardware(edition);
    if json_mode {
        println!("{}", format_doctor_json(&rep));
        return if rep.gpus.is_empty() { 1 } else { 0 };
    }
    println!("Kvark Cocoon Doctor — {}", rep.edition);
    println!(
        "Build: commit={} dirty={} | OS={}/{} | Host RAM={:.1} GiB",
        rep.git_commit, rep.git_dirty, rep.os, rep.cpu_arch, rep.host_ram_gib
    );
    println!(
        "NVIDIA Driver: {} | CUDA Driver API: {} (no CUDA toolkit required)",
        rep.nvidia_driver_version, rep.cuda_api_version
    );
    println!();
    if rep.gpus.is_empty() {
        println!("GPUs detected: 0");
    } else {
        println!("GPUs detected: {}", rep.gpus.len());
        for g in &rep.gpus {
            let pcie_str = match (g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max) {
                (Some(gc), Some(wc), Some(gm), Some(wm)) => {
                    format!("PCIe Gen{gc} x{wc} (max Gen{gm} x{wm})")
                }
                _ if g.integrated => "Unified Memory (integrated)".to_string(),
                _ => "PCIe link unknown".to_string(),
            };
            let pwr_str = match (g.power_limit_w, g.default_power_limit_w) {
                (Some(c), Some(d)) => format!("{c:.0}W / {d:.0}W"),
                _ => "n/a".to_string(),
            };
            println!(
                "  [GPU {}] {} | {} | {:.1} GiB VRAM | {} SMs | {} | Power {}",
                g.index,
                g.name,
                g.arch,
                (g.vram_mib as f64) / 1024.0,
                g.multiprocessors,
                pcie_str,
                pwr_str
            );
        }
    }
    if !rep.warnings.is_empty() {
        println!();
        println!("Warnings:");
        for w in &rep.warnings {
            println!("  [WARN] {w}");
        }
    }
    if !rep.recommendations.is_empty() {
        println!();
        println!(
            "{}",
            if setup_mode {
                "Setup — recommended models and one-command launch:"
            } else {
                "Recommended models for this hardware (see docs/public/SUPPORT_MATRIX.md for measured status):"
            }
        );
        for (i, r) in rep.recommendations.iter().enumerate() {
            println!(
                "  {}. {} [{}] ({})",
                i + 1,
                r.model_name,
                r.precision,
                r.fit_mode
            );
            println!("     {}", r.notes);
            println!("     Run: {}", r.launch_cmd);
            if let Some(dr) = r.drafter_repo {
                println!("     Optional DFlash2 drafter: hf://{dr}");
            }
        }
        println!();
        println!("Endpoints exposed by cocoon-serve on http://127.0.0.1:8080:");
        println!("  OpenAI Chat API:       POST /v1/chat/completions");
        println!("  Anthropic Messages API: POST /v1/messages  (Claude Code compatible)");
        println!("  Health / Attestation:  GET  /health");
        println!("  Liveness / Readiness:  GET  /live  |  GET  /ready");
    }
    if rep.gpus.is_empty() { 1 } else { 0 }
}

/// Inspect a local model directory, `.gguf`, or `.ccn` file natively (zero Python required)
/// and report its Model Factory classification (`L0` / `L1` / `L3`), detected family, and
/// recommended launch path.
pub fn inspect_model_path(target: &std::path::Path) -> (i32, String, String) {
    use cocoon_engine::model_registry::detect_model_family;
    use cocoon_format::json::parse_json;

    if !target.exists() {
        let msg = format!("path does not exist: {}", target.display());
        let j = format!(
            "{{\n  \"schema\": \"cocoon-native-inspect/1\",\n  \"ok\": false,\n  \"error\": {}\n}}",
            escape_json_str(&msg)
        );
        return (2, j, format!("ERROR: {msg}"));
    }

    let is_gguf = target.is_file()
        && target
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    let is_ccn = target.is_file()
        && target
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("ccn"));

    let mut total_bytes: u64 = 0;
    if target.is_file() {
        total_bytes = target.metadata().map(|m| m.len()).unwrap_or(0);
    } else if let Ok(rd) = std::fs::read_dir(target) {
        for ent in rd.flatten() {
            if let Ok(md) = ent.metadata() {
                if md.is_file() {
                    total_bytes = total_bytes.saturating_add(md.len());
                }
            }
        }
    }

    let mut model_type = String::new();
    let mut num_layers: Option<u64> = None;
    let mut hidden_size: Option<u64> = None;
    let mut num_experts: Option<u64> = None;
    if target.is_dir() {
        for rel in ["config.json", "backbone/config.json", "params.json"] {
            let p = target.join(rel);
            if let Ok(txt) = std::fs::read_to_string(&p) {
                if let Ok(root) = parse_json(&txt) {
                    let tc = root.get("text_config").unwrap_or(&root);
                    if let Some(mt) = tc
                        .get("model_type")
                        .or_else(|| root.get("model_type"))
                        .and_then(|v| v.as_str())
                    {
                        model_type = mt.to_string();
                    }
                    num_layers = tc
                        .get("num_hidden_layers")
                        .or_else(|| root.get("n_layers"))
                        .and_then(|v| v.as_u64());
                    hidden_size = tc
                        .get("hidden_size")
                        .or_else(|| root.get("dim"))
                        .and_then(|v| v.as_u64());
                    num_experts = tc
                        .get("num_experts")
                        .or_else(|| tc.get("n_routed_experts"))
                        .and_then(|v| v.as_u64());
                }
                break;
            }
        }
    }

    let (level, family, engine, notes, rc) = match detect_model_family(target) {
        Ok(fid) => (
            "L0",
            fid.as_registry_id().to_string(),
            fid.engine_variant().to_string(),
            if is_gguf {
                "Native single-file GGUF with embedded tokenizer & tiered VRAM/RAM/NVMe execution."
            } else if is_ccn {
                "Native .ccn archive supported directly."
            } else {
                "Registered model family ready to boot with zero code changes."
            }
            .to_string(),
            0,
        ),
        Err(reason) => {
            let looks_standard_l1 = !model_type.is_empty()
                && num_layers.is_some()
                && hidden_size.is_some()
                && matches!(
                    model_type.to_ascii_lowercase().as_str(),
                    "llama" | "mistral" | "qwen2" | "qwen3" | "qwen3_moe" | "gemma2" | "gemma3" | "phi3" | "deepseek_v2" | "deepseek_v3" | "mixtral"
                );
            if looks_standard_l1 {
                (
                    "L1",
                    "block_spec".to_string(),
                    "BlockEngine".to_string(),
                    format!("Unregistered standard architecture '{model_type}'; onboard in <45 min via `python3 scripts/factory.py init --model-dir ...`."),
                    0,
                )
            } else {
                (
                    "L3",
                    "unregistered".to_string(),
                    "none".to_string(),
                    format!("{reason} (run `python3 scripts/factory.py inspect --model-dir ...` for full block breakdown)"),
                    1,
                )
            }
        }
    };

    let size_gib = (total_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    let json = format!(
        "{{\n  \"schema\": \"cocoon-native-inspect/1\",\n  \"ok\": {},\n  \"path\": {},\n  \"level\": {},\n  \"family\": {},\n  \"engine\": {},\n  \"model_type\": {},\n  \"total_bytes\": {},\n  \"total_gib\": {:.3},\n  \"num_layers\": {},\n  \"hidden_size\": {},\n  \"num_experts\": {},\n  \"notes\": {}\n}}",
        rc == 0,
        escape_json_str(&target.display().to_string()),
        escape_json_str(level),
        escape_json_str(&family),
        escape_json_str(&engine),
        escape_json_str(&model_type),
        total_bytes,
        size_gib,
        num_layers.map(|v| v.to_string()).unwrap_or_else(|| "null".into()),
        hidden_size.map(|v| v.to_string()).unwrap_or_else(|| "null".into()),
        num_experts.map(|v| v.to_string()).unwrap_or_else(|| "null".into()),
        escape_json_str(&notes),
    );
    let human = format!(
        "Model Inspect ({})\n  Level:   {}\n  Family:  {} (engine: {})\n  Size:    {:.2} GiB\n  Notes:   {}",
        target.display(),
        level,
        family,
        engine,
        size_gib,
        notes
    );
    (rc, json, human)
}

pub fn run_inspect(edition: &str, target: Option<&str>, json_mode: bool) -> i32 {
    let Some(raw) = target else {
        eprintln!("Usage: inspect <model-dir|model.gguf|model.ccn> [--json]");
        return 2;
    };
    let (rc, json, human) = inspect_model_path(std::path::Path::new(raw));
    if json_mode {
        println!("{json}");
    } else {
        println!("[{edition}] {human}");
    }
    rc
}

#[cfg(test)]
mod tests {
    use super::*;
    use cocoon_format::json::parse_json;

    fn mock_gpu(name: &str, major: u32, minor: u32, vram_mib: u64, width: u32, pwr: f64, def: f64) -> GpuProbeInfo {
        let mut g = GpuProbeInfo {
            index: 0,
            name: name.into(),
            sm_major: major,
            sm_minor: minor,
            arch: format!("sm_{major}{minor}"),
            vram_mib,
            multiprocessors: 128,
            integrated: false,
            pcie_gen: Some(4),
            pcie_gen_max: Some(4),
            pcie_width: Some(width),
            pcie_width_max: Some(16),
            power_limit_w: Some(pwr),
            default_power_limit_w: Some(def),
            warnings: Vec::new(),
        };
        g.warnings = evaluate_gpu_warnings(&g);
        g
    }

    #[test]
    fn doctor_warns_on_x1_pcie_and_power_cap() {
        let g = mock_gpu("NVIDIA GeForce RTX 4090", 8, 9, 24564, 1, 350.0, 450.0);
        assert!(g.warnings.iter().any(|w| w.contains("PCIe x1")));
        assert!(g.warnings.iter().any(|w| w.contains("power limit is capped")));

        let clean = mock_gpu("NVIDIA GeForce RTX 5090", 12, 0, 32607, 16, 600.0, 600.0);
        assert!(clean.warnings.is_empty());
    }

    #[test]
    fn doctor_recommendations_cover_8gb_24gb_and_96gb_tiers() {
        let g8 = mock_gpu("RTX 5060 Laptop", 12, 0, 8151, 8, 115.0, 115.0);
        let r8 = recommend_models_for_hardware(&[g8], 32.0);
        assert_eq!(r8.len(), 2);
        assert!(r8.iter().any(|r| r.model_name == "Qwen4-35B-A3B" && r.fit_mode == "tiered_vram_ram"));
        assert!(r8.iter().any(|r| r.model_name == "Kvark-Sparkle-2.2-35B-A3B-GGUF" && r.hf_repo.contains("UD-Q4_K_XL")));

        let g24 = mock_gpu("RTX 4090", 8, 9, 24564, 16, 450.0, 450.0);
        let r24 = recommend_models_for_hardware(&[g24], 64.0);
        assert!(r24.iter().any(|r| r.model_name == "Qwen4-35B-A3B"));
        assert!(r24.iter().any(|r| r.model_name == "Qwen3.8-27B"));
        assert!(r24.iter().any(|r| r.model_name == "Kvark-Sparkle-2.2-35B-A3B-GGUF"));

        let g96 = mock_gpu("RTX PRO 6000", 12, 0, 97887, 16, 600.0, 600.0);
        let r96 = recommend_models_for_hardware(&[g96], 128.0);
        assert!(r96.iter().any(|r| r.model_name == "Kvark-Sparkle-2.1-35B-A3B-FP8" && r.hf_repo == "Egzakta/Kvark-Sparkle-2.1-35B-A3B-FP8"));
        assert!(r96.iter().any(|r| r.model_name == "Kvark-Sparkle-1.1-27B-FP8" && r.hf_repo == "Egzakta/Kvark-Sparkle-1.1-27B-FP8"));
        assert!(r96.iter().any(|r| r.model_name == "Qwen3.8-27B-FP8"));
        assert!(r96.iter().any(|r| r.model_name == "Kvark-Sparkle-2.2-35B-A3B-GGUF" && r.hf_repo.contains("Q8_0")));
    }

    #[test]
    fn doctor_json_output_is_valid_json() {
        let g = mock_gpu("RTX 5090", 12, 0, 32607, 16, 600.0, 600.0);
        let recs = recommend_models_for_hardware(std::slice::from_ref(&g), 96.0);
        let rep = DoctorReport {
            edition: "test".into(),
            git_commit: "abc1234".into(),
            git_dirty: false,
            engine_build_id: "build1".into(),
            os: "linux".into(),
            cpu_arch: "x86_64".into(),
            host_ram_gib: 96.0,
            nvidia_driver_version: "580.178.04".into(),
            cuda_api_version: "13.0".into(),
            gpus: vec![g],
            warnings: Vec::new(),
            recommendations: recs,
        };
        let s = format_doctor_json(&rep);
        let j = parse_json(&s).expect("valid doctor JSON");
        assert_eq!(j.get("gpu_count").and_then(|v| v.as_u64()), Some(1));
        assert_eq!(j.get("cuda_api_version").and_then(|v| v.as_str()), Some("13.0"));
        assert!(
            !s.to_ascii_lowercase().contains("certified"),
            "doctor JSON must not claim 'certified' while SUPPORT_MATRIX.md has no certified rows: {s}"
        );
    }

    #[test]
    fn doctor_recommendations_never_claim_certified() {
        for (name, major, minor, vram) in [
            ("RTX 5070 Laptop", 12, 0, 8151),
            ("RTX 4090", 8, 9, 24564),
            ("RTX 6000 Ada", 8, 9, 49140),
            ("NVIDIA H200", 9, 0, 143771),
        ] {
            let g = mock_gpu(name, major, minor, vram, 16, 450.0, 450.0);
            for r in recommend_models_for_hardware(&[g], 128.0) {
                assert!(
                    !r.notes.to_ascii_lowercase().contains("certified"),
                    "doctor note for {name} / {} must not claim 'certified': {}",
                    r.model_name,
                    r.notes
                );
            }
        }
    }

    #[test]
    fn native_inspect_classifies_l0_l1_and_missing_paths() {
        let (rc_miss, j_miss, _) = inspect_model_path(std::path::Path::new("/nonexistent/cocoon_model_xyz"));
        assert_eq!(rc_miss, 2);
        assert!(parse_json(&j_miss).is_ok());

        let tmp = std::env::temp_dir().join(format!("cocoon_inspect_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(
            tmp.join("config.json"),
            r#"{"model_type":"qwen3","num_hidden_layers":28,"hidden_size":1024}"#,
        )
        .unwrap();
        let (rc_l1, j_l1, _) = inspect_model_path(&tmp);
        assert_eq!(rc_l1, 0);
        let parsed = parse_json(&j_l1).expect("valid inspect JSON");
        assert_eq!(parsed.get("level").and_then(|v| v.as_str()), Some("L1"));
        assert_eq!(parsed.get("model_type").and_then(|v| v.as_str()), Some("qwen3"));

        let gguf = tmp.join("truncated.gguf");
        std::fs::write(&gguf, b"GGUF").unwrap();
        let (rc_gguf, j_gguf, _) = inspect_model_path(&gguf);
        assert_eq!(rc_gguf, 1); // fail-closed on invalid/truncated GGUF header
        assert!(parse_json(&j_gguf).is_ok());

        let l0_dir = tmp.join("gemma4_l0");
        std::fs::create_dir_all(&l0_dir).unwrap();
        std::fs::write(
            l0_dir.join("config.json"),
            r#"{"model_type":"gemma4","num_hidden_layers":60,"hidden_size":5376}"#,
        )
        .unwrap();
        let (rc_l0, j_l0, _) = inspect_model_path(&l0_dir);
        assert_eq!(rc_l0, 0);
        let pl0 = parse_json(&j_l0).expect("valid l0 inspect JSON");
        assert_eq!(pl0.get("level").and_then(|v| v.as_str()), Some("L0"));
        assert_eq!(pl0.get("family").and_then(|v| v.as_str()), Some("gemma4"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
