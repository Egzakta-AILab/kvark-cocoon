//! Unified Model Registry (`model_registry.rs`, PR F1).
//!
//! Single source of truth for model family detection, engine routing, chat-template family,
//! and support-matrix registration. The canonical JSON data lives in
//! `crates/cocoon-engine/model_registry.json` and is embedded verbatim at compile time so both
//! Rust (`cocoon-engine`, `cocoon-serve-core`) and Python (`scripts/factory.py`,
//! `scripts/generate_support_matrix.py`) execute the exact same registry definitions.

use crate::model_spec::TemplateFamily;
use cocoon_format::json::{parse_json, JsonValue};
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

/// Canonical JSON model registry embedded at compile time.
pub const MODEL_REGISTRY_JSON: &str = include_str!("../model_registry.json");

/// Canonical model family identifier shared by detection, engine selection, and templates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelFamilyId {
    Qwen4,
    Qwen38,
    Gemma4,
    MuseGlimmer,
    Qwen4Exp,
    Inkling2,
    DeepSeekV41,
    OlmoeCcn,
    BlockSpec,
}

impl ModelFamilyId {
    pub fn from_registry_id(id: &str) -> Option<Self> {
        match id {
            "qwen4" => Some(Self::Qwen4),
            "qwen38" => Some(Self::Qwen38),
            "gemma4" => Some(Self::Gemma4),
            "muse_glimmer" => Some(Self::MuseGlimmer),
            "qwen4_exp" => Some(Self::Qwen4Exp),
            "inkling2" => Some(Self::Inkling2),
            "deepseek_v41" => Some(Self::DeepSeekV41),
            "olmoe_ccn" => Some(Self::OlmoeCcn),
            "block_spec" => Some(Self::BlockSpec),
            _ => None,
        }
    }

    pub const fn as_registry_id(self) -> &'static str {
        match self {
            Self::Qwen4 => "qwen4",
            Self::Qwen38 => "qwen38",
            Self::Gemma4 => "gemma4",
            Self::MuseGlimmer => "muse_glimmer",
            Self::Qwen4Exp => "qwen4_exp",
            Self::Inkling2 => "inkling2",
            Self::DeepSeekV41 => "deepseek_v41",
            Self::OlmoeCcn => "olmoe_ccn",
            Self::BlockSpec => "block_spec",
        }
    }

    pub const fn engine_variant(self) -> &'static str {
        match self {
            Self::Qwen4 => "Qwen4",
            Self::Qwen38 => "Qwen38",
            Self::Gemma4 => "Gemma4",
            Self::MuseGlimmer => "BlockEngine",
            Self::Qwen4Exp => "Qwen4Exp",
            Self::Inkling2 => "Inkling2",
            Self::DeepSeekV41 => "DeepSeekV41",
            Self::OlmoeCcn => "Olmoe",
            Self::BlockSpec => "BlockEngine",
        }
    }

    /// Canonical chat-template family for directory-based models (`None` for OLMoE `.ccn`).
    pub const fn template_family(self) -> Option<TemplateFamily> {
        match self {
            Self::Qwen4 | Self::Qwen4Exp => Some(TemplateFamily::Qwen4),
            Self::Qwen38 => Some(TemplateFamily::Qwen38),
            Self::Gemma4 => Some(TemplateFamily::Gemma4),
            Self::MuseGlimmer => Some(TemplateFamily::MuseGlimmer),
            Self::Inkling2 => Some(TemplateFamily::Inkling2),
            Self::DeepSeekV41 => Some(TemplateFamily::DeepSeekV41),
            Self::OlmoeCcn => None,
            Self::BlockSpec => Some(TemplateFamily::Qwen4),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DetectRules {
    pub is_file: bool,
    pub config_relpaths: Vec<String>,
    pub raw_contains_any: Vec<String>,
    pub raw_must_not_contain: Vec<String>,
    pub require_dim_mismatch: Option<(u64, u64)>,
    pub model_type_contains_any: Vec<String>,
    pub arch_contains_any: Vec<String>,
    pub structural_keys_any: Vec<String>,
    pub structural_keys_all: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct ModelFamilyEntry {
    pub id: ModelFamilyId,
    pub registry_id: String,
    pub display_name: String,
    pub summary_label: String,
    pub engine_variant: String,
    pub template_name: String,
    pub supports_batch: bool,
    pub detect: DetectRules,
}

fn str_vec(obj: &JsonValue, key: &str) -> Vec<String> {
    obj.get(key)
        .and_then(|v| v.as_arr())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn parse_registry_entries() -> Vec<ModelFamilyEntry> {
    let root = parse_json(MODEL_REGISTRY_JSON).expect("embedded model_registry.json must be valid JSON");
    let fams = root
        .get("families")
        .and_then(|v| v.as_arr())
        .expect("model_registry.json missing 'families' array");
    let mut out = Vec::with_capacity(fams.len());
    for item in fams {
        let reg_id = item
            .get("id")
            .and_then(|v| v.as_str())
            .expect("family missing 'id'")
            .to_string();
        let id = ModelFamilyId::from_registry_id(&reg_id)
            .unwrap_or_else(|| panic!("unknown registry family id '{reg_id}'"));
        let det = item.get("detect").expect("family missing 'detect'");
        let is_file = det.get("kind").and_then(|v| v.as_str()) == Some("file");
        let require_dim_mismatch = det.get("require_dim_mismatch").and_then(|m| {
            let h = m.get("hidden_size").and_then(|v| v.as_u64())?;
            let ne = m.get("num_experts").and_then(|v| v.as_u64())?;
            Some((h, ne))
        });
        out.push(ModelFamilyEntry {
            id,
            registry_id: reg_id,
            display_name: item
                .get("display_name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            summary_label: item
                .get("summary_label")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            engine_variant: item
                .get("engine_variant")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            template_name: item
                .get("template_family")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            supports_batch: item
                .get("supports_batch")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            detect: DetectRules {
                is_file,
                config_relpaths: str_vec(det, "config_relpaths"),
                raw_contains_any: str_vec(det, "raw_contains_any"),
                raw_must_not_contain: str_vec(det, "raw_must_not_contain"),
                require_dim_mismatch,
                model_type_contains_any: str_vec(det, "model_type_contains_any"),
                arch_contains_any: str_vec(det, "arch_contains_any"),
                structural_keys_any: str_vec(det, "structural_keys_any"),
                structural_keys_all: str_vec(det, "structural_keys_all"),
            },
        });
    }
    out
}

/// Access the parsed canonical registry entries (initialized once from `MODEL_REGISTRY_JSON`).
pub fn registry_entries() -> &'static [ModelFamilyEntry] {
    static ENTRIES: OnceLock<Vec<ModelFamilyEntry>> = OnceLock::new();
    ENTRIES.get_or_init(parse_registry_entries)
}

/// Look up the registry metadata for a known model family.
pub fn lookup_family(id: ModelFamilyId) -> &'static ModelFamilyEntry {
    registry_entries()
        .iter()
        .find(|e| e.id == id)
        .expect("all ModelFamilyId variants exist in model_registry.json")
}

fn entry_matches_dir(entry: &ModelFamilyEntry, dir: &Path) -> bool {
    if entry.detect.is_file {
        return false;
    }
    let cfg_path = entry
        .detect
        .config_relpaths
        .iter()
        .map(|rel| dir.join(rel))
        .find(|p| p.is_file());
    let Some(cfg_path) = cfg_path else {
        return false;
    };
    let Ok(txt) = fs::read_to_string(&cfg_path) else {
        return false;
    };

    if !entry.detect.raw_contains_any.is_empty() {
        let hit = entry.detect.raw_contains_any.iter().any(|needle| txt.contains(needle));
        if !hit {
            return false;
        }
        if entry
            .detect
            .raw_must_not_contain
            .iter()
            .any(|banned| txt.contains(banned))
        {
            return false;
        }
        if let Some((base_h, base_ne)) = entry.detect.require_dim_mismatch {
            let Ok(root) = parse_json(&txt) else {
                return false;
            };
            let tc = root.get("text_config").unwrap_or(&root);
            let h = tc.get("hidden_size").and_then(|v| v.as_u64()).unwrap_or(base_h);
            let ne = tc.get("num_experts").and_then(|v| v.as_u64()).unwrap_or(base_ne);
            return h != base_h || ne != base_ne;
        }
        return true;
    }

    let Ok(root) = parse_json(&txt) else {
        return false;
    };
    let tc = root.get("text_config").unwrap_or(&root);
    let mt = tc
        .get("model_type")
        .or_else(|| root.get("model_type"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if entry
        .detect
        .model_type_contains_any
        .iter()
        .any(|needle| mt.contains(needle))
    {
        return true;
    }
    if let Some(archs) = root.get("architectures").and_then(|v| v.as_arr()) {
        for a in archs {
            if let Some(s) = a.as_str() {
                let low = s.to_ascii_lowercase();
                if entry
                    .detect
                    .arch_contains_any
                    .iter()
                    .any(|needle| low.contains(needle))
                {
                    return true;
                }
            }
        }
    }
    if entry
        .detect
        .structural_keys_any
        .iter()
        .any(|k| tc.get(k).is_some())
    {
        return true;
    }
    if !entry.detect.structural_keys_all.is_empty()
        && entry
            .detect
            .structural_keys_all
            .iter()
            .all(|k| tc.get(k).is_some())
    {
        return true;
    }
    false
}

/// Detect the canonical model family for `path` using the unified registry.
///
/// Rejects unrecognized directories with an explicit error naming the observed `model_type` and
/// `architecture` alongside all supported families from the registry.
pub fn detect_model_family(path: &Path) -> Result<ModelFamilyId, String> {
    if !path.is_dir() {
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            let gf = cocoon_format::gguf::GgufFile::open_header_only(path, false)
                .map_err(|e| format!("failed to parse GGUF header '{}': {e}", path.display()))?;
            let arch = gf.get_str("general.architecture").unwrap_or("unknown");
            if arch.starts_with("qwen4") {
                return Ok(ModelFamilyId::Qwen4);
            }
            return Err(format!(
                "unsupported GGUF architecture '{arch}' in '{}' (supported GGUF architectures: qwen4exp / qwen4*)",
                path.display()
            ));
        }
        return Ok(ModelFamilyId::OlmoeCcn);
    }
    for entry in registry_entries() {
        if entry_matches_dir(entry, path) {
            return Ok(entry.id);
        }
    }
    if crate::qwen4_gguf::is_qwen4_gguf(path) {
        return Ok(ModelFamilyId::Qwen4);
    }
    if crate::blocks::block_engine::BlockModelConfig::is_block_spec_dir(path) {
        return Ok(ModelFamilyId::BlockSpec);
    }
    let cfg_path = if path.join("config.json").is_file() {
        Some(path.join("config.json"))
    } else if path.join("backbone").join("config.json").is_file() {
        Some(path.join("backbone").join("config.json"))
    } else {
        None
    };
    let found_desc = match cfg_path
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|s| parse_json(&s).ok())
    {
        Some(root) => {
            let tc = root.get("text_config").unwrap_or(&root);
            let mt = tc
                .get("model_type")
                .or_else(|| root.get("model_type"))
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            let arch = root
                .get("architectures")
                .and_then(|v| v.as_arr())
                .and_then(|a| a.first())
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            format!("model_type='{mt}', architecture='{arch}'")
        }
        None => "missing or unreadable config.json".to_string(),
    };
    let supported: Vec<&str> = [
        ModelFamilyId::Qwen4,
        ModelFamilyId::Qwen38,
        ModelFamilyId::Qwen4Exp,
        ModelFamilyId::Gemma4,
        ModelFamilyId::MuseGlimmer,
        ModelFamilyId::Inkling2,
        ModelFamilyId::DeepSeekV41,
        ModelFamilyId::OlmoeCcn,
    ]
    .iter()
    .map(|&id| lookup_family(id).summary_label.as_str())
    .collect();
    Err(format!(
        "unsupported or unrecognized model directory '{}' ({found_desc}). Supported model families: {}.",
        path.display(),
        supported.join(", ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let d = std::env::temp_dir().join(format!("cocoon_reg_{tag}_{}_{ns}", std::process::id()));
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn registry_contains_all_seven_families() {
        let entries = registry_entries();
        assert_eq!(entries.len(), 8);
        for id in [
            ModelFamilyId::Qwen4,
            ModelFamilyId::Qwen38,
            ModelFamilyId::Qwen4Exp,
            ModelFamilyId::Gemma4,
            ModelFamilyId::MuseGlimmer,
            ModelFamilyId::Inkling2,
            ModelFamilyId::DeepSeekV41,
            ModelFamilyId::OlmoeCcn,
        ] {
            let e = lookup_family(id);
            assert_eq!(e.engine_variant, id.engine_variant());
            assert!(!e.display_name.is_empty());
        }
    }

    #[test]
    fn detects_all_seven_families_and_rejects_unknown() {
        let base = tmp_dir("all7");

        // 1. Qwen4 (qwen4_moe + qwen4_exp H=2048 E=256)
        let d_q4 = base.join("q4");
        fs::create_dir_all(&d_q4).unwrap();
        fs::write(d_q4.join("config.json"), r#"{"model_type":"qwen4_moe"}"#).unwrap();
        assert_eq!(detect_model_family(&d_q4).unwrap(), ModelFamilyId::Qwen4);

        let d_q4_legacy = base.join("q4_exp_legacy");
        fs::create_dir_all(&d_q4_legacy).unwrap();
        fs::write(
            d_q4_legacy.join("config.json"),
            r#"{"model_type":"qwen4_exp","hidden_size":2048,"num_experts":256}"#,
        )
        .unwrap();
        assert_eq!(detect_model_family(&d_q4_legacy).unwrap(), ModelFamilyId::Qwen4);

        // 2. Qwen4Exp (Qwen3.8-Flash-Next)
        let d_q4e = base.join("q4_exp_next");
        fs::create_dir_all(&d_q4e).unwrap();
        fs::write(
            d_q4e.join("config.json"),
            r#"{"model_type":"qwen4_exp","text_config":{"hidden_size":2560,"num_experts":512}}"#,
        )
        .unwrap();
        assert_eq!(detect_model_family(&d_q4e).unwrap(), ModelFamilyId::Qwen4Exp);

        // 3. Qwen3.8 (dense qwen3_5 without num_experts)
        let d_q38 = base.join("q38");
        fs::create_dir_all(&d_q38).unwrap();
        fs::write(d_q38.join("config.json"), r#"{"model_type":"qwen3_5","hidden_size":5120}"#).unwrap();
        assert_eq!(detect_model_family(&d_q38).unwrap(), ModelFamilyId::Qwen38);

        // 4. Gemma-4 (dense 31B -> Gemma4; MoE 26B-A4B with enable_moe_block:true -> BlockSpec)
        let d_g4 = base.join("g4");
        fs::create_dir_all(&d_g4).unwrap();
        fs::write(d_g4.join("config.json"), r#"{"model_type":"gemma4"}"#).unwrap();
        assert_eq!(detect_model_family(&d_g4).unwrap(), ModelFamilyId::Gemma4);

        let d_g4_moe = base.join("g4_moe");
        fs::create_dir_all(&d_g4_moe).unwrap();
        fs::write(
            d_g4_moe.join("config.json"),
            r#"{"model_type":"gemma4","architectures":["Gemma4ForConditionalGeneration"],"text_config":{"model_type":"gemma4_text","enable_moe_block":true,"num_experts":128,"top_k_experts":8,"num_hidden_layers":30,"hidden_size":2816,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":256,"vocab_size":262144}}"#,
        )
        .unwrap();
        assert_ne!(
            detect_model_family(&d_g4_moe).ok(),
            Some(ModelFamilyId::Gemma4),
            "Gemma-4 MoE (enable_moe_block=true) must never route to dense Gemma4Engine"
        );

        // 5. Inkling-2
        let d_i2 = base.join("i2");
        fs::create_dir_all(&d_i2).unwrap();
        fs::write(d_i2.join("config.json"), r#"{"model_type":"inkling2_loop"}"#).unwrap();
        assert_eq!(detect_model_family(&d_i2).unwrap(), ModelFamilyId::Inkling2);

        // 6. DeepSeek-V4.1 (backbone/config.json)
        let d_ds = base.join("ds41");
        fs::create_dir_all(d_ds.join("backbone")).unwrap();
        fs::write(
            d_ds.join("backbone").join("config.json"),
            r#"{"model_type":"deepseek_v4","engram_layer_ids":[1,14]}"#,
        )
        .unwrap();
        assert_eq!(detect_model_family(&d_ds).unwrap(), ModelFamilyId::DeepSeekV41);

        // 7. OLMoE .ccn file
        let f_ccn = base.join("olmoe.ccn");
        fs::write(&f_ccn, b"CCN1").unwrap();
        assert_eq!(detect_model_family(&f_ccn).unwrap(), ModelFamilyId::OlmoeCcn);

        // Unknown / invented architecture rejected clearly
        let d_unk = base.join("galactic");
        fs::create_dir_all(&d_unk).unwrap();
        fs::write(
            d_unk.join("config.json"),
            r#"{"model_type":"galactic_v9","architectures":["GalacticForCausalLM"]}"#,
        )
        .unwrap();
        let err = detect_model_family(&d_unk).unwrap_err();
        assert!(err.contains("galactic_v9"), "expected model_type in err: {err}");
        assert!(err.contains("Qwen4") && err.contains("DeepSeek-V4.1"), "expected families in err: {err}");

        // Exact parity with legacy per-model `is_*_dir` predicates across all 6 directory families
        assert!(crate::qwen4::Qwen4Config::is_qwen4_dir(&d_q4));
        assert!(crate::qwen4::Qwen4Config::is_qwen4_dir(&d_q4_legacy));
        assert!(crate::blocks::qwen4_exp::Qwen4ExpConfig::is_qwen4_exp_next_dir(&d_q4e));
        assert!(!crate::qwen4::Qwen4Config::is_qwen4_dir(&d_q4e));
        assert!(crate::qwen38::Qwen38Config::is_qwen38_dir(&d_q38));
        assert!(crate::gemma4::Gemma4Config::is_gemma4_dir(&d_g4));
        assert!(crate::inkling2::Inkling2Config::is_inkling2_dir(&d_i2));
        assert!(cocoon_format::exl3::DeepSeekV41Config::is_dsv41_dir(&d_ds));
        assert!(!crate::qwen4::Qwen4Config::is_qwen4_dir(&d_unk));
        assert!(!cocoon_format::exl3::DeepSeekV41Config::is_dsv41_dir(&d_unk));

        // Regression check: `model_type: "deepseek_v3"` (e.g. Kimi-K2/K3) MUST NOT match DeepSeekV41
        let d_kimi = base.join("kimi_k2_dsv3");
        fs::create_dir_all(&d_kimi).unwrap();
        fs::write(
            d_kimi.join("config.json"),
            r#"{"model_type":"deepseek_v3","architectures":["DeepseekV3ForCausalLM"],"hidden_size":7168,"num_hidden_layers":61,"num_attention_heads":64,"n_routed_experts":384,"vocab_size":163840}"#,
        )
        .unwrap();
        assert!(!cocoon_format::exl3::DeepSeekV41Config::is_dsv41_dir(&d_kimi));
        let kimi_err = detect_model_family(&d_kimi).expect_err("deepseek_v3 must not hijack deepseek_v41");
        assert!(kimi_err.contains("deepseek_v3"), "err={kimi_err}");

        let _ = fs::remove_dir_all(&base);
    }
}
