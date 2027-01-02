//! `cocoon-horizon-calib` — Zero-Dependency Pure-Rust Horizon S1-F Thinking-Budget Calibrator.
//!
//! Apache-2.0 standalone CLI (`~500 KB`, zero external Rust crates) unifying Egzakta AI Lab's
//! Horizon S1-F calibration methodology (`grid`, `compare` + `C1-C4` paired bootstrap gate, and
//! live OpenAI `sweep` against `cocoon-serve`, vLLM, or SGLang):
//!
//! Subcommands:
//! - `cocoon-horizon-calib grid --run <dir> [--arm S1] [--grid ...] [--min-ratio 1.2] [--max-loss-pp 2.0]`
//!   Simulates candidate thinking-token boundaries `B` on an unbounded exposure run (`raw/<arm>.jsonl`),
//!   matching `horizon/calib/grid.py` exactly.
//! - `cocoon-horizon-calib compare --s1 <dir> --s1f <dir> [--arm-s1 S1] [--arm-s1f S1-F] [--gate]`
//!   Runs paired item-level cluster bootstrap (`paired_bootstrap` + `paired_rate_bootstrap`, 10,000
//!   resamples) and computes the locked `C1-C4` gate verdict + per-family delivery table, matching
//!   `horizon/calib/compare.py` and `horizon/calib/stats.py`.
//! - `cocoon-horizon-calib sweep --url http://127.0.0.1:8080 --model <id> [--budgets 64,128,256,512]`
//!   Executes an end-to-end live calibration sweep (unbounded `S1` vs each `thinking_token_budget=B`),
//!   scores exact ground-truth answers across bundled multi-step reasoning families (`calib24`),
//!   computes paired bootstrap CIs + `C1-C4` gate verdicts, and writes a tamper-evident SHA-256 report.

use cocoon_format::crypto::{canonical_json, sha256_hex};
use cocoon_format::json::{escape_json_str, parse_json, JsonValue};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const TOOL_VERSION: &str = "cocoon-horizon-calib/0.9.0-beta";
const DEFAULT_GRID: &[usize] = &[12288, 16384, 20480, 22528, 24576, 28672];
const DEFAULT_BUDGET: usize = 32768;
const FALLBACK_ANSWER_TOKENS: f64 = 384.0;

// C1-C4 locked gate thresholds (docs/GATE-TEMPLATE.md)
const MIN_RATIO: f64 = 1.20;
const MIN_RATIO_CI_LOW: f64 = 1.00;
const MIN_ACC_POINT_PP: f64 = -2.0;
const MIN_ACC_CI_LOW_PP: f64 = -5.0;
const P95_CAP_S: f64 = 3600.0;
const P95_SLACK: f64 = 1.10;

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG (zero external crates)
// ---------------------------------------------------------------------------
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn randrange(&mut self, n: usize) -> usize {
        (self.next_u64() % (n as u64)) as usize
    }
}

// ---------------------------------------------------------------------------
// Paired Bootstrap Statistics (exact port of horizon/calib/stats.py)
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
struct PairedDiffResult {
    diff: f64,
    ci_low: f64,
    ci_high: f64,
}

#[derive(Clone, Debug)]
struct PairedRateResult {
    ratio: f64,
    ratio_ci_low: f64,
    ratio_ci_high: f64,
}

fn percentiles(mut boots: Vec<f64>, alpha: f64) -> (f64, f64) {
    if boots.is_empty() {
        return (0.0, 0.0);
    }
    boots.sort_by(|a, b| a.total_cmp(b));
    let n = boots.len();
    let lo_idx = ((alpha / 2.0) * (n as f64)) as usize;
    let hi_idx = (((1.0 - alpha / 2.0) * (n as f64)) as usize).min(n - 1);
    (boots[lo_idx.min(n - 1)], boots[hi_idx])
}

fn cluster_groups(
    items: &[String],
    clusters: Option<&BTreeMap<String, String>>,
) -> Vec<Vec<String>> {
    let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for item in items {
        let cid = clusters
            .and_then(|m| m.get(item))
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| item.clone());
        groups.entry(cid).or_default().push(item.clone());
    }
    groups.into_values().collect()
}

fn paired_bootstrap(
    a: &BTreeMap<String, Vec<f64>>,
    b: &BTreeMap<String, Vec<f64>>,
    clusters: Option<&BTreeMap<String, String>>,
    n_boot: usize,
    seed: u64,
    alpha: f64,
) -> Result<PairedDiffResult, String> {
    let mut ma: BTreeMap<String, f64> = BTreeMap::new();
    for (k, v) in a {
        if !v.is_empty() {
            ma.insert(k.clone(), v.iter().sum::<f64>() / v.len() as f64);
        }
    }
    let mut mb: BTreeMap<String, f64> = BTreeMap::new();
    for (k, v) in b {
        if !v.is_empty() {
            mb.insert(k.clone(), v.iter().sum::<f64>() / v.len() as f64);
        }
    }
    let items: Vec<String> = ma
        .keys()
        .filter(|k| mb.contains_key(*k))
        .cloned()
        .collect();
    if items.is_empty() {
        return Err("no common items between arms".into());
    }
    let groups = cluster_groups(&items, clusters);
    let sums: Vec<f64> = groups
        .iter()
        .map(|g| g.iter().map(|i| ma[i] - mb[i]).sum::<f64>())
        .collect();
    let sizes: Vec<usize> = groups.iter().map(|g| g.len()).collect();
    let k = groups.len();
    let mut rng = SplitMix64::new(seed);
    let mut boots = Vec::with_capacity(n_boot);
    for _ in 0..n_boot {
        let mut s = 0.0f64;
        let mut m = 0usize;
        for _ in 0..k {
            let j = rng.randrange(k);
            s += sums[j];
            m += sizes[j];
        }
        boots.push(if m > 0 { s / m as f64 } else { 0.0 });
    }
    let (lo, hi) = percentiles(boots, alpha);
    let diff = items.iter().map(|i| ma[i] - mb[i]).sum::<f64>() / items.len() as f64;
    Ok(PairedDiffResult {
        diff,
        ci_low: lo,
        ci_high: hi,
    })
}

#[inline]
fn calc_rate(count: f64, seconds: f64, scale: f64) -> f64 {
    if seconds > 0.0 {
        scale * count / seconds
    } else if count > 0.0 {
        f64::INFINITY
    } else {
        0.0
    }
}

#[inline]
fn calc_ratio(rx: f64, ry: f64) -> f64 {
    if ry > 0.0 {
        rx / ry
    } else if rx > 0.0 {
        f64::INFINITY
    } else {
        1.0
    }
}

fn paired_rate_bootstrap(
    x: &BTreeMap<String, (f64, f64)>,
    y: &BTreeMap<String, (f64, f64)>,
    clusters: Option<&BTreeMap<String, String>>,
    n_boot: usize,
    seed: u64,
    alpha: f64,
    scale: f64,
) -> Result<PairedRateResult, String> {
    let items: Vec<String> = x
        .keys()
        .filter(|k| y.contains_key(*k))
        .cloned()
        .collect();
    if items.is_empty() {
        return Err("no common items between arms".into());
    }
    let groups = cluster_groups(&items, clusters);
    let gx: Vec<(f64, f64)> = groups
        .iter()
        .map(|g| {
            (
                g.iter().map(|i| x[i].0).sum::<f64>(),
                g.iter().map(|i| x[i].1).sum::<f64>(),
            )
        })
        .collect();
    let gy: Vec<(f64, f64)> = groups
        .iter()
        .map(|g| {
            (
                g.iter().map(|i| y[i].0).sum::<f64>(),
                g.iter().map(|i| y[i].1).sum::<f64>(),
            )
        })
        .collect();
    let k = groups.len();
    let mut rng = SplitMix64::new(seed);
    let mut ratios = Vec::with_capacity(n_boot);
    let mut diffs = Vec::with_capacity(n_boot);
    for _ in 0..n_boot {
        let (mut cx, mut sx, mut cy, mut sy) = (0.0, 0.0, 0.0, 0.0);
        for _ in 0..k {
            let j = rng.randrange(k);
            cx += gx[j].0;
            sx += gx[j].1;
            cy += gy[j].0;
            sy += gy[j].1;
        }
        let rx = calc_rate(cx, sx, scale);
        let ry = calc_rate(cy, sy, scale);
        ratios.push(calc_ratio(rx, ry));
        diffs.push(rx - ry);
    }
    let rx = calc_rate(
        gx.iter().map(|v| v.0).sum(),
        gx.iter().map(|v| v.1).sum(),
        scale,
    );
    let ry = calc_rate(
        gy.iter().map(|v| v.0).sum(),
        gy.iter().map(|v| v.1).sum(),
        scale,
    );
    let (r_lo, r_hi) = percentiles(ratios, alpha);
    let _ = diffs;
    Ok(PairedRateResult {
        ratio: calc_ratio(rx, ry),
        ratio_ci_low: r_lo,
        ratio_ci_high: r_hi,
    })
}

// ---------------------------------------------------------------------------
// Mode 1: Offline Boundary Grid Simulator (exact port of horizon/calib/grid.py)
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
struct GridTask {
    family: String,
    correct: bool,
    generated_tokens: usize,
    think_close_at: Option<usize>,
    wall_s: f64,
}

#[derive(Clone, Debug)]
struct GridFamilyResult {
    lost: usize,
    acc_diff_pp: f64,
    ratio: f64,
}

#[derive(Clone, Debug)]
struct GridResult {
    boundary: usize,
    correct_s1: usize,
    correct: f64,
    lost: usize,
    hours_s1: f64,
    hours: f64,
    ratio: f64,
    acc_diff_pp: f64,
    families: BTreeMap<String, GridFamilyResult>,
}

fn load_grid_tasks(run_dir: &Path, arm: &str) -> Result<Vec<GridTask>, String> {
    let path = run_dir.join("raw").join(format!("{arm}.jsonl"));
    let text = fs::read_to_string(&path)
        .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
    let mut rows = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let jv = parse_json(t)
            .map_err(|e| format!("invalid JSON at {}:{} ({e})", path.display(), idx + 1))?;
        rows.push(jv);
    }
    let mut attempts: BTreeMap<String, &JsonValue> = BTreeMap::new();
    for r in &rows {
        if r.get("kind").and_then(|v| v.as_str()) == Some("attempt")
            && r.get("attempt").and_then(|v| v.as_u64()) == Some(1)
        {
            if let Some(tid) = r.get("task_id").and_then(|v| v.as_str()) {
                attempts.insert(tid.to_string(), r);
            }
        }
    }
    let mut out = Vec::new();
    for r in &rows {
        if r.get("kind").and_then(|v| v.as_str()) != Some("task") {
            continue;
        }
        let tid = r
            .get("task_id")
            .and_then(|v| v.as_str())
            .ok_or("task row missing task_id")?;
        let att = attempts
            .get(tid)
            .ok_or_else(|| format!("task {tid} has no attempt=1 row"))?;
        let family = r
            .get("suite")
            .and_then(|v| v.as_str())
            .unwrap_or("default")
            .to_string();
        let correct = r
            .get("final")
            .and_then(|f| f.get("final_pass"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let generated_tokens = att
            .get("generated_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let think_close_at = att
            .get("think_close_at")
            .and_then(|v| v.as_u64())
            .map(|u| u as usize);
        let wall_s = r.get("wall_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
        out.push(GridTask {
            family,
            correct,
            generated_tokens,
            think_close_at,
            wall_s,
        });
    }
    Ok(out)
}

fn median_f64(mut vals: Vec<f64>) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 1 {
        Some(vals[n / 2])
    } else {
        Some(0.5 * (vals[n / 2 - 1] + vals[n / 2]))
    }
}

fn answer_tokens_by_family(tasks: &[GridTask]) -> BTreeMap<String, f64> {
    let closed_diffs: Vec<f64> = tasks
        .iter()
        .filter_map(|t| {
            t.think_close_at
                .map(|c| t.generated_tokens.saturating_sub(c) as f64)
        })
        .collect();
    let pooled = median_f64(closed_diffs).unwrap_or(FALLBACK_ANSWER_TOKENS);
    let fams: BTreeSet<String> = tasks.iter().map(|t| t.family.clone()).collect();
    let mut out = BTreeMap::new();
    for fam in fams {
        let lens: Vec<f64> = tasks
            .iter()
            .filter(|t| t.family == fam)
            .filter_map(|t| {
                t.think_close_at
                    .map(|c| t.generated_tokens.saturating_sub(c) as f64)
            })
            .collect();
        out.insert(fam, median_f64(lens).unwrap_or(pooled));
    }
    out
}

fn sim_ratio(correct: f64, seconds: f64, correct_s1: f64, seconds_s1: f64) -> f64 {
    let r_s1 = if seconds_s1 > 0.0 {
        correct_s1 / seconds_s1
    } else {
        0.0
    };
    let r = if seconds > 0.0 {
        correct / seconds
    } else {
        0.0
    };
    if r_s1 > 0.0 {
        r / r_s1
    } else {
        0.0
    }
}

fn simulate_grid(
    tasks: &[GridTask],
    boundary: usize,
    budget: usize,
    rescue: f64,
) -> GridResult {
    let ans = answer_tokens_by_family(tasks);
    #[derive(Default)]
    struct Acc {
        n: usize,
        correct_s1: usize,
        correct: f64,
        lost: usize,
        seconds_s1: f64,
        seconds: f64,
    }
    let mut fam_acc: BTreeMap<String, Acc> = BTreeMap::new();
    for t in tasks {
        let e = fam_acc.entry(t.family.clone()).or_default();
        e.n += 1;
        if t.correct {
            e.correct_s1 += 1;
        }
        e.seconds_s1 += t.wall_s;
        let forced = match t.think_close_at {
            None => true,
            Some(c) => c > boundary,
        };
        if forced {
            let tokens = (boundary as f64 + ans[&t.family]).min(budget as f64);
            e.seconds += if t.generated_tokens > 0 {
                t.wall_s * tokens / (t.generated_tokens as f64)
            } else {
                t.wall_s
            };
            if t.correct {
                e.lost += 1;
            }
            e.correct += rescue;
        } else {
            e.seconds += t.wall_s;
            if t.correct {
                e.correct += 1.0;
            }
        }
    }
    let mut families = BTreeMap::new();
    let (mut n_tot, mut cs1_tot, mut c_tot, mut lost_tot, mut s1_tot, mut s_tot) =
        (0usize, 0usize, 0.0f64, 0usize, 0.0f64, 0.0f64);
    for (k, v) in fam_acc {
        n_tot += v.n;
        cs1_tot += v.correct_s1;
        c_tot += v.correct;
        lost_tot += v.lost;
        s1_tot += v.seconds_s1;
        s_tot += v.seconds;
        let acc_diff_pp = if v.n > 0 {
            100.0 * (v.correct - v.correct_s1 as f64) / v.n as f64
        } else {
            0.0
        };
        families.insert(
            k,
            GridFamilyResult {
                lost: v.lost,
                acc_diff_pp,
                ratio: sim_ratio(v.correct, v.seconds, v.correct_s1 as f64, v.seconds_s1),
            },
        );
    }
    GridResult {
        boundary,
        correct_s1: cs1_tot,
        correct: c_tot,
        lost: lost_tot,
        hours_s1: s1_tot / 3600.0,
        hours: s_tot / 3600.0,
        ratio: sim_ratio(c_tot, s_tot, cs1_tot as f64, s1_tot),
        acc_diff_pp: if n_tot > 0 {
            100.0 * (c_tot - cs1_tot as f64) / n_tot as f64
        } else {
            0.0
        },
        families,
    }
}

fn format_quantiles(mut vals: Vec<usize>) -> String {
    if vals.is_empty() {
        return "-".into();
    }
    vals.sort_unstable();
    let qs = [0.50f64, 0.75, 0.90, 0.95, 1.00];
    qs.iter()
        .map(|&q| {
            let idx = ((q * (vals.len() - 1) as f64).round() as usize).min(vals.len() - 1);
            format!("p{} {}", (q * 100.0) as usize, vals[idx])
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn render_grid_report(
    tasks: &[GridTask],
    grid: &[usize],
    min_ratio: f64,
    max_loss_pp: f64,
    budget: usize,
    rescue: f64,
) -> String {
    let results: Vec<GridResult> = grid
        .iter()
        .map(|&b| simulate_grid(tasks, b, budget, rescue))
        .collect();
    let fams: Vec<String> = tasks
        .iter()
        .map(|t| t.family.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let closed_correct: Vec<usize> = tasks
        .iter()
        .filter(|t| t.correct)
        .filter_map(|t| t.think_close_at)
        .collect();
    let correct_cnt = tasks.iter().filter(|t| t.correct).count();
    let capped = tasks.iter().filter(|t| t.think_close_at.is_none()).count();
    let hours_s1 = results.first().map(|r| r.hours_s1).unwrap_or(0.0);

    let mut lines = vec![
        format!("# Boundary grid from {} unbounded tasks", tasks.len()),
        String::new(),
        format!(
            "Correct {correct_cnt}, thinking never closed (capped) {capped}, hours {hours_s1:.2} (sum of task wall time)."
        ),
        String::new(),
        format!(
            "Thinking tokens at close, correct tasks: {}",
            format_quantiles(closed_correct)
        ),
        String::new(),
        "Per family, thinking tokens at close of the correct tasks:".to_string(),
        String::new(),
    ];
    for fam in &fams {
        let vals: Vec<usize> = tasks
            .iter()
            .filter(|t| &t.family == fam && t.correct)
            .filter_map(|t| t.think_close_at)
            .collect();
        let n_fam = tasks.iter().filter(|t| &t.family == fam).count();
        lines.push(format!(
            "- {fam}: n {n_fam}, correct {}, {}",
            vals.len(),
            format_quantiles(vals)
        ));
    }
    let how = if rescue > 0.0 {
        format!("rescue {rescue} of each forced task credited as correct")
    } else {
        "no rescue; a forced task counts as wrong, so the loss is an upper bound".into()
    };
    lines.push(String::new());
    lines.push(format!(
        "Simulation ({how}; forced tokens = B + median answer, at most the budget {budget}):"
    ));
    lines.push(String::new());
    let fam_hdr = fams
        .iter()
        .map(|f| format!("{f} ratio / lost / diff pp"))
        .collect::<Vec<_>>()
        .join(" | ");
    lines.push(format!(
        "| B | correct | lost | hours | correct/h ratio | accuracy diff pp | {fam_hdr} |"
    ));
    lines.push(format!("|---|---|---|---|---|---|{}", "---|".repeat(fams.len())));
    for r in &results {
        let cells = fams
            .iter()
            .map(|f| {
                if let Some(fr) = r.families.get(f) {
                    format!("x{:.3} / {} / {:+.2}", fr.ratio, fr.lost, fr.acc_diff_pp)
                } else {
                    "-".into()
                }
            })
            .collect::<Vec<_>>()
            .join(" | ");
        lines.push(format!(
            "| {} | {:.1} of {} | {} | {:.2} of {:.2} | x{:.3} | {:+.2} | {} |",
            r.boundary, r.correct, r.correct_s1, r.lost, r.hours, r.hours_s1, r.ratio, r.acc_diff_pp, cells
        ));
    }
    let mut sorted = results.clone();
    sorted.sort_by_key(|r| r.boundary);
    let pick = sorted
        .iter()
        .find(|r| r.acc_diff_pp >= -max_loss_pp && r.ratio >= min_ratio);
    let verdict = match pick {
        Some(p) => format!("pick: {}", p.boundary),
        None => "pick: none (no candidate meets both; widen the grid or accept FAIL)".into(),
    };
    lines.push(String::new());
    lines.push(format!(
        "Rule: smallest B with accuracy diff >= -{max_loss_pp} pp and ratio >= {min_ratio}. {verdict}"
    ));
    lines.join("\n") + "\n"
}

// ---------------------------------------------------------------------------
// Mode 2: Paired Arm Comparator & C1-C4 Gate (exact port of horizon/calib/compare.py)
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
struct ArmTask {
    family: String,
    correct: bool,
    wall_s: f64,
    seconds: f64,
}

#[derive(Clone, Debug)]
struct Arm {
    name: String,
    tasks: BTreeMap<String, ArmTask>,
    hours: f64,
}

fn apportion(work_tokens: &[f64], wall_s: f64) -> Vec<f64> {
    let total: f64 = work_tokens.iter().sum();
    if total <= 0.0 {
        if work_tokens.is_empty() {
            return Vec::new();
        }
        return vec![wall_s / work_tokens.len() as f64; work_tokens.len()];
    }
    work_tokens
        .iter()
        .map(|&w| wall_s * w / total)
        .collect()
}

fn load_arm(run_dir: &Path, arm: &str) -> Result<Arm, String> {
    let path = run_dir.join("raw").join(format!("{arm}.jsonl"));
    let text = fs::read_to_string(&path)
        .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
    let mut rows = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        rows.push(
            parse_json(t)
                .map_err(|e| format!("invalid JSON at {}:{} ({e})", path.display(), idx + 1))?,
        );
    }
    let mut segments: BTreeMap<String, &JsonValue> = BTreeMap::new();
    let mut task_rows: Vec<&JsonValue> = Vec::new();
    for r in &rows {
        let kind = r.get("kind").and_then(|v| v.as_str()).unwrap_or("");
        if kind == "segment" && r.get("complete").and_then(|v| v.as_bool()) == Some(true) {
            if let Some(blk) = r.get("block").map(canonical_json) {
                segments.insert(blk, r);
            }
        } else if kind == "task" {
            let scorable = r
                .get("final")
                .and_then(|f| f.get("scorable"))
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            if scorable {
                task_rows.push(r);
            }
        }
    }
    let mut out = Arm {
        name: arm.to_string(),
        tasks: BTreeMap::new(),
        hours: 0.0,
    };
    for (blk, seg) in segments {
        let wall = seg.get("clock_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
        out.hours += wall / 3600.0;
        let seg_tasks: Vec<&JsonValue> = task_rows
            .iter()
            .copied()
            .filter(|t| t.get("block").map(canonical_json).as_deref() == Some(blk.as_str()))
            .collect();
        let works: Vec<f64> = seg_tasks
            .iter()
            .map(|t| t.get("work_tokens").and_then(|v| v.as_f64()).unwrap_or(0.0))
            .collect();
        let shares = apportion(&works, wall);
        for (t, share) in seg_tasks.into_iter().zip(shares) {
            let tid = t
                .get("task_id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let fam = t
                .get("suite")
                .and_then(|v| v.as_str())
                .unwrap_or("default")
                .to_string();
            let correct = t
                .get("final")
                .and_then(|f| f.get("final_pass"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let wall_s = t.get("wall_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
            out.tasks.insert(
                tid,
                ArmTask {
                    family: fam,
                    correct,
                    wall_s,
                    seconds: share,
                },
            );
        }
    }
    Ok(out)
}

fn p95_f64(mut vals: Vec<f64>) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = ((0.95 * (vals.len() - 1) as f64).round() as usize).min(vals.len() - 1);
    vals[idx]
}

#[derive(Clone, Debug)]
struct PairSummary {
    n: usize,
    correct_s1: usize,
    correct_s1f: usize,
    ratio: PairedRateResult,
    accuracy: PairedDiffResult,
    lost: Vec<String>,
    rescued: Vec<String>,
}

#[derive(Clone, Debug)]
struct CompareSummary {
    pooled: PairSummary,
    hours_s1: f64,
    hours_s1f: f64,
    p95_s1: f64,
    p95_s1f: f64,
    families: BTreeMap<String, PairSummary>,
}

fn compute_pair(s1: &Arm, s1f: &Arm, ids: &[String], n_boot: usize) -> Result<PairSummary, String> {
    let mut x = BTreeMap::new();
    let mut y = BTreeMap::new();
    let mut acc_x = BTreeMap::new();
    let mut acc_y = BTreeMap::new();
    let mut c1 = 0usize;
    let mut c2 = 0usize;
    let mut lost = Vec::new();
    let mut rescued = Vec::new();
    for id in ids {
        let t1 = &s1.tasks[id];
        let t2 = &s1f.tasks[id];
        if t1.correct {
            c1 += 1;
        }
        if t2.correct {
            c2 += 1;
        }
        if t1.correct && !t2.correct {
            lost.push(id.clone());
        } else if t2.correct && !t1.correct {
            rescued.push(id.clone());
        }
        let v2 = if t2.correct { 1.0 } else { 0.0 };
        let v1 = if t1.correct { 1.0 } else { 0.0 };
        x.insert(id.clone(), (v2, t2.seconds));
        y.insert(id.clone(), (v1, t1.seconds));
        acc_x.insert(id.clone(), vec![v2]);
        acc_y.insert(id.clone(), vec![v1]);
    }
    let ratio = paired_rate_bootstrap(&x, &y, None, n_boot, 0, 0.05, 3600.0)?;
    let accuracy = paired_bootstrap(&acc_x, &acc_y, None, n_boot, 0, 0.05)?;
    Ok(PairSummary {
        n: ids.len(),
        correct_s1: c1,
        correct_s1f: c2,
        ratio,
        accuracy,
        lost,
        rescued,
    })
}

fn compare_arms(s1: &Arm, s1f: &Arm, n_boot: usize) -> Result<CompareSummary, String> {
    let ids: Vec<String> = s1
        .tasks
        .keys()
        .filter(|id| s1f.tasks.contains_key(*id))
        .cloned()
        .collect();
    if ids.is_empty() {
        return Err("no common tasks between S1 and S1-F arms".into());
    }
    let pooled = compute_pair(s1, s1f, &ids, n_boot)?;
    let hours_s1 = ids.iter().map(|i| s1.tasks[i].seconds).sum::<f64>() / 3600.0;
    let hours_s1f = ids.iter().map(|i| s1f.tasks[i].seconds).sum::<f64>() / 3600.0;
    let p95_s1 = p95_f64(ids.iter().map(|i| s1.tasks[i].wall_s).collect());
    let p95_s1f = p95_f64(ids.iter().map(|i| s1f.tasks[i].wall_s).collect());
    let fams: BTreeSet<String> = ids.iter().map(|i| s1.tasks[i].family.clone()).collect();
    let mut families = BTreeMap::new();
    for fam in fams {
        let f_ids: Vec<String> = ids
            .iter()
            .filter(|i| s1.tasks[*i].family == fam)
            .cloned()
            .collect();
        families.insert(fam, compute_pair(s1, s1f, &f_ids, n_boot)?);
    }
    Ok(CompareSummary {
        pooled,
        hours_s1,
        hours_s1f,
        p95_s1,
        p95_s1f,
        families,
    })
}

fn eval_gate(
    ratio: (f64, f64, f64),
    acc_pp: (f64, f64, f64),
    p95: (f64, f64),
) -> (&'static str, Vec<(&'static str, String, String, &'static str)>) {
    let (rp, rlo, rhi) = ratio;
    let (ap, alo, ahi) = acc_pp;
    let (p1, p2) = p95;
    let deadline = P95_CAP_S.min(P95_SLACK * p1);
    let c1 = if rp >= MIN_RATIO && rlo > MIN_RATIO_CI_LOW {
        "PASS"
    } else if rhi < MIN_RATIO {
        "FAIL"
    } else {
        "INCONCLUSIVE"
    };
    let c2 = if ap >= MIN_ACC_POINT_PP {
        "PASS"
    } else if ahi < MIN_ACC_POINT_PP {
        "FAIL"
    } else {
        "INCONCLUSIVE"
    };
    let c3 = if alo >= MIN_ACC_CI_LOW_PP {
        "PASS"
    } else if ap < MIN_ACC_CI_LOW_PP {
        "FAIL"
    } else {
        "INCONCLUSIVE"
    };
    let c4 = if p2 <= deadline { "PASS" } else { "FAIL" };
    let rows = vec![
        (
            "C1",
            format!("correct/h S1-F / S1: point >= {MIN_RATIO:.2}, CI low > {MIN_RATIO_CI_LOW:.2}"),
            format!("x{rp:.3} ({rlo:.3} .. {rhi:.3})"),
            c1,
        ),
        (
            "C2",
            format!("accuracy S1-F - S1, point >= {MIN_ACC_POINT_PP:.1} pp"),
            format!("{ap:+.2} pp"),
            c2,
        ),
        (
            "C3",
            format!("accuracy S1-F - S1, CI low >= {MIN_ACC_CI_LOW_PP:.1} pp"),
            format!("{alo:+.2} .. {ahi:+.2} pp"),
            c3,
        ),
        (
            "C4",
            format!("p95 task time S1-F <= min({P95_CAP_S:.0}, {P95_SLACK:.2} x p95 S1)"),
            format!("{p2:.2} s vs {deadline:.2} s"),
            c4,
        ),
    ];
    let verdict = if rows.iter().any(|r| r.3 == "FAIL") {
        "FAIL"
    } else if rows.iter().any(|r| r.3 == "INCONCLUSIVE") {
        "INCONCLUSIVE"
    } else {
        "PASS"
    };
    (verdict, rows)
}

fn render_compare_report(s1: &Arm, s1f: &Arm, n_boot: usize, gate: bool) -> Result<String, String> {
    let r = compare_arms(s1, s1f, n_boot)?;
    let c1 = r.pooled.correct_s1;
    let c2 = r.pooled.correct_s1f;
    let h1 = r.hours_s1;
    let h2 = r.hours_s1f;
    let rate1 = if h1 > 0.0 { c1 as f64 / h1 } else { 0.0 };
    let rate2 = if h2 > 0.0 { c2 as f64 / h2 } else { 0.0 };
    let mut lines = vec![
        format!("# {} vs {}: {} paired tasks", s1f.name, s1.name, r.pooled.n),
        String::new(),
        "| arm | correct | hours (paired tasks' share of segment wall) | correct/h | p95 task wall s |"
            .to_string(),
        "|---|---|---|---|---|".to_string(),
        format!(
            "| {} | {} | {:.4} | {:.1} | {:.2} |",
            s1.name, c1, h1, rate1, r.p95_s1
        ),
        format!(
            "| {} | {} | {:.4} | {:.1} | {:.2} |",
            s1f.name, c2, h2, rate2, r.p95_s1f
        ),
        String::new(),
        format!(
            "correct/h ratio x{:.3} (95% CI {:.3} .. {:.3}); accuracy {:+.2} pp (95% CI {:+.2} .. {:+.2}); lost {}, rescued {}; paired item bootstrap, {} resamples.",
            r.pooled.ratio.ratio,
            r.pooled.ratio.ratio_ci_low,
            r.pooled.ratio.ratio_ci_high,
            100.0 * r.pooled.accuracy.diff,
            100.0 * r.pooled.accuracy.ci_low,
            100.0 * r.pooled.accuracy.ci_high,
            r.pooled.lost.len(),
            r.pooled.rescued.len(),
            n_boot
        ),
        String::new(),
        "| family | n | correct S1 / S1-F | ratio | ratio CI | accuracy pp | accuracy CI | lost | rescued |"
            .to_string(),
        "|---|---|---|---|---|---|---|---|---|".to_string(),
    ];
    for (fam, f) in &r.families {
        lines.push(format!(
            "| {} | {} | {} / {} | x{:.3} | {:.3} .. {:.3} | {:+.2} | {:+.2} .. {:+.2} | {} | {} |",
            fam,
            f.n,
            f.correct_s1,
            f.correct_s1f,
            f.ratio.ratio,
            f.ratio.ratio_ci_low,
            f.ratio.ratio_ci_high,
            100.0 * f.accuracy.diff,
            100.0 * f.accuracy.ci_low,
            100.0 * f.accuracy.ci_high,
            f.lost.len(),
            f.rescued.len()
        ));
    }
    lines.push(String::new());
    lines.push(format!(
        "Lost: {}",
        if r.pooled.lost.is_empty() {
            "none".into()
        } else {
            r.pooled.lost.join(", ")
        }
    ));
    lines.push(format!(
        "Rescued: {}",
        if r.pooled.rescued.is_empty() {
            "none".into()
        } else {
            r.pooled.rescued.join(", ")
        }
    ));
    if gate {
        let (verdict, rows) = eval_gate(
            (
                r.pooled.ratio.ratio,
                r.pooled.ratio.ratio_ci_low,
                r.pooled.ratio.ratio_ci_high,
            ),
            (
                100.0 * r.pooled.accuracy.diff,
                100.0 * r.pooled.accuracy.ci_low,
                100.0 * r.pooled.accuracy.ci_high,
            ),
            (r.p95_s1, r.p95_s1f),
        );
        let delivery = r
            .families
            .iter()
            .map(|(fam, f)| {
                let lo = 100.0 * f.accuracy.ci_low;
                format!(
                    "{fam} {} (CI low {lo:+.2} pp)",
                    if lo >= MIN_ACC_CI_LOW_PP { "yes" } else { "no" }
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        lines.push(String::new());
        lines.push("## Gate (C1-C4 pooled; C5 integrity checked separately)".into());
        lines.push(String::new());
        lines.push("| # | criterion | value | outcome |".into());
        lines.push("|---|---|---|---|".into());
        for (c, desc, val, out) in rows {
            lines.push(format!("| {c} | {desc} | {val} | {out} |"));
        }
        lines.push(String::new());
        lines.push(format!(
            "Verdict: {verdict} (C1-C4 pooled). Delivery per family: {delivery}"
        ));
    }
    Ok(lines.join("\n") + "\n")
}

// ---------------------------------------------------------------------------
// Mode 3: Live OpenAI S1-F Calibration Sweep (`calib24` bundled verified set)
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
struct CalibPrompt {
    id: String,
    family: String,
    prompt: String,
    expected: String,
}

fn builtin_calib24() -> Vec<CalibPrompt> {
    let raw: &[(&str, &str, &str, &str)] = &[
        // Family 1: arithmetic_chain (8 tasks)
        ("arith-01", "arithmetic_chain", "Compute (37 * 29) + (43 * 18) - 215. Show brief steps and put only the final integer on the last line.", "1632"),
        ("arith-02", "arithmetic_chain", "Compute (125 * 36) / 15 + 84 * 7. Show brief steps and put only the final integer on the last line.", "888"),
        ("arith-03", "arithmetic_chain", "Compute 19^2 + 23^2 - 17^2. Show brief steps and put only the final integer on the last line.", "601"),
        ("arith-04", "arithmetic_chain", "What is the remainder when (47 * 53 + 61 * 29) is divided by 13? Put only the final integer on the last line.", "9"),
        ("arith-05", "arithmetic_chain", "Find the sum of all integers from 15 to 45 inclusive. Put only the final integer on the last line.", "930"),
        ("arith-06", "arithmetic_chain", "Compute 2^10 - 3^5 + 5^3. Put only the final integer on the last line.", "906"),
        ("arith-07", "arithmetic_chain", "What is the greatest common divisor (GCD) of 1071 and 462? Put only the final integer on the last line.", "21"),
        ("arith-08", "arithmetic_chain", "Compute the sum of the digits of 999 * 73. Put only the final integer on the last line.", "27"),
        // Family 2: algebra_word (8 tasks)
        ("alg-01", "algebra_word", "Two numbers sum to 84 and their difference is 18. What is the product of the two numbers? Put only the final integer on the last line.", "1683"),
        ("alg-02", "algebra_word", "A train travels 180 km at 60 km/h and then 240 km at 80 km/h. What is its average speed in km/h for the whole trip? Put only the final integer on the last line.", "70"),
        ("alg-03", "algebra_word", "If 3x + 2y = 42 and 5x - 2y = 22, what is x * y? Put only the final integer on the last line.", "72"),
        ("alg-04", "algebra_word", "A store raises a 250 dollar item by 20% and then applies a 15% discount to the new price. What is the final price in dollars? Put only the final integer on the last line.", "255"),
        ("alg-05", "algebra_word", "A rectangular garden has perimeter 92 meters and its length is 6 meters more than its width. What is its area in square meters? Put only the final integer on the last line.", "520"),
        ("alg-06", "algebra_word", "Pipe A fills a tank in 6 hours and Pipe B fills it in 12 hours. Both run together for 2 hours, then Pipe A turns off. How many MORE hours does Pipe B alone need to finish filling the tank? Put only the final integer on the last line.", "6"),
        ("alg-07", "algebra_word", "Three consecutive odd integers have a sum of 111. What is the largest of the three integers? Put only the final integer on the last line.", "39"),
        ("alg-08", "algebra_word", "In a class of 45 students, 28 study Python, 24 study Rust, and 5 study neither. How many students study both Python and Rust? Put only the final integer on the last line.", "12"),
        // Family 3: combinatorics_logic (8 tasks)
        ("comb-01", "combinatorics_logic", "How many distinct ways can you choose a committee of 3 people from a group of 10 people? Put only the final integer on the last line.", "120"),
        ("comb-02", "combinatorics_logic", "How many positive integers from 1 to 200 inclusive are divisible by 3 or 5? Put only the final integer on the last line.", "93"),
        ("comb-03", "combinatorics_logic", "A sequence starts a_1 = 2, a_2 = 5, and a_n = 2*a_{n-1} - a_{n-2} + 2 for n >= 3. What is a_7? Put only the final integer on the last line.", "50"),
        ("comb-04", "combinatorics_logic", "How many trailing zeros are in 50 factorial (50!)? Put only the final integer on the last line.", "12"),
        ("comb-05", "combinatorics_logic", "How many distinct 4-letter permutations can be formed from the letters of the word 'DATA'? Put only the final integer on the last line.", "12"),
        ("comb-06", "combinatorics_logic", "A 6x6 grid has 36 unit squares. How many total squares of all sizes (1x1 through 6x6) exist in this grid? Put only the final integer on the last line.", "91"),
        ("comb-07", "combinatorics_logic", "What is the 10th prime number (where 2 is the 1st prime)? Put only the final integer on the last line.", "29"),
        ("comb-08", "combinatorics_logic", "How many positive divisors does 360 have? Put only the final integer on the last line.", "24"),
    ];
    raw.iter()
        .map(|&(id, fam, p, exp)| CalibPrompt {
            id: id.into(),
            family: fam.into(),
            prompt: p.into(),
            expected: exp.into(),
        })
        .collect()
}

fn load_calib_set(set_spec: &str, limit: Option<usize>) -> Result<Vec<CalibPrompt>, String> {
    let mut items = if set_spec.eq_ignore_ascii_case("calib24") {
        builtin_calib24()
    } else {
        let raw = fs::read_to_string(set_spec)
            .map_err(|e| format!("failed reading calibration set '{set_spec}': {e}"))?;
        let mut out = Vec::new();
        for (idx, line) in raw.lines().enumerate() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            let jv = parse_json(t)
                .map_err(|e| format!("invalid JSON on line {}: {e}", idx + 1))?;
            let id = jv
                .get("id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("task-{idx:03}"));
            let family = jv
                .get("family")
                .and_then(|v| v.as_str())
                .unwrap_or("custom")
                .to_string();
            let prompt = jv
                .get("prompt")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("line {} missing 'prompt'", idx + 1))?
                .to_string();
            let expected = jv
                .get("expected")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("line {} missing 'expected'", idx + 1))?
                .to_string();
            out.push(CalibPrompt {
                id,
                family,
                prompt,
                expected,
            });
        }
        out
    };
    if let Some(lim) = limit {
        items.truncate(lim);
    }
    Ok(items)
}

fn extract_final_integer(text: &str) -> Option<String> {
    let mut last_num: Option<String> = None;
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let neg = bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit();
        if bytes[i].is_ascii_digit() || neg {
            let start = i;
            if neg {
                i += 1;
            }
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b',') {
                i += 1;
            }
            let cleaned: String = text[start..i].chars().filter(|&c| c != ',').collect();
            if cleaned.parse::<i64>().is_ok() {
                last_num = Some(cleaned);
            }
        } else {
            i += 1;
        }
    }
    last_num
}

fn parse_http_url(url: &str) -> Result<(String, u16, String), String> {
    let s = url.trim().trim_end_matches('/');
    let rest = s
        .strip_prefix("http://")
        .ok_or_else(|| format!("only plain http:// URLs are supported (got '{url}')"))?;
    let (host_port, base_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    let (host, port) = match host_port.rfind(':') {
        Some(idx) => {
            let p = host_port[idx + 1..]
                .parse::<u16>()
                .map_err(|_| format!("invalid port in '{url}'"))?;
            (host_port[..idx].to_string(), p)
        }
        None => (host_port.to_string(), 80u16),
    };
    let path = if base_path.ends_with("/v1/chat/completions") {
        base_path.to_string()
    } else if base_path.ends_with("/v1") {
        format!("{base_path}/chat/completions")
    } else {
        format!("{base_path}/v1/chat/completions")
    };
    Ok((host, port, path))
}

fn decode_chunked(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len());
    let mut pos = 0usize;
    while pos < body.len() {
        let Some(rel) = body[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let sz_line = std::str::from_utf8(&body[pos..pos + rel])
            .unwrap_or("0")
            .split(';')
            .next()
            .unwrap_or("0")
            .trim();
        let Ok(sz) = usize::from_str_radix(sz_line, 16) else {
            break;
        };
        pos += rel + 2;
        if sz == 0 || pos + sz > body.len() {
            break;
        }
        out.extend_from_slice(&body[pos..pos + sz]);
        pos += sz + 2;
    }
    out
}

#[derive(Clone, Debug)]
struct LiveCallResult {
    content: String,
    completion_tokens: u64,
    wall_s: f64,
    horizon_forced: bool,
}

#[allow(clippy::too_many_arguments)]
fn post_chat_completion(
    host: &str,
    port: u16,
    path: &str,
    api_key: Option<&str>,
    model: &str,
    prompt: &str,
    max_tokens: usize,
    think_budget: Option<usize>,
    timeout_secs: u64,
) -> Result<LiveCallResult, String> {
    let budget_part = match think_budget {
        Some(b) => format!(",\"thinking_token_budget\":{b}"),
        None => String::new(),
    };
    let body = format!(
        "{{\"model\":{},\"messages\":[{{\"role\":\"user\",\"content\":{}}}],\"temperature\":0.0,\"max_tokens\":{max_tokens},\"stream\":false{budget_part}}}",
        escape_json_str(model),
        escape_json_str(prompt),
    );
    let auth_hdr = match api_key {
        Some(k) if !k.is_empty() => format!("Authorization: Bearer {k}\r\n"),
        _ => String::new(),
    };
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\n{auth_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );

    let t0 = Instant::now();
    let mut stream = TcpStream::connect((host, port))
        .map_err(|e| format!("TCP connect {host}:{port} failed: {e}"))?;
    let dur = Duration::from_secs(timeout_secs);
    let _ = stream.set_read_timeout(Some(dur));
    let _ = stream.set_write_timeout(Some(dur));
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write failed: {e}"))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("read failed: {e}"))?;
    let wall_s = t0.elapsed().as_secs_f64();

    let hdr_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or("malformed HTTP response")?;
    let hdr_str = std::str::from_utf8(&raw[..hdr_end]).unwrap_or("");
    let status = hdr_str
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let chunked = hdr_str
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    let body_bytes = if chunked {
        decode_chunked(&raw[hdr_end + 4..])
    } else {
        raw[hdr_end + 4..].to_vec()
    };
    let body_str = String::from_utf8_lossy(&body_bytes);
    if status != 200 {
        return Err(format!("HTTP {status}: {}", &body_str[..body_str.len().min(300)]));
    }
    let jv = parse_json(&body_str).map_err(|e| format!("invalid response JSON: {e}"))?;
    let content = jv
        .get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let completion_tokens = jv
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let horizon_forced = jv
        .get("cocoon_stats")
        .and_then(|s| s.get("horizon_forced"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    Ok(LiveCallResult {
        content,
        completion_tokens,
        wall_s,
        horizon_forced,
    })
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[allow(clippy::too_many_arguments)]
fn run_live_sweep(
    url: &str,
    api_key: Option<&str>,
    model: &str,
    set_spec: &str,
    budgets: &[usize],
    max_tokens: usize,
    limit: Option<usize>,
    n_boot: usize,
    timeout_secs: u64,
    out_path: Option<&Path>,
) -> Result<(), String> {
    let (host, port, path) = parse_http_url(url)?;
    let prompts = load_calib_set(set_spec, limit)?;
    if prompts.is_empty() {
        return Err("calibration prompt set is empty".into());
    }
    eprintln!(
        "[cocoon-horizon-calib] Live Sweep | target={url} | model={model} | set={set_spec} ({} tasks) | budgets={budgets:?} | max_tokens={max_tokens}",
        prompts.len()
    );

    // 1. Unbounded S1 baseline arm
    let mut s1_arm = Arm {
        name: "S1".into(),
        tasks: BTreeMap::new(),
        hours: 0.0,
    };
    let mut s1_tokens = 0u64;
    let t_s1 = Instant::now();
    for (idx, p) in prompts.iter().enumerate() {
        let res = post_chat_completion(
            &host,
            port,
            &path,
            api_key,
            model,
            &p.prompt,
            max_tokens,
            None,
            timeout_secs,
        )?;
        let got = extract_final_integer(&res.content);
        let correct = got.as_deref() == Some(p.expected.as_str());
        s1_tokens += res.completion_tokens;
        s1_arm.tasks.insert(
            p.id.clone(),
            ArmTask {
                family: p.family.clone(),
                correct,
                wall_s: res.wall_s,
                seconds: res.wall_s,
            },
        );
        if (idx + 1) % 8 == 0 || idx + 1 == prompts.len() {
            eprintln!(
                "[cocoon-horizon-calib]   S1 unbounded: {}/{} tasks done ({:.1}s)",
                idx + 1,
                prompts.len(),
                t_s1.elapsed().as_secs_f64()
            );
        }
    }
    s1_arm.hours = s1_arm.tasks.values().map(|t| t.seconds).sum::<f64>() / 3600.0;
    let s1_correct = s1_arm.tasks.values().filter(|t| t.correct).count();
    let s1_wall_sum: f64 = s1_arm.tasks.values().map(|t| t.wall_s).sum();
    let s1_p95 = p95_f64(s1_arm.tasks.values().map(|t| t.wall_s).collect());

    println!("\n==================================================================================");
    println!("  COCOON-HORIZON-CALIB LIVE S1-F SWEEP ({TOOL_VERSION})");
    println!("==================================================================================");
    println!(
        "  Target: {url} | Model: {model} | Tasks: {} | Baseline S1: {}/{} ({:.1}%), {} tok, {:.2}s wall, p95={:.2}s",
        prompts.len(),
        s1_correct,
        prompts.len(),
        100.0 * s1_correct as f64 / prompts.len() as f64,
        s1_tokens,
        s1_wall_sum,
        s1_p95,
    );
    println!("----------------------------------------------------------------------------------");
    println!(
        "  {:>8} | {:>9} | {:>9} | {:>10} | {:>8} | {:>9} | {:>8} | {:>12}",
        "Budget B", "Correct", "Acc Diff", "Correct/h", "Tok Save", "p95 Wall", "Forced", "C1-C4 Gate"
    );
    println!("----------------------------------------------------------------------------------");

    let mut best_pass: Option<(usize, f64, f64)> = None;
    let mut best_feasible: Option<(usize, f64, f64)> = None;
    let mut arm_json_rows = Vec::new();

    for &b in budgets {
        let mut arm = Arm {
            name: format!("S1-F(B={b})"),
            tasks: BTreeMap::new(),
            hours: 0.0,
        };
        let mut tot_toks = 0u64;
        let mut forced_cnt = 0usize;
        for p in &prompts {
            let res = post_chat_completion(
                &host,
                port,
                &path,
                api_key,
                model,
                &p.prompt,
                max_tokens,
                Some(b),
                timeout_secs,
            )?;
            let got = extract_final_integer(&res.content);
            let correct = got.as_deref() == Some(p.expected.as_str());
            tot_toks += res.completion_tokens;
            if res.horizon_forced {
                forced_cnt += 1;
            }
            arm.tasks.insert(
                p.id.clone(),
                ArmTask {
                    family: p.family.clone(),
                    correct,
                    wall_s: res.wall_s,
                    seconds: res.wall_s,
                },
            );
        }
        arm.hours = arm.tasks.values().map(|t| t.seconds).sum::<f64>() / 3600.0;
        let cmp = compare_arms(&s1_arm, &arm, n_boot)?;
        let acc_pp = 100.0 * cmp.pooled.accuracy.diff;
        let acc_lo = 100.0 * cmp.pooled.accuracy.ci_low;
        let acc_hi = 100.0 * cmp.pooled.accuracy.ci_high;
        let (verdict, _) = eval_gate(
            (
                cmp.pooled.ratio.ratio,
                cmp.pooled.ratio.ratio_ci_low,
                cmp.pooled.ratio.ratio_ci_high,
            ),
            (acc_pp, acc_lo, acc_hi),
            (cmp.p95_s1, cmp.p95_s1f),
        );
        let tok_save_pct = if s1_tokens > 0 {
            100.0 * (s1_tokens as f64 - tot_toks as f64) / s1_tokens as f64
        } else {
            0.0
        };
        println!(
            "  {:>8} | {:>4}/{:<4} | {:>+7.2}pp | x{:<9.3} | {:>+7.1}% | {:>8.2}s | {:>3}/{:<4} | {:>12}",
            b,
            cmp.pooled.correct_s1f,
            cmp.pooled.n,
            acc_pp,
            cmp.pooled.ratio.ratio,
            tok_save_pct,
            cmp.p95_s1f,
            forced_cnt,
            prompts.len(),
            verdict
        );
        if verdict == "PASS" && best_pass.is_none() {
            best_pass = Some((b, cmp.pooled.ratio.ratio, tok_save_pct));
        }
        if acc_pp >= MIN_ACC_POINT_PP && cmp.pooled.ratio.ratio >= 1.0 && best_feasible.is_none() {
            best_feasible = Some((b, cmp.pooled.ratio.ratio, tok_save_pct));
        }
        arm_json_rows.push(format!(
            "{{\"budget\":{b},\"correct\":{},\"total\":{},\"acc_diff_pp\":{acc_pp:.3},\"acc_ci_low_pp\":{acc_lo:.3},\"acc_ci_high_pp\":{acc_hi:.3},\"ratio\":{:.4},\"ratio_ci_low\":{:.4},\"ratio_ci_high\":{:.4},\"completion_tokens\":{tot_toks},\"tokens_saved_pct\":{tok_save_pct:.2},\"p95_wall_s\":{:.4},\"horizon_forced\":{forced_cnt},\"gate_verdict\":{}}}",
            cmp.pooled.correct_s1f,
            cmp.pooled.n,
            cmp.pooled.ratio.ratio,
            cmp.pooled.ratio.ratio_ci_low,
            cmp.pooled.ratio.ratio_ci_high,
            cmp.p95_s1f,
            escape_json_str(verdict),
        ));
    }
    println!("==================================================================================");
    let rec_budget = best_pass.or(best_feasible);
    match rec_budget {
        Some((b, ratio, save)) => println!(
            "  RECOMMENDED HORIZON BUDGET: COCOON_THINK_BUDGET={b} (correct/h x{ratio:.3}, token savings {save:+.1}%)"
        ),
        None => println!(
            "  RECOMMENDED HORIZON BUDGET: none met floor on this grid (widen --budgets or increase task count)"
        ),
    }

    if let Some(op) = out_path {
        let payload = format!(
            "{{\"schema\":\"horizon-calib/1\",\"tool\":{},\"created_unix\":{},\"url\":{},\"model\":{},\"set\":{},\"n_tasks\":{},\"s1_correct\":{},\"s1_tokens\":{s1_tokens},\"s1_p95_wall_s\":{s1_p95:.4},\"recommended_budget\":{},\"arms\":[{}]}}",
            escape_json_str(TOOL_VERSION),
            unix_secs(),
            escape_json_str(url),
            escape_json_str(model),
            escape_json_str(set_spec),
            prompts.len(),
            s1_correct,
            rec_budget.map(|x| x.0.to_string()).unwrap_or_else(|| "null".into()),
            arm_json_rows.join(","),
        );
        let digest = sha256_hex(payload.as_bytes());
        let final_json = format!(
            "{},\"report_sha256\":{}}}\n",
            &payload[..payload.len() - 1],
            escape_json_str(&digest)
        );
        fs::write(op, final_json)
            .map_err(|e| format!("failed writing report {}: {e}", op.display()))?;
        println!(
            "  Wrote tamper-evident calibration report -> {} (sha256: {})",
            op.display(),
            &digest[..16]
        );
    }
    Ok(())
}

fn print_usage() {
    eprintln!(
        "{TOOL_VERSION} — Apache-2.0 Zero-Dependency Horizon S1-F Thinking-Budget Calibrator\n\n\
         Usage:\n\
           cocoon-horizon-calib grid    --run <dir> [--arm S1] [--grid 12288,16384,...] [--min-ratio 1.2] [--max-loss-pp 2.0] [--budget 32768] [--rescue 0.0] [--out file]\n\
           cocoon-horizon-calib compare --s1 <dir> --s1f <dir> [--arm-s1 S1] [--arm-s1f S1-F] [--n-boot 10000] [--gate] [--out file]\n\
           cocoon-horizon-calib sweep   --url http://127.0.0.1:8080 --model <id> [--budgets 64,128,256,512] [--set calib24|path.jsonl] [--max-tokens 768] [--limit N] [--out report.json]"
    );
}

fn parse_usize_list(s: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        out.push(
            t.parse::<usize>()
                .map_err(|_| format!("invalid integer '{t}' in list '{s}'"))?,
        );
    }
    if out.is_empty() {
        return Err(format!("empty integer list '{s}'"));
    }
    Ok(out)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || matches!(args[1].as_str(), "-h" | "--help") {
        print_usage();
        std::process::exit(if args.len() < 2 { 1 } else { 0 });
    }
    let res = match args[1].as_str() {
        "grid" => {
            let mut run_dir: Option<PathBuf> = None;
            let mut arm = "S1".to_string();
            let mut grid: Vec<usize> = DEFAULT_GRID.to_vec();
            let mut min_ratio = 1.2f64;
            let mut max_loss_pp = 2.0f64;
            let mut budget = DEFAULT_BUDGET;
            let mut rescue = 0.0f64;
            let mut out: Option<PathBuf> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--run" => {
                        i += 1;
                        run_dir = args.get(i).map(PathBuf::from);
                    }
                    "--arm" => {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            arm = v.clone();
                        }
                    }
                    "--grid" => {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            grid = parse_usize_list(v).unwrap_or_else(|e| {
                                eprintln!("{e}");
                                std::process::exit(1);
                            });
                        }
                    }
                    "--min-ratio" => {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            min_ratio = v.parse().unwrap_or(1.2);
                        }
                    }
                    "--max-loss-pp" => {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            max_loss_pp = v.parse().unwrap_or(2.0);
                        }
                    }
                    "--budget" => {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            budget = v.parse().unwrap_or(DEFAULT_BUDGET);
                        }
                    }
                    "--rescue" => {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            rescue = v.parse().unwrap_or(0.0);
                        }
                    }
                    "--out" => {
                        i += 1;
                        out = args.get(i).map(PathBuf::from);
                    }
                    other => {
                        eprintln!("Unknown argument: {other}");
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            let Some(rd) = run_dir else {
                eprintln!("--run <dir> is required");
                std::process::exit(1);
            };
            load_grid_tasks(&rd, &arm).and_then(|tasks| {
                let txt = render_grid_report(&tasks, &grid, min_ratio, max_loss_pp, budget, rescue);
                if let Some(op) = out {
                    fs::write(&op, txt).map_err(|e| format!("write {}: {e}", op.display()))
                } else {
                    print!("{txt}");
                    Ok(())
                }
            })
        }
        "compare" => {
            let mut s1_dir: Option<PathBuf> = None;
            let mut s1f_dir: Option<PathBuf> = None;
            let mut arm_s1 = "S1".to_string();
            let mut arm_s1f = "S1-F".to_string();
            let mut n_boot = 10000usize;
            let mut gate = false;
            let mut out: Option<PathBuf> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--s1" => {
                        i += 1;
                        s1_dir = args.get(i).map(PathBuf::from);
                    }
                    "--s1f" => {
                        i += 1;
                        s1f_dir = args.get(i).map(PathBuf::from);
                    }
                    "--arm-s1" => {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            arm_s1 = v.clone();
                        }
                    }
                    "--arm-s1f" => {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            arm_s1f = v.clone();
                        }
                    }
                    "--n-boot" => {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            n_boot = v.parse().unwrap_or(10000);
                        }
                    }
                    "--gate" => gate = true,
                    "--out" => {
                        i += 1;
                        out = args.get(i).map(PathBuf::from);
                    }
                    other => {
                        eprintln!("Unknown argument: {other}");
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            let (Some(d1), Some(d2)) = (s1_dir, s1f_dir) else {
                eprintln!("--s1 <dir> and --s1f <dir> are required");
                std::process::exit(1);
            };
            load_arm(&d1, &arm_s1).and_then(|a1| {
                load_arm(&d2, &arm_s1f).and_then(|a2| {
                    let txt = render_compare_report(&a1, &a2, n_boot, gate)?;
                    if let Some(op) = out {
                        fs::write(&op, txt).map_err(|e| format!("write {}: {e}", op.display()))
                    } else {
                        print!("{txt}");
                        Ok(())
                    }
                })
            })
        }
        "sweep" => {
            let mut url = "http://127.0.0.1:8080".to_string();
            let mut api_key: Option<String> = None;
            let mut model = "cocoon".to_string();
            let mut set_spec = "calib24".to_string();
            let mut budgets = vec![64usize, 128, 256, 512];
            let mut max_tokens = 768usize;
            let mut limit: Option<usize> = None;
            let mut n_boot = 5000usize;
            let mut timeout_secs = 180u64;
            let mut out: Option<PathBuf> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--url" => {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            url = v.clone();
                        }
                    }
                    "--api-key" => {
                        i += 1;
                        api_key = args.get(i).cloned();
                    }
                    "--model" => {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            model = v.clone();
                        }
                    }
                    "--set" => {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            set_spec = v.clone();
                        }
                    }
                    "--budgets" => {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            budgets = parse_usize_list(v).unwrap_or_else(|e| {
                                eprintln!("{e}");
                                std::process::exit(1);
                            });
                        }
                    }
                    "--max-tokens" => {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            max_tokens = v.parse().unwrap_or(768);
                        }
                    }
                    "--limit" => {
                        i += 1;
                        limit = args.get(i).and_then(|v| v.parse().ok());
                    }
                    "--n-boot" => {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            n_boot = v.parse().unwrap_or(5000);
                        }
                    }
                    "--timeout" => {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            timeout_secs = v.parse().unwrap_or(180);
                        }
                    }
                    "--out" => {
                        i += 1;
                        out = args.get(i).map(PathBuf::from);
                    }
                    other => {
                        eprintln!("Unknown argument: {other}");
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            run_live_sweep(
                &url,
                api_key.as_deref(),
                &model,
                &set_spec,
                &budgets,
                max_tokens,
                limit,
                n_boot,
                timeout_secs,
                out.as_deref(),
            )
        }
        other => {
            eprintln!("Unknown subcommand: {other}");
            print_usage();
            std::process::exit(1);
        }
    };
    if let Err(e) = res {
        eprintln!("[cocoon-horizon-calib] ERROR: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_and_gate_match_horizon_methodology() {
        // 10 tasks: 8 close early (<=2000) and pass, 2 runaway (32768, uncapped) and fail
        let mut tasks = Vec::new();
        for i in 0..8usize {
            tasks.push(GridTask {
                family: if i < 4 { "math".into() } else { "code".into() },
                correct: true,
                generated_tokens: 1800,
                think_close_at: Some(1500),
                wall_s: 10.0,
            });
        }
        for i in 8..10usize {
            tasks.push(GridTask {
                family: if i == 8 { "math".into() } else { "code".into() },
                correct: false,
                generated_tokens: 32768,
                think_close_at: None,
                wall_s: 180.0,
            });
        }
        let r = simulate_grid(&tasks, 4096, 32768, 0.0);
        assert_eq!(r.lost, 0);
        assert!((r.acc_diff_pp - 0.0).abs() < 1e-9);
        assert!(r.ratio > 3.0, "expected huge correct/h speedup, got {}", r.ratio);

        // Verify paired bootstrap & C1-C4 gate PASS when S1-F cuts runaway time with 0 acc loss
        let mut s1 = Arm { name: "S1".into(), tasks: BTreeMap::new(), hours: 0.0 };
        let mut s1f = Arm { name: "S1-F".into(), tasks: BTreeMap::new(), hours: 0.0 };
        for i in 0..20usize {
            let tid = format!("item-{i:02}");
            let fam = if i < 10 { "math" } else { "code" }.to_string();
            let runaway = i % 4 == 0;
            let wall1 = if runaway { 120.0 } else { 10.0 };
            let wall2 = if runaway { 25.0 } else { 10.0 };
            let ok = !runaway;
            s1.tasks.insert(tid.clone(), ArmTask { family: fam.clone(), correct: ok, wall_s: wall1, seconds: wall1 });
            s1f.tasks.insert(tid, ArmTask { family: fam, correct: ok, wall_s: wall2, seconds: wall2 });
        }
        let cmp = compare_arms(&s1, &s1f, 2000).unwrap();
        let (verdict, _) = eval_gate(
            (cmp.pooled.ratio.ratio, cmp.pooled.ratio.ratio_ci_low, cmp.pooled.ratio.ratio_ci_high),
            (100.0 * cmp.pooled.accuracy.diff, 100.0 * cmp.pooled.accuracy.ci_low, 100.0 * cmp.pooled.accuracy.ci_high),
            (cmp.p95_s1, cmp.p95_s1f),
        );
        assert_eq!(verdict, "PASS");
        assert!(cmp.pooled.ratio.ratio > 2.0);
        assert_eq!(extract_final_integer("Step 1: 17*23=391.\nFinal: 1,632."), Some("1632".into()));
    }

    #[test]
    fn calib24_answers_and_schema_are_valid() {
        let set = builtin_calib24();
        assert_eq!(set.len(), 24);
        for item in &set {
            assert!(item.expected.parse::<i64>().is_ok(), "non-int expected for {}", item.id);
        }
    }
}
