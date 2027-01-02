#!/usr/bin/env python3
"""PR F2: Layer-by-layer reference comparison and first-divergence locator.

Compares per-layer / per-operation activations and logits between a reference engine
(e.g. HuggingFace Transformers) and Kvark Cocoon on the exact same `token_ids` input.

Key guarantees:
- Tolerance thresholds (`max_abs`, `max_rmse`, `min_cosine`) are validated and stamped
  into the report (`tolerance_spec.recorded_before_measurement = true`) BEFORE reading
  or comparing any tensor outputs.
- Traverses stages in deterministic execution order (`embed` -> `ple_delta` ->
  `layer_0.<op>` -> ... -> `final_norm`/`final_hc` -> `logits`) and pinpoints the
  FIRST `(prompt_id, stage, layer, operation)` outside tolerance.
- Zero third-party Python dependencies for `compare` (stdlib only). `capture-ref` uses
  PyTorch/Transformers when capturing live reference activations.

Usage:
  python scripts/layer_diff.py compare --ref-dir <dir> --cocoon-dir <dir> \
      --tolerance-preset bf16 --out report.json
  python scripts/layer_diff.py capture-ref --model-dir <dir> --ids-jsonl <jsonl> \
      --out-dir <dir>
  python scripts/layer_diff.py run --model-dir <dir> --cocoon-bin <bin> \
      --ids-jsonl <jsonl> --tolerance-preset bf16 --out report.json
"""
from __future__ import annotations

import argparse
import array
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from typing import Any

TOLERANCE_PRESETS: dict[str, dict[str, float]] = {
    "bf16": {"max_abs": 0.05, "max_rmse": 0.01, "min_cosine": 0.999},
    "fp8": {"max_abs": 0.25, "max_rmse": 0.05, "min_cosine": 0.995},
    "nvfp4": {"max_abs": 0.50, "max_rmse": 0.10, "min_cosine": 0.990},
}

OP_EXECUTION_ORDER: dict[str, int] = {
    "input_norm": 10,
    "input_layernorm": 10,
    "attn_norm": 10,
    "attn_hc": 12,
    "qkv": 15,
    "attn": 20,
    "attention": 20,
    "self_attn": 20,
    "linear_attn": 20,
    "mixer": 20,
    "ssm": 20,
    "mamba": 20,
    "gdn": 20,
    "qsa": 20,
    "post_attn": 25,
    "post_attn_norm": 30,
    "post_attention_layernorm": 30,
    "mlp_norm": 30,
    "mlp_hc": 32,
    "pre_feedforward_layernorm": 34,
    "router": 35,
    "mlp": 40,
    "moe": 40,
    "block_sparse_moe": 40,
    "feed_forward": 40,
    "ffn": 40,
    "post_feedforward_layernorm": 45,
    "post_mlp": 50,
    "output": 60,
    "layer_output": 60,
}

LAYER_STAGE_RX = re.compile(r"^layer_(\d+)(?:[._]([A-Za-z0-9_]+))?$")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_stage_identity(stage: str) -> tuple[int, int | None, str, tuple[int, int, int, str]]:
    """Return (group_rank, layer_idx, operation_name, sort_key) in forward execution order."""
    s = stage.strip()
    low = s.lower()
    if low in ("embed", "embed_tokens", "tok_embeddings"):
        return 0, None, "embed", (0, -1, 0, low)
    if low == "ple_delta" or low.startswith("ple_"):
        return 1, None, low, (1, -1, 0, low)
    m = LAYER_STAGE_RX.match(s)
    if m:
        layer_idx = int(m.group(1))
        op = m.group(2) if m.group(2) else "layer_output"
        op_rank = OP_EXECUTION_ORDER.get(op.lower(), 55)
        return 2, layer_idx, op, (2, layer_idx, op_rank, op.lower())
    if low in ("final_norm", "final_hc", "norm"):
        return 3, None, low, (3, 1_000_000, 0, low)
    if low == "logits":
        return 4, None, "logits", (4, 1_000_001, 0, low)
    return 2, None, low, (2, 999_999, 99, low)


def build_pre_measurement_tolerance(
    preset: str | None,
    max_abs: float | None,
    max_rmse: float | None,
    min_cosine: float | None,
    tolerance_file: str | None,
) -> dict[str, Any]:
    """Validate and freeze tolerance thresholds BEFORE any tensor comparison begins."""
    spec: dict[str, Any] = {}
    source = "explicit"
    if tolerance_file:
        doc = json.loads(pathlib.Path(tolerance_file).read_text(encoding="utf-8"))
        for k in ("max_abs", "max_rmse", "min_cosine"):
            if k in doc:
                spec[k] = float(doc[k])
        source = f"file:{tolerance_file}"
    elif preset:
        if preset not in TOLERANCE_PRESETS:
            raise ValueError(f"Unknown tolerance preset '{preset}'. Choose from {sorted(TOLERANCE_PRESETS)}")
        spec.update(TOLERANCE_PRESETS[preset])
        source = f"preset:{preset}"

    if max_abs is not None:
        spec["max_abs"] = float(max_abs)
    if max_rmse is not None:
        spec["max_rmse"] = float(max_rmse)
    if min_cosine is not None:
        spec["min_cosine"] = float(min_cosine)

    required = ("max_abs", "max_rmse", "min_cosine")
    missing = [k for k in required if k not in spec]
    if missing:
        raise ValueError(
            f"Tolerance thresholds must be declared before measurement; missing {missing}. "
            "Pass --tolerance-preset bf16|fp8|nvfp4, --tolerance-file, or all of --max-abs/--max-rmse/--min-cosine."
        )
    if not (math.isfinite(spec["max_abs"]) and spec["max_abs"] >= 0.0):
        raise ValueError(f"Invalid max_abs tolerance: {spec['max_abs']}")
    if not (math.isfinite(spec["max_rmse"]) and spec["max_rmse"] >= 0.0):
        raise ValueError(f"Invalid max_rmse tolerance: {spec['max_rmse']}")
    if not (math.isfinite(spec["min_cosine"]) and -1.0 <= spec["min_cosine"] <= 1.0):
        raise ValueError(f"Invalid min_cosine tolerance: {spec['min_cosine']}")

    return {
        "source": source,
        "max_abs": spec["max_abs"],
        "max_rmse": spec["max_rmse"],
        "min_cosine": spec["min_cosine"],
        "recorded_before_measurement": True,
        "recorded_at_utc": utc_now_iso(),
    }


def read_f32_vector(path: pathlib.Path) -> array.array:
    raw = path.read_bytes()
    if len(raw) % 4 != 0:
        raise ValueError(f"{path} byte length {len(raw)} is not a multiple of 4 (float32)")
    arr = array.array("f")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def compare_vectors(ref: array.array, cc: array.array, is_logits: bool = False) -> dict[str, Any]:
    n_ref = len(ref)
    n_cc = len(cc)
    if n_ref != n_cc:
        return {
            "length_ref": n_ref,
            "length_cocoon": n_cc,
            "length_mismatch": True,
            "nan_or_inf_count": 0,
            "max_abs": float("inf"),
            "max_abs_index": -1,
            "rmse": float("inf"),
            "cosine": 0.0,
        }
    if n_ref == 0:
        return {
            "length_ref": 0,
            "length_cocoon": 0,
            "length_mismatch": False,
            "nan_or_inf_count": 0,
            "max_abs": 0.0,
            "max_abs_index": -1,
            "rmse": 0.0,
            "cosine": 1.0,
        }

    max_abs = -1.0
    max_idx = 0
    ref_at_max = 0.0
    cc_at_max = 0.0
    sq_sum = 0.0
    dot = 0.0
    nr2 = 0.0
    nc2 = 0.0
    bad_fp = 0

    ref_top1_idx = 0
    ref_top1_val = float("-inf")
    cc_top1_idx = 0
    cc_top1_val = float("-inf")

    for i in range(n_ref):
        rv = float(ref[i])
        cv = float(cc[i])
        if not (math.isfinite(rv) and math.isfinite(cv)):
            bad_fp += 1
            continue
        if is_logits:
            if rv > ref_top1_val:
                ref_top1_val = rv
                ref_top1_idx = i
            if cv > cc_top1_val:
                cc_top1_val = cv
                cc_top1_idx = i
        diff = abs(rv - cv)
        if diff > max_abs:
            max_abs = diff
            max_idx = i
            ref_at_max = rv
            cc_at_max = cv
        sq_sum += diff * diff
        dot += rv * cv
        nr2 += rv * rv
        nc2 += cv * cv

    valid = n_ref - bad_fp
    rmse = math.sqrt(sq_sum / valid) if valid > 0 else float("inf")
    denom = math.sqrt(nr2) * math.sqrt(nc2)
    if bad_fp > 0:
        cosine = 0.0
    elif denom == 0.0:
        cosine = 1.0 if max_abs == 0.0 else 0.0
    else:
        cosine = max(-1.0, min(1.0, dot / denom))

    out: dict[str, Any] = {
        "length_ref": n_ref,
        "length_cocoon": n_cc,
        "length_mismatch": False,
        "nan_or_inf_count": bad_fp,
        "max_abs": round(max(0.0, max_abs), 8),
        "max_abs_index": max_idx,
        "ref_at_max_abs": round(ref_at_max, 8),
        "cocoon_at_max_abs": round(cc_at_max, 8),
        "rmse": round(rmse, 8),
        "cosine": round(cosine, 8),
    }
    if is_logits:
        out["ref_top1"] = ref_top1_idx
        out["cocoon_top1"] = cc_top1_idx
        out["top1_match"] = (ref_top1_idx == cc_top1_idx)
    return out


def check_violations(metrics: dict[str, Any], tol: dict[str, Any]) -> list[str]:
    v: list[str] = []
    if metrics.get("length_mismatch"):
        v.append(f"length_mismatch:{metrics['length_ref']}!={metrics['length_cocoon']}")
        return v
    if metrics.get("nan_or_inf_count", 0) > 0:
        v.append(f"nan_or_inf:{metrics['nan_or_inf_count']}")
    if metrics["max_abs"] > tol["max_abs"]:
        v.append(f"max_abs:{metrics['max_abs']}>{tol['max_abs']}")
    if metrics["rmse"] > tol["max_rmse"]:
        v.append(f"rmse:{metrics['rmse']}>{tol['max_rmse']}")
    if metrics["cosine"] < tol["min_cosine"]:
        v.append(f"cosine:{metrics['cosine']}<{tol['min_cosine']}")
    return v


def discover_prompt_dirs(root: pathlib.Path) -> list[tuple[str, pathlib.Path]]:
    if (root / "manifest.json").is_file() or any(root.glob("*.f32")):
        return [("p0", root)]
    subdirs = sorted(
        (p for p in root.iterdir() if p.is_dir() and ((p / "manifest.json").is_file() or any(p.glob("*.f32")))),
        key=lambda p: (int(p.name[1:]) if p.name.startswith("p") and p.name[1:].isdigit() else 1_000_000, p.name),
    )
    return [(p.name, p) for p in subdirs]


def list_stages_in_dir(pdir: pathlib.Path) -> list[str]:
    mf = pdir / "manifest.json"
    if mf.is_file():
        doc = json.loads(mf.read_text(encoding="utf-8"))
        if isinstance(doc, dict):
            if "stages" in doc and isinstance(doc["stages"], list):
                return [str(s["name"] if isinstance(s, dict) else s) for s in doc["stages"]]
            return [str(k) for k in doc.keys()]
    return sorted(p.stem for p in pdir.glob("*.f32"))


def compare_dumps(
    ref_dir: pathlib.Path,
    cocoon_dir: pathlib.Path,
    tol: dict[str, Any],
    ref_logits: pathlib.Path | None = None,
    cocoon_logits: pathlib.Path | None = None,
) -> tuple[int, dict[str, Any]]:
    ref_prompts = dict(discover_prompt_dirs(ref_dir))
    cc_prompts = dict(discover_prompt_dirs(cocoon_dir))
    common_prompts = [pid for pid in ref_prompts if pid in cc_prompts]
    if not common_prompts:
        raise ValueError(f"No matching prompt dump directories between {ref_dir} and {cocoon_dir}")

    prompt_reports: list[dict[str, Any]] = []
    first_divergence: dict[str, Any] | None = None
    total_stages = 0

    for pid in common_prompts:
        rp = ref_prompts[pid]
        cp = cc_prompts[pid]
        ref_stages = list_stages_in_dir(rp)
        cc_stages = set(list_stages_in_dir(cp))
        shared = [s for s in ref_stages if s in cc_stages]
        # Always traverse in deterministic forward execution order so the earliest failing
        # (layer, operation) is reported regardless of filesystem or dict order.
        ordered = sorted(shared, key=lambda s: parse_stage_identity(s)[3])

        stage_rows: list[dict[str, Any]] = []
        for stage in ordered:
            _grp, layer_idx, op_name, _sk = parse_stage_identity(stage)
            rv = read_f32_vector(rp / f"{stage}.f32")
            cv = read_f32_vector(cp / f"{stage}.f32")
            metrics = compare_vectors(rv, cv, is_logits=(op_name == "logits"))
            violations = check_violations(metrics, tol)
            row = {
                "stage": stage,
                "layer": layer_idx,
                "operation": op_name,
                "passed": len(violations) == 0,
                "violated_thresholds": violations,
                "metrics": metrics,
            }
            stage_rows.append(row)
            total_stages += 1
            if violations and first_divergence is None:
                first_divergence = {
                    "prompt_id": pid,
                    "stage": stage,
                    "layer": layer_idx,
                    "operation": op_name,
                    "violated_thresholds": violations,
                    "metrics": metrics,
                }

        prompt_reports.append({
            "prompt_id": pid,
            "stages_ref_only": sorted(set(ref_stages) - cc_stages),
            "stages_cocoon_only": sorted(cc_stages - set(ref_stages)),
            "stages": stage_rows,
        })

    # Optional flat logits .f32 comparison (compatible with `cocoon-serve --eval-logits --eval-out`)
    if ref_logits is not None and cocoon_logits is not None:
        rv = read_f32_vector(ref_logits)
        cv = read_f32_vector(cocoon_logits)
        metrics = compare_vectors(rv, cv, is_logits=True)
        violations = check_violations(metrics, tol)
        row = {
            "stage": "logits",
            "layer": None,
            "operation": "logits",
            "passed": len(violations) == 0,
            "violated_thresholds": violations,
            "metrics": metrics,
        }
        prompt_reports[0]["stages"].append(row)
        total_stages += 1
        if violations and first_divergence is None:
            first_divergence = {
                "prompt_id": common_prompts[0],
                "stage": "logits",
                "layer": None,
                "operation": "logits",
                "violated_thresholds": violations,
                "metrics": metrics,
            }

    status = "pass" if first_divergence is None else "diverged"
    report = {
        "schema": "cocoon-layer-diff/1",
        "status": status,
        "tolerance_spec": tol,
        "ref_dir": str(ref_dir),
        "cocoon_dir": str(cocoon_dir),
        "prompts_compared": len(common_prompts),
        "stages_compared": total_stages,
        "first_divergence": first_divergence,
        "prompts": prompt_reports,
        "completed_at_utc": utc_now_iso(),
    }
    return (0 if status == "pass" else 1), report


def capture_reference_hf(model_dir: str, ids_jsonl: str, out_dir: str, dtype_name: str = "bfloat16") -> int:
    """Capture per-layer / per-operation last-token activations from HuggingFace PyTorch."""
    import torch  # type: ignore
    try:
        import torchvision  # type: ignore  # noqa: F401
    except Exception:
        # Gracefully bypass broken/mismatched torchvision on text-only LLM hosts.
        sys.modules["torchvision"] = None  # type: ignore
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText  # type: ignore

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map.get(dtype_name, torch.bfloat16)

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch_dtype, device_map="auto", trust_remote_code=True
        )
    except ValueError:
        model = AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype=torch_dtype, device_map="auto", trust_remote_code=True
        )
    model.eval()

    # Locate text backbone module (supports both CausalLM and Multimodal wrappers)
    backbone = getattr(model, "model", model)
    if hasattr(backbone, "language_model"):
        backbone = backbone.language_model
    elif hasattr(backbone, "llm"):
        backbone = backbone.llm

    rows = [json.loads(l) for l in pathlib.Path(ids_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    out_root = pathlib.Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    for idx, row in enumerate(rows):
        token_ids = [int(x) for x in row["token_ids"]]
        captured: dict[str, list[float]] = {}
        hooks = []

        def make_hook(stage_name: str):
            def _hook(_mod, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                if isinstance(t, torch.Tensor) and t.ndim >= 2:
                    vec = t[0, -1].detach().float().cpu().contiguous().view(-1).tolist()
                    captured[stage_name] = vec
            return _hook

        for emb_attr in ("embed_tokens", "tok_embeddings"):
            if hasattr(backbone, emb_attr):
                hooks.append(getattr(backbone, emb_attr).register_forward_hook(make_hook("embed")))
                break

        layers = getattr(backbone, "layers", [])
        for l_idx, layer in enumerate(layers):
            hooked_ops: set[str] = set()
            for attr, op in (
                ("input_layernorm", "input_norm"),
                ("attn_norm", "input_norm"),
                ("self_attn", "attn"),
                ("attention", "attn"),
                ("linear_attn", "attn"),
                ("mixer", "attn"),
                ("ssm", "attn"),
                ("mamba", "attn"),
                ("post_attention_layernorm", "post_attn_norm"),
                ("mlp_norm", "post_attn_norm"),
                ("mlp", "mlp"),
                ("block_sparse_moe", "mlp"),
                ("feed_forward", "mlp"),
            ):
                if op not in hooked_ops and hasattr(layer, attr):
                    hooks.append(getattr(layer, attr).register_forward_hook(make_hook(f"layer_{l_idx}.{op}")))
                    hooked_ops.add(op)
            hooks.append(layer.register_forward_hook(make_hook(f"layer_{l_idx}")))

        if hasattr(backbone, "norm"):
            hooks.append(backbone.norm.register_forward_hook(make_hook("final_norm")))

        try:
            with torch.no_grad():
                inp = torch.tensor([token_ids], dtype=torch.long, device=model.device)
                logits = model(input_ids=inp).logits[0, -1].detach().float().cpu().contiguous().view(-1).tolist()
                captured["logits"] = logits
        finally:
            for h in hooks:
                h.remove()

        pdir = out_root / f"p{idx}"
        pdir.mkdir(parents=True, exist_ok=True)
        manifest: dict[str, int] = {}
        for name, vec in captured.items():
            arr = array.array("f", vec)
            if sys.byteorder != "little":
                arr.byteswap()
            (pdir / f"{name}.f32").write_bytes(arr.tobytes())
            manifest[name] = len(vec)
        (pdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Kvark Cocoon Layer-by-Layer Reference Diff Tool (PR F2)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_tol_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--tolerance-preset", choices=sorted(TOLERANCE_PRESETS), default=None)
        p.add_argument("--tolerance-file", default=None)
        p.add_argument("--max-abs", type=float, default=None)
        p.add_argument("--max-rmse", type=float, default=None)
        p.add_argument("--min-cosine", type=float, default=None)
        p.add_argument("--out", default="", help="Optional path to write JSON diff report")

    p_cmp = sub.add_parser("compare", help="Compare pre-dumped reference and Cocoon layer directories")
    p_cmp.add_argument("--ref-dir", required=True)
    p_cmp.add_argument("--cocoon-dir", required=True)
    p_cmp.add_argument("--ref-logits", default="")
    p_cmp.add_argument("--cocoon-logits", default="")
    add_tol_args(p_cmp)

    p_cap = sub.add_parser("capture-ref", help="Capture reference layer activations from HuggingFace PyTorch")
    p_cap.add_argument("--model-dir", required=True)
    p_cap.add_argument("--ids-jsonl", required=True)
    p_cap.add_argument("--out-dir", required=True)
    p_cap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])

    p_run = sub.add_parser("run", help="Run reference capture + Cocoon --eval-dump-layers + compare")
    p_run.add_argument("--model-dir", required=True)
    p_run.add_argument("--cocoon-bin", required=True)
    p_run.add_argument("--ids-jsonl", required=True)
    p_run.add_argument("--ref-dir", default="", help="Optional pre-captured reference dump dir")
    p_run.add_argument("--gpu-index", default="0")
    p_run.add_argument("--max-seq", type=int, default=4096)
    add_tol_args(p_run)

    args = ap.parse_args()

    if args.cmd == "capture-ref":
        return capture_reference_hf(args.model_dir, args.ids_jsonl, args.out_dir, args.dtype)

    if args.cmd == "compare":
        try:
            # Record & validate tolerances BEFORE reading any dumps
            tol = build_pre_measurement_tolerance(
                args.tolerance_preset, args.max_abs, args.max_rmse, args.min_cosine, args.tolerance_file
            )
            rc, report = compare_dumps(
                pathlib.Path(args.ref_dir),
                pathlib.Path(args.cocoon_dir),
                tol,
                pathlib.Path(args.ref_logits) if args.ref_logits else None,
                pathlib.Path(args.cocoon_logits) if args.cocoon_logits else None,
            )
        except Exception as e:
            sys.stderr.write(f"ERROR: {e}\n")
            return 2
        rendered = json.dumps(report, indent=2) + "\n"
        if args.out:
            out_p = pathlib.Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(rendered, encoding="utf-8")
        sys.stdout.write(rendered)
        return rc

    if args.cmd == "run":
        try:
            # Freeze tolerances BEFORE launching reference or Cocoon!
            tol = build_pre_measurement_tolerance(
                args.tolerance_preset, args.max_abs, args.max_rmse, args.min_cosine, args.tolerance_file
            )
        except Exception as e:
            sys.stderr.write(f"ERROR: {e}\n")
            return 2

        work_dir = pathlib.Path(tempfile.mkdtemp(prefix="cocoon_layer_diff_"))
        ref_dir = pathlib.Path(args.ref_dir) if args.ref_dir else (work_dir / "ref_layers")
        if not args.ref_dir:
            capture_reference_hf(args.model_dir, args.ids_jsonl, str(ref_dir))

        cc_dir = work_dir / "cocoon_layers"
        cc_logits = work_dir / "cocoon_logits.f32"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu_index))
        subprocess.run(
            [
                args.cocoon_bin,
                "--model", args.model_dir,
                "--profile", "attested",
                "--max-seq", str(args.max_seq),
                "--eval-logits", args.ids_jsonl,
                "--eval-out", str(cc_logits),
                "--eval-dump-layers", str(cc_dir),
            ],
            env=env,
            check=True,
        )
        rc, report = compare_dumps(ref_dir, cc_dir, tol)
        rendered = json.dumps(report, indent=2) + "\n"
        if args.out:
            out_p = pathlib.Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(rendered, encoding="utf-8")
        sys.stdout.write(rendered)
        return rc

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
