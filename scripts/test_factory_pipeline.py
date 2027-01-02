#!/usr/bin/env python3
"""TDD Tests for Factory F4: `factory.py run`, `--resume`, bounded retries, `bundle`,
`daily_radar.py --enqueue`, and `docs/internal/FACTORY.md`.

Written BEFORE implementation per Brief C Rule 3.
"""
from __future__ import annotations

import array
import json
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parent.parent
FACTORY = REPO / "scripts" / "factory.py"
RADAR = REPO / "scripts" / "daily_radar.py"
FACTORY_DOC = (
    REPO / "docs" / "public" / "FACTORY.md"
    if (REPO / "docs" / "public" / "FACTORY.md").is_file()
    else REPO / "docs" / "internal" / "FACTORY.md"
)


def write_minimal_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    dtype_bytes = {"F32": 4, "BF16": 2, "F8_E4M3": 1, "U8": 1}
    header: dict[str, object] = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        elems = 1
        for d in shape:
            elems *= d
        nbytes = elems * dtype_bytes[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(b"\x00" * offset)


def make_l1_model_dir(root: pathlib.Path) -> pathlib.Path:
    d = root / "mini_l1_llama"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "intermediate_size": 2048,
        "hidden_act": "silu",
        "vocab_size": 32000,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "torch_dtype": "bfloat16",
    }), encoding="utf-8")
    (d / "README.md").write_text("---\nlicense: apache-2.0\n---\n", encoding="utf-8")
    write_minimal_safetensors(d / "model.safetensors", {
        "model.embed_tokens.weight": ("BF16", [16, 16]),
        "model.norm.weight": ("BF16", [16]),
        "lm_head.weight": ("BF16", [16, 16]),
        "model.layers.0.input_layernorm.weight": ("BF16", [16]),
        "model.layers.0.post_attention_layernorm.weight": ("BF16", [16]),
        "model.layers.0.self_attn.q_proj.weight": ("BF16", [16, 16]),
        "model.layers.0.self_attn.k_proj.weight": ("BF16", [16, 16]),
        "model.layers.0.self_attn.v_proj.weight": ("BF16", [16, 16]),
        "model.layers.0.self_attn.o_proj.weight": ("BF16", [16, 16]),
        "model.layers.0.mlp.gate_proj.weight": ("BF16", [16, 16]),
        "model.layers.0.mlp.up_proj.weight": ("BF16", [16, 16]),
        "model.layers.0.mlp.down_proj.weight": ("BF16", [16, 16]),
    })
    return d


def make_f32_dump(root: pathlib.Path, vals: list[float]) -> pathlib.Path:
    root.mkdir(parents=True, exist_ok=True)
    arr = array.array("f", vals)
    (root / "p0__embed.f32").write_bytes(arr.tobytes())
    (root / "p0__logits.f32").write_bytes(arr.tobytes())
    return root


def test_run_dry_pipeline_persists_state_and_produces_bundle() -> None:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="test_f4_run_"))
    try:
        mdir = make_l1_model_dir(tmp)
        ref_dir = make_f32_dump(tmp / "ref", [0.1, 0.2, 0.3, 0.4])
        coc_dir = make_f32_dump(tmp / "coc", [0.1, 0.2001, 0.3, 0.4])
        sdir = tmp / "runs"

        proc = subprocess.run(
            [
                sys.executable, str(FACTORY), "run",
                "--model-dir", str(mdir),
                "--target", "sm_120",
                "--run-id", "f4_test_01",
                "--state-dir", str(sdir),
                "--reference-dir", str(ref_dir),
                "--cocoon-dir", str(coc_dir),
                "--tolerance-preset", "bf16",
                "--dry-run",
            ],
            capture_output=True, text=True,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        state_file = sdir / "f4_test_01" / "state.json"
        assert state_file.is_file(), "state.json not persisted"
        state = json.loads(state_file.read_text(encoding="utf-8"))
        assert state["schema"] == "cocoon-factory-run/1"
        assert state["target"] == "sm_120"
        assert state["status"] == "completed"
        expected_stages = ["inspect", "plan", "reference", "build", "first_token", "conformance", "bench", "bundle"]
        assert list(state["stages"].keys()) == expected_stages
        assert state["stages"]["inspect"]["status"] == "passed"
        assert state["stages"]["plan"]["status"] == "passed"
        assert state["stages"]["reference"]["status"] == "passed"
        # Dry-run MUST explicitly mark live GPU stages as not_run (never fabricate GPU evidence!)
        for gpu_stage in ("first_token", "conformance", "bench"):
            assert state["stages"][gpu_stage]["status"] == "not_run", state["stages"][gpu_stage]
        assert state["stages"]["bundle"]["status"] == "passed"

        # Verify bundle artifacts
        bdir = pathlib.Path(state["bundle_dir"])
        for req in ("model_spec.json", "evidence_manifest.json", "matrix_entry.json", "known_gaps.md", "PR_DRAFT.md"):
            assert (bdir / req).is_file(), f"missing bundle artifact {req}"
        pr_text = (bdir / "PR_DRAFT.md").read_text(encoding="utf-8")
        assert "not_run" in pr_text or "nije pokrenut" in pr_text
        assert "auto-merge" in pr_text.lower() or "manual review" in pr_text.lower()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_resume_skips_passed_steps_and_enforces_retry_limit() -> None:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="test_f4_resume_"))
    try:
        mdir = make_l1_model_dir(tmp)
        ref_dir = make_f32_dump(tmp / "ref", [0.1, 0.2, 0.3, 0.4])
        bad_coc_dir = make_f32_dump(tmp / "bad_coc", [9.0, -9.0, 9.0, -9.0])
        good_coc_dir = make_f32_dump(tmp / "good_coc", [0.1, 0.2, 0.3, 0.4])
        sdir = tmp / "runs"

        # Attempt 1: fails at reference (layer_diff mismatch) with max-retries=2
        p1 = subprocess.run(
            [
                sys.executable, str(FACTORY), "run",
                "--model-dir", str(mdir),
                "--target", "sm_89",
                "--run-id", "f4_retry_01",
                "--state-dir", str(sdir),
                "--reference-dir", str(ref_dir),
                "--cocoon-dir", str(bad_coc_dir),
                "--tolerance-preset", "bf16",
                "--max-retries", "2",
                "--dry-run",
            ],
            capture_output=True, text=True,
        )
        assert p1.returncode != 0, "divergent reference must fail"
        st1 = json.loads((sdir / "f4_retry_01" / "state.json").read_text(encoding="utf-8"))
        assert st1["stages"]["inspect"]["status"] == "passed"
        assert st1["stages"]["plan"]["status"] == "passed"
        assert st1["stages"]["reference"]["status"] == "failed"
        assert st1["stages"]["reference"]["attempts"] == 1
        inspect_ts = st1["stages"]["inspect"]["updated_at"]

        # Attempt 2 with same bad data exhausts max-retries=2
        p2 = subprocess.run(
            [
                sys.executable, str(FACTORY), "run",
                "--model-dir", str(mdir),
                "--target", "sm_89",
                "--run-id", "f4_retry_01",
                "--state-dir", str(sdir),
                "--reference-dir", str(ref_dir),
                "--cocoon-dir", str(bad_coc_dir),
                "--tolerance-preset", "bf16",
                "--max-retries", "2",
                "--resume",
                "--dry-run",
            ],
            capture_output=True, text=True,
        )
        assert p2.returncode != 0
        st2 = json.loads((sdir / "f4_retry_01" / "state.json").read_text(encoding="utf-8"))
        assert st2["stages"]["inspect"]["updated_at"] == inspect_ts, "--resume must not rerun passed inspect"
        assert st2["stages"]["reference"]["attempts"] == 2
        assert st2["retries_exhausted"] is True

        # Attempt 3 refuses to exceed max-retries=2 without higher limit
        p3 = subprocess.run(
            [
                sys.executable, str(FACTORY), "run",
                "--model-dir", str(mdir),
                "--target", "sm_89",
                "--run-id", "f4_retry_01",
                "--state-dir", str(sdir),
                "--reference-dir", str(ref_dir),
                "--cocoon-dir", str(good_coc_dir),
                "--tolerance-preset", "bf16",
                "--max-retries", "2",
                "--resume",
                "--dry-run",
            ],
            capture_output=True, text=True,
        )
        assert p3.returncode != 0, "must refuse when retry budget already exhausted"

        # Raising --max-retries 3 allows resuming cleanly from reference and finishing bundle!
        p4 = subprocess.run(
            [
                sys.executable, str(FACTORY), "run",
                "--model-dir", str(mdir),
                "--target", "sm_89",
                "--run-id", "f4_retry_01",
                "--state-dir", str(sdir),
                "--reference-dir", str(ref_dir),
                "--cocoon-dir", str(good_coc_dir),
                "--tolerance-preset", "bf16",
                "--max-retries", "3",
                "--resume",
                "--dry-run",
            ],
            capture_output=True, text=True,
        )
        assert p4.returncode == 0, f"resume with good ref failed: {p4.stdout}\n{p4.stderr}"
        st4 = json.loads((sdir / "f4_retry_01" / "state.json").read_text(encoding="utf-8"))
        assert st4["status"] == "completed"
        assert st4["stages"]["inspect"]["updated_at"] == inspect_ts
        assert st4["stages"]["reference"]["status"] == "passed"
        assert st4["stages"]["bundle"]["status"] == "passed"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_l3_model_fails_closed_at_inspect_and_bundle_cli_works() -> None:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="test_f4_l3_"))
    try:
        bad = tmp / "l3_bad"
        bad.mkdir()
        (bad / "config.json").write_text(json.dumps({
            "model_type": "unknown_exotic",
            "hidden_size": 1024,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "vocab_size": 32000,
            "mystery_compute_knob": 42,
        }), encoding="utf-8")
        sdir = tmp / "runs"
        p = subprocess.run(
            [
                sys.executable, str(FACTORY), "run",
                "--model-dir", str(bad),
                "--target", "sm_90",
                "--run-id", "f4_l3_01",
                "--state-dir", str(sdir),
                "--dry-run",
            ],
            capture_output=True, text=True,
        )
        assert p.returncode != 0, "L3 model must fail closed"
        st = json.loads((sdir / "f4_l3_01" / "state.json").read_text(encoding="utf-8"))
        assert st["stages"]["inspect"]["status"] == "failed"
        assert st["stages"]["plan"]["status"] == "pending"

        # Standalone `factory.py bundle` regenerates bundle from completed state
        mdir = make_l1_model_dir(tmp)
        p_ok = subprocess.run(
            [
                sys.executable, str(FACTORY), "run",
                "--model-dir", str(mdir),
                "--target", "sm_86",
                "--run-id", "f4_b_01",
                "--state-dir", str(sdir),
                "--dry-run",
            ],
            capture_output=True, text=True,
        )
        assert p_ok.returncode == 0, p_ok.stderr
        out_bundle = tmp / "custom_bundle"
        p_bun = subprocess.run(
            [
                sys.executable, str(FACTORY), "bundle",
                "--run-id", "f4_b_01",
                "--state-dir", str(sdir),
                "--out-dir", str(out_bundle),
            ],
            capture_output=True, text=True,
        )
        assert p_bun.returncode == 0, p_bun.stderr
        assert (out_bundle / "PR_DRAFT.md").is_file()
        assert (out_bundle / "model_spec.json").is_file()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_daily_radar_enqueue_never_downloads_or_rents() -> None:
    sys.path.insert(0, str(REPO / "scripts"))
    import daily_radar  # type: ignore

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="test_f4_radar_"))
    try:
        qfile = tmp / "factory_queue.jsonl"
        snap = {
            "utc_timestamp": "2026-12-28T12:00:00Z",
            "hf_orgs": [
                {
                    "name": "Qwen",
                    "author": "Qwen",
                    "category": "base_models",
                    "models": [
                        {"id": "Qwen/Qwen4-Test-9B", "last_modified": "2026-12-28", "downloads": 100, "likes": 50},
                    ],
                }
            ],
        }
        added1 = daily_radar.enqueue_candidates(snap, qfile)
        assert added1 == 1
        added2 = daily_radar.enqueue_candidates(snap, qfile)
        assert added2 == 0, "duplicate candidate must not be enqueued twice"
        lines = [json.loads(l) for l in qfile.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(lines) == 1
        assert lines[0]["repo_id"] == "Qwen/Qwen4-Test-9B"
        assert lines[0]["auto_download"] is False
        assert lines[0]["auto_rent_gpu"] is False
        assert lines[0]["status"] == "queued_for_review"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_factory_documentation_exists_and_covers_new_block() -> None:
    assert FACTORY_DOC.is_file(), f"Missing {FACTORY_DOC}"
    txt = FACTORY_DOC.read_text(encoding="utf-8")
    for required in ("inspect", "layer_diff.py", "BlockEngine", "bundle", "--resume", "L0", "L1", "L2", "L3"):
        assert required in txt, f"FACTORY.md missing '{required}'"
    assert "new block" in txt.lower() or "adding a block" in txt.lower() or "add a new block" in txt.lower()
    # Concise ~2-page guide (not bloated)
    assert 40 <= len(txt.splitlines()) <= 260, f"FACTORY.md line count unexpected: {len(txt.splitlines())}"


def main() -> int:
    tests = [
        test_run_dry_pipeline_persists_state_and_produces_bundle,
        test_resume_skips_passed_steps_and_enforces_retry_limit,
        test_l3_model_fails_closed_at_inspect_and_bundle_cli_works,
        test_daily_radar_enqueue_never_downloads_or_rents,
        test_factory_documentation_exists_and_covers_new_block,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} Factory F4 pipeline tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
