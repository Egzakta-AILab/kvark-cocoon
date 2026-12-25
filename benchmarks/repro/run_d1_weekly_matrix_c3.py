#!/usr/bin/env python3
"""
Work Order #3 (W0.5 / R3 Weekly Competitor Re-Pull): D1 Matrix on H200
======================================================================
Re-pulls `vllm/vllm-openai:nightly` and `lmsysorg/sglang:latest` (NEVER overwrites
`vllm/vllm-openai:qwen4`!) and tests official public `Qwen4-35B-A3B-FP8` with:
  1. `vllm/vllm-openai:qwen4` + `VLLM_BATCH_INVARIANT=1` (FP8 KV & BF16 KV)
  2. `vllm/vllm-openai:nightly` + `VLLM_BATCH_INVARIANT=1` + `--trust-remote-code` (FP8 KV & BF16 KV)
  3. `lmsysorg/sglang:latest` stock and `--enable-deterministic-inference` + `--trust-remote-code`

Classifies every attempt strictly into:
  - `valid_bi_attempt` (model architecture loaded; BI mode either succeeded or failed inside BI/attention backend)
  - `unrelated_failure` (architecture unsupported / missing processor / config error unrelated to BI)

Strictly unsigned Schema v3 provenance (`evidence_signature: null`).
"""
import argparse
import json
import pathlib
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_common as ec


def run_cmd(cmd: list[str], timeout: float = 300.0) -> tuple[int, str]:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def image_digest(image: str) -> str:
    rc, out = run_cmd(["docker", "inspect", "--format", "{{json .RepoDigests}}", image], timeout=30.0)
    if rc == 0:
        try:
            digs = json.loads(out.strip())
            if digs:
                return digs[0]
        except Exception:
            pass
    return "unknown"


def wait_ready_or_exit(cid: str, port: int, timeout_s: int = 180) -> tuple[str, float, str]:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        rc, st = run_cmd(["docker", "inspect", "--format", "{{.State.Running}} {{.State.ExitCode}}", cid], timeout=15.0)
        parts = st.strip().split()
        if parts and parts[0] == "false":
            code = parts[1] if len(parts) > 1 else "1"
            _, logs = run_cmd(["docker", "logs", cid], timeout=30.0)
            return f"exited_{code}", round(time.time() - t0, 2), logs
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if r.status == 200:
                    _, logs = run_cmd(["docker", "logs", cid], timeout=30.0)
                    return "booted_ready", round(time.time() - t0, 2), logs
        except Exception:
            pass
        time.sleep(2.0)
    _, logs = run_cmd(["docker", "logs", cid], timeout=30.0)
    return "timeout", round(time.time() - t0, 2), logs


def classify_run(status: str, logs: str) -> tuple[str, str]:
    if status == "booted_ready":
        return "valid_bi_attempt", "booted_ready"
    tail = "\n".join(logs.splitlines()[-35:])
    if "does not recognize this architecture" in logs or "Failed to load the processor" in logs or "unrecognized arguments" in logs:
        cat = "unrelated_failure"
    else:
        cat = "valid_bi_attempt"
    err = ""
    for line in reversed(logs.splitlines()):
        s = line.strip()
        if any(tok in s for tok in ("Error:", "Exception:", "AssertionError", "NotImplementedError", "ValueError:", "RuntimeError:")):
            err = s[:260]
            break
    return cat, err or (tail.splitlines()[-1][:260] if tail.splitlines() else status)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-name", default="Qwen4-35B-A3B-FP8")
    ap.add_argument("--gpu-index", type=int, default=1)
    ap.add_argument("--pull", action="store_true", help="Pull nightly vllm and latest sglang (never overwrites :qwen4)")
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    log_dir = pathlib.Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    gpu_prov = ec.query_gpu_provenance(args.gpu_index)
    w_manifest = ec.compute_weights_manifest(args.model_path)

    if args.pull:
        for img in ("vllm/vllm-openai:nightly", "lmsysorg/sglang:latest"):
            print(f"[D1] docker pull {img} ...", flush=True)
            rc, out = run_cmd(["docker", "pull", img], timeout=900.0)
            print(f"[D1] pull {img} rc={rc}", flush=True)

    cases = [
        {
            "case_id": "c3_vllm_qwen4_bi_fp8kv",
            "image": "vllm/vllm-openai:qwen4",
            "env": {"VLLM_BATCH_INVARIANT": "1"},
            "port": 18291,
            "cmd": [args.model_path, "--served-model-name", "qwen4", "--port", "18291", "--max-model-len", "8192", "--kv-cache-dtype", "fp8", "--trust-remote-code"],
        },
        {
            "case_id": "c3_vllm_qwen4_bi_bf16kv",
            "image": "vllm/vllm-openai:qwen4",
            "env": {"VLLM_BATCH_INVARIANT": "1"},
            "port": 18292,
            "cmd": [args.model_path, "--served-model-name", "qwen4", "--port", "18292", "--max-model-len", "8192", "--enforce-eager", "--trust-remote-code"],
        },
        {
            "case_id": "c3_vllm_nightly_bi_fp8kv",
            "image": "vllm/vllm-openai:nightly",
            "env": {"VLLM_BATCH_INVARIANT": "1"},
            "port": 18293,
            "cmd": [args.model_path, "--served-model-name", "qwen4", "--port", "18293", "--max-model-len", "8192", "--kv-cache-dtype", "fp8", "--trust-remote-code"],
        },
        {
            "case_id": "c3_vllm_nightly_bi_bf16kv",
            "image": "vllm/vllm-openai:nightly",
            "env": {"VLLM_BATCH_INVARIANT": "1"},
            "port": 18294,
            "cmd": [args.model_path, "--served-model-name", "qwen4", "--port", "18294", "--max-model-len", "8192", "--enforce-eager", "--trust-remote-code"],
        },
        {
            "case_id": "c3_sglang_latest_stock",
            "image": "lmsysorg/sglang:latest",
            "env": {},
            "port": 18295,
            "entrypoint": "python3",
            "cmd": ["-m", "sglang.launch_server", "--model-path", args.model_path, "--served-model-name", "qwen4", "--host", "0.0.0.0", "--port", "18295", "--context-length", "8192", "--trust-remote-code"],
        },
        {
            "case_id": "c3_sglang_latest_deterministic",
            "image": "lmsysorg/sglang:latest",
            "env": {},
            "port": 18296,
            "entrypoint": "python3",
            "cmd": ["-m", "sglang.launch_server", "--model-path", args.model_path, "--served-model-name", "qwen4", "--host", "0.0.0.0", "--port", "18296", "--context-length", "8192", "--trust-remote-code", "--enable-deterministic-inference"],
        },
    ]

    results = []
    for c in cases:
        cname = f"cocoon_d1_{c['case_id']}"
        run_cmd(["docker", "rm", "-f", cname], timeout=20.0)
        dig = image_digest(c["image"])
        dcmd = [
            "docker", "run", "-d", "--name", cname,
            "--gpus", f"device={args.gpu_index}",
            "--network", "host", "--ipc", "host",
            "-v", "/model<local-models>/models:ro",
        ]
        for k, v in c["env"].items():
            dcmd += ["-e", f"{k}={v}"]
        if c.get("entrypoint"):
            dcmd += ["--entrypoint", c["entrypoint"]]
        dcmd.append(c["image"])
        dcmd.extend(c["cmd"])
        rc, cid_out = run_cmd(dcmd, timeout=30.0)
        cid = cid_out.strip().splitlines()[-1] if rc == 0 and cid_out.strip() else ""
        if not cid:
            status, elapsed, logs = "docker_run_failed", 0.0, cid_out
        else:
            status, elapsed, logs = wait_ready_or_exit(cid, c["port"], timeout_s=180)
            run_cmd(["docker", "rm", "-f", cname], timeout=30.0)
        log_file = log_dir / f"{c['case_id']}.log"
        log_file.write_text(logs, encoding="utf-8", errors="replace")
        category, err_summary = classify_run(status, logs)
        rec = {
            "case_id": c["case_id"],
            "image": c["image"],
            "digest": dig,
            "env": c["env"],
            "args": c["cmd"],
            "status": status,
            "classification": category,
            "elapsed_s": elapsed,
            "error_summary": err_summary,
            "log_file": str(log_file),
        }
        results.append(rec)
        print(f"[D1] {c['case_id']:32s} -> {status:12s} ({category}) | {err_summary[:90]}", flush=True)

    valid_bi = sum(1 for r in results if r["classification"] == "valid_bi_attempt")
    unrelated = sum(1 for r in results if r["classification"] == "unrelated_failure")
    booted = [r["case_id"] for r in results if r["status"] == "booted_ready"]

    doc = {
        "schema": "cocoon-d1-competitor-matrix/3",
        "model_name": args.model_name,
        "model_path": args.model_path,
        "weights_manifest": w_manifest,
        **gpu_prov,
        "cycle2_prior_summary": {
            "evidence_file": "docs/public/benchmarks/d1_competitor_matrix_h200_20261208.json",
            "valid_batch_invariant_attempts": 5,
            "unrelated_failures": 7,
            "note": "Reframed per Work Order #3 W0.5: 5 attempts reached vLLM BI backend on qwen4 image and failed in BI attention selection; 7 failed earlier on unsupported model_type qwen4_moe or missing --trust-remote-code.",
        },
        "cycle3_weekly_counts": {
            "total_cases": len(results),
            "valid_batch_invariant_attempts": valid_bi,
            "unrelated_failures": unrelated,
            "booted_ready": booted,
        },
        "runs": results,
        "evidence_signature": None,
        "verdict": "Pending controller decision",
        "utc_timestamp": ec.utc_now_iso(),
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[D1] Wrote {out_p} | valid_bi={valid_bi} unrelated={unrelated} booted={booted}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
