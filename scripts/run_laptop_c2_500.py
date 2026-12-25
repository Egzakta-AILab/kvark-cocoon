#!/usr/bin/env python3
"""Local 8 GB Laptop (RTX 5070 Laptop) C2-500 Equal-Bits Quality Runner (Amendment 7 C2 / Amendment 9 B6)."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "benchmarks" / "repro"))
import run_c2_laptop_h2h as c2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cocoon-bin", default=str(REPO / "target-r94-win-core" / "release" / "cocoon-serve.exe"))
    ap.add_argument("--cocoon-version", default="cycle3-r94-core")
    ap.add_argument("--model-dir", default=str(REPO / "models" / "Qwen4-35B-A3B-NVFP4"))
    ap.add_argument("--dflash2-dir", default=str(REPO / "models" / "Qwen4-35B-A3B-Dflash2"))
    ap.add_argument("--cocoon-dflash2-prec", default="auto")
    ap.add_argument("--ram-slots", type=int, default=10240)
    ap.add_argument("--port", type=int, default=18946)
    ap.add_argument("--engines", default="cocoon,basalt,llama_cpp,flyx,strata")
    ap.add_argument("--out-dir", default=str(REPO / "tmp" / "laptop_r94_c2_500"))
    args = ap.parse_args()
    args.nvme_direct = False

    if sys.platform == "win32":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)
        except Exception:
            pass

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = [e.strip() for e in args.engines.split(",") if e.strip()]
    specs = [s for s in c2.build_engine_specs(args, out_dir) if s["mode"] == "off" and s["engine"] in wanted]

    f5c_py = str(REPO / "benchmarks" / "repro" / "run_f5c_public_tasks.py")
    suite_gz = str(REPO / "benchmarks" / "inputs" / "frozen" / "c2_equal_bits_500.jsonl.gz")

    for sp in specs:
        eng = sp["engine"]
        out_json = out_dir / f"c2_quality_{eng}_off.json"
        if out_json.is_file():
            try:
                d = json.loads(out_json.read_text(encoding="utf-8"))
                if int(d.get("n_items", 0)) >= 500:
                    print(f"[SKIP DONE] {eng}_off ({d.get('n_correct')}/{d.get('n_items')})", flush=True)
                    continue
            except Exception:
                pass
        if eng == "cocoon":
            cmd = []
            i = 0
            while i < len(sp["cmd"]):
                if sp["cmd"][i] == "--max-batch":
                    i += 2
                    continue
                cmd.append(sp["cmd"][i])
                i += 1
            sp["cmd"] = cmd
        print(f"\n=== [C2-500 LAPTOP] Starting {eng}_off ===", flush=True)
        log_path = out_dir / f"boot_{eng}_off.log"
        proc = None
        env = dict(os.environ)
        env.update(sp.get("env") or {})
        with log_path.open("w", encoding="utf-8") as lf:
            try:
                proc = subprocess.Popen(
                    sp["cmd"], env=env, cwd=sp.get("cwd"),
                    stdout=lf, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
                )
                health, mid = c2.wait_server_ready(args.port, proc, timeout_s=240.0)
                eval_cmd = [
                    sys.executable, f5c_py, "eval",
                    "--url", f"http://127.0.0.1:{args.port}",
                    "--model", mid,
                    "--engine-name", f"{eng}_off",
                    "--tasks-jsonl", suite_gz,
                    "--max-tokens", "2048",
                    "--concurrency", "1",
                    "--resume",
                    "--out", str(out_json),
                ]
                subprocess.run(eval_cmd, check=True)
                d = json.loads(out_json.read_text(encoding="utf-8"))
                print(f"[DONE] {eng}_off: {d.get('n_correct')}/{d.get('n_items')} ({d.get('accuracy_pct')}%) trunc={d.get('n_truncated')}", flush=True)
            finally:
                if proc is not None:
                    c2.kill_proc_tree(proc)

    print("\n=== LAPTOP C2-500 ALL COMPLETE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
