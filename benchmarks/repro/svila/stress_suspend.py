#!/usr/bin/env python3
"""Does a stalled CPU change the output? Runs `--eval-gen-logits-sha` and suspends/resumes
our own child process several times on Windows (`NtSuspendProcess`/`NtResumeProcess`) or
POSIX (`SIGSTOP`/`SIGCONT`).

Usage:
  SVILA_MODEL_DIR=/path/to/model python3 stress_suspend.py \\
    <tag> <name> <exe> <kind> <len> <max_new> <freezes> <seconds> [ENV=VAL ...]

Optional env vars:
  SVILA_MODEL_DIR / HIVE_MODEL_DIR  Path to model checkpoint (required)
  SVILA_PROMPTS_DIR                 Prompt directory (default: <script_dir>/prompts)
  SVILA_RESULTS_DIR                 Results directory (default: <script_dir>/results)
  FREEZE_AT                         Comma-separated elapsed seconds to trigger freezes
"""
from __future__ import annotations

import ctypes
import os
import pathlib
import signal
import subprocess
import sys
import time


def _suspend(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.OpenProcess.restype = ctypes.c_void_p
        h = ctypes.c_void_p(k.OpenProcess(0x0800, False, proc.pid))
        ctypes.windll.ntdll.NtSuspendProcess(h)
        k.CloseHandle(h)
    else:
        os.kill(proc.pid, signal.SIGSTOP)


def _resume(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.OpenProcess.restype = ctypes.c_void_p
        h = ctypes.c_void_p(k.OpenProcess(0x0800, False, proc.pid))
        ctypes.windll.ntdll.NtResumeProcess(h)
        k.CloseHandle(h)
    else:
        os.kill(proc.pid, signal.SIGCONT)


def main() -> int:
    if len(sys.argv) < 9:
        print(__doc__, file=sys.stderr)
        return 2
    tag, name, exe, kind, seq_len, new_toks, n_freezes, sec = sys.argv[1:9]
    model = os.environ.get("SVILA_MODEL_DIR") or os.environ.get("HIVE_MODEL_DIR")
    if not model:
        print("ERROR: set SVILA_MODEL_DIR or HIVE_MODEL_DIR to the local model directory.", file=sys.stderr)
        return 2

    here = pathlib.Path(__file__).resolve().parent
    prompts_dir = pathlib.Path(os.environ.get("SVILA_PROMPTS_DIR") or (here / "prompts"))
    results_root = pathlib.Path(os.environ.get("SVILA_RESULTS_DIR") or (here / "results"))
    res = results_root / tag
    res.mkdir(parents=True, exist_ok=True)
    log = res / f"{name}.log"
    out = res / f"{name}.json"

    env = dict(os.environ, COCOON_ALLOW_UNATTESTED_DEV="1")
    for item in sys.argv[9:]:
        k, v = item.split("=", 1)
        env[k] = v

    with open(log, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(
            [
                exe,
                "--model", model,
                "--profile", "attested",
                "--ram-slots", "10240",
                "--max-seq", "132096",
                "--no-ledger",
                "--eval-gen-logits-sha", str(prompts_dir / f"{kind}_{seq_len}.jsonl"),
                "--eval-out", str(out),
                "--max-tokens", new_toks,
                "--eval-trajectory-batch", "1",
            ],
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
        while proc.poll() is None and "pool ready" not in log.read_text(encoding="utf-8", errors="replace"):
            time.sleep(0.5)
        t0 = time.time()
        done = 0
        at = [float(x) for x in os.environ.get("FREEZE_AT", "").split(",") if x] or [
            7.3 * (i + 1) for i in range(int(n_freezes))
        ]
        while proc.poll() is None:
            time.sleep(0.05)
            if done < min(int(n_freezes), len(at)) and time.time() - t0 > at[done]:
                _suspend(proc)
                time.sleep(float(sec))
                _resume(proc)
                done += 1
    print(name, "exit", proc.returncode, "freezes", done, "eval time", round(time.time() - t0, 1), "s", flush=True)
    return int(proc.returncode or 0)


if __name__ == "__main__":
    raise SystemExit(main())
