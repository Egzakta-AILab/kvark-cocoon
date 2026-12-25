#!/usr/bin/env python3
"""Managed lifecycle wrapper for Magnitude headless server (Amendment 11 Sec. B).

Starts a fresh `magnitude serve` process, configures the requested drafter mode
(`none` for off_vs_off or `auto` for best_vs_best), loads the target model onto
the GPU, prints hardware/status/VRAM diagnostics for Amendment 7 B1 load reports,
and cleanly unloads + terminates `magnitude serve` on SIGTERM/SIGINT so the next
alternating bands-2 round starts with a clean GPU.
"""
from __future__ import annotations

import argparse
import glob
import os
import signal
import subprocess
import sys
import time


def find_mag_bin(explicit: str) -> str:
    if explicit and os.path.isfile(explicit) and os.access(explicit, os.X_OK):
        return explicit
    cands = sorted(glob.glob("/root/.magnitude/cli/*/magnitude"), reverse=True)
    for c in cands:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return "magnitude"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mag-bin", default="")
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--drafter", default="none", help="none | auto | <drafter-id>")
    ap.add_argument("--context", default="", help="Optional context size (e.g. 8192 or auto)")
    ap.add_argument("--ready-file", default="", help="Flag file written only after model is fully loaded on GPU")
    args = ap.parse_args()

    if args.ready_file and os.path.exists(args.ready_file):
        try:
            os.remove(args.ready_file)
        except OSError:
            pass

    mag = find_mag_bin(args.mag_bin)
    print(f"[mag-managed] binary={mag} model={args.model_id} drafter={args.drafter}", flush=True)

    # Ensure no prior magnitude daemon is holding GPU VRAM or port 10100
    subprocess.run([mag, "models", "stop"], capture_output=True)
    subprocess.run(["pkill", "-f", "magnitude serve"], capture_output=True)
    subprocess.run(["pkill", "-f", "magnitude-service"], capture_output=True)
    time.sleep(1.5)

    srv = subprocess.Popen(
        [mag, "serve"],
        stdout=sys.stdout,
        stderr=sys.stderr,
        start_new_session=True,
    )

    stopping = False

    def _cleanup(signum=None, frame=None):
        nonlocal stopping
        if stopping:
            return
        stopping = True
        print(f"[mag-managed] received signal {signum}, unloading and stopping...", flush=True)
        try:
            subprocess.run([mag, "models", "stop"], capture_output=True, timeout=15)
        except Exception:
            pass
        try:
            os.killpg(os.getpgid(srv.pid), signal.SIGTERM)
        except Exception:
            try:
                srv.terminate()
            except Exception:
                pass
        try:
            srv.wait(timeout=10)
        except Exception:
            try:
                os.killpg(os.getpgid(srv.pid), signal.SIGKILL)
            except Exception:
                pass
        sys.exit(0)

    signal.signal(signal.SIGTERM, _cleanup)
    signal.signal(signal.SIGINT, _cleanup)

    # Wait for `magnitude status` to report Ready
    t0 = time.monotonic()
    ready = False
    while time.monotonic() - t0 < 90:
        if srv.poll() is not None:
            print(f"[mag-managed] magnitude serve exited prematurely rc={srv.returncode}", flush=True)
            return srv.returncode or 1
        r = subprocess.run([mag, "status"], capture_output=True, text=True)
        if r.returncode == 0 and "Ready" in r.stdout:
            ready = True
            break
        time.sleep(1.0)
    if not ready:
        print("[mag-managed] timeout waiting for magnitude status Ready", flush=True)
        _cleanup()
        return 1

    # Configure drafter + optional context before loading
    r_dr = subprocess.run([mag, "models", "drafter", args.model_id, args.drafter], capture_output=True, text=True)
    print(f"[mag-managed] drafter={args.drafter} rc={r_dr.returncode}: {(r_dr.stdout + r_dr.stderr).strip()[:300]}", flush=True)

    if args.context:
        r_ctx = subprocess.run([mag, "models", "context", args.model_id, args.context], capture_output=True, text=True)
        print(f"[mag-managed] context={args.context} rc={r_ctx.returncode}: {(r_ctx.stdout + r_ctx.stderr).strip()[:300]}", flush=True)

    r_ld = subprocess.run([mag, "models", "load", args.model_id], capture_output=True, text=True)
    ld_msg = (r_ld.stdout + r_ld.stderr).strip()
    print(f"[mag-managed] load rc={r_ld.returncode}: {ld_msg[:400]}", flush=True)
    if r_ld.returncode != 0 and ("not finished downloading" in ld_msg.lower() or "not found" in ld_msg.lower() or "not downloaded" in ld_msg.lower()):
        print(f"[mag-managed] model not fully downloaded yet; pulling {args.model_id} and waiting...", flush=True)
        subprocess.run([mag, "models", "pull", args.model_id], capture_output=True, text=True)
        t_dl = time.monotonic()
        while time.monotonic() - t_dl < 1200:
            if srv.poll() is not None:
                return srv.returncode or 1
            r_ld = subprocess.run([mag, "models", "load", args.model_id], capture_output=True, text=True)
            ld_msg = (r_ld.stdout + r_ld.stderr).strip()
            if r_ld.returncode == 0:
                print(f"[mag-managed] download finished and load started after {time.monotonic()-t_dl:.1f}s!", flush=True)
                break
            if "not finished downloading" not in ld_msg.lower() and "downloading" not in ld_msg.lower():
                print(f"[mag-managed] load error after pull: {ld_msg[:400]}", flush=True)
                break
            time.sleep(5.0)
    if r_ld.returncode != 0:
        _cleanup()
        return r_ld.returncode

    # Wait until asynchronous GPU load finishes ("- Loading" clears from `magnitude status`)
    t_ld = time.monotonic()
    while time.monotonic() - t_ld < 240:
        if srv.poll() is not None:
            print(f"[mag-managed] magnitude serve exited during load rc={srv.returncode}", flush=True)
            return srv.returncode or 1
        r_st = subprocess.run([mag, "status"], capture_output=True, text=True)
        out_st = r_st.stdout.strip()
        if "Active model" in out_st and "- Loading" not in out_st and "Active model    None" not in out_st:
            print(f"[mag-managed] loaded in {time.monotonic() - t_ld:.1f}s:\n{out_st}", flush=True)
            if args.ready_file:
                with open(args.ready_file, "w", encoding="utf-8") as rf:
                    rf.write("ready\n")
            break
        time.sleep(1.5)
    else:
        print("[mag-managed] timeout waiting for model load to finish", flush=True)
        _cleanup()
        return 1

    # Keep running until ManagedServer terminates us
    while True:
        rc = srv.poll()
        if rc is not None:
            print(f"[mag-managed] magnitude serve exited rc={rc}", flush=True)
            return rc
        time.sleep(1.0)


if __name__ == "__main__":
    raise SystemExit(main())
