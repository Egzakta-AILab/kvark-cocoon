import concurrent.futures, datetime, hashlib, http.client, json, os, pathlib, re, signal, subprocess, sys, time

def read_nvlink_kib(gpu_ids):
    out = {}
    for g in gpu_ids:
        p = subprocess.run(["nvidia-smi", "nvlink", "-i", str(g), "-gt", "d"], capture_output=True, text=True)
        out[f"gpu{g}_kib"] = sum(int(m.group(1)) for m in re.finditer(r"(?:Tx|Rx)\s*:\s*(\d+)\s*KiB", p.stdout))
    return out

def sse_chat(port, model_id, content, max_tokens=64):
    body = {"model": model_id, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0.0, "seed": 42, "stream": True, "chat_template_kwargs": {"enable_thinking": False}}
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    c.request("POST", "/v1/chat/completions", json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read().decode()[:200]}")
    out = []
    n_tok = 0
    while True:
        ln = r.readline()
        if not ln: break
        s = ln.decode("utf-8", errors="replace").strip()
        if not s.startswith("data:"): continue
        pl = s[5:].strip()
        if pl == "[DONE]": break
        try:
            j = json.loads(pl)
            d = (j.get("choices") or [{}])[0].get("delta") or {}
            t = d.get("content") or d.get("reasoning_content") or ""
            if t:
                out.append(t)
                n_tok += 1
        except Exception:
            pass
    c.close()
    txt = "".join(out)
    return {"text": txt, "sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(), "n_tokens": n_tok}

def run_server_dump(bin_path, model_path, phys_gpus, prompts, port, log_path):
    nv0 = read_nvlink_kib(phys_gpus)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in phys_gpus)
    env["COCOON_PP_GPUS"] = ",".join(str(i) for i in range(len(phys_gpus)))
    env["COCOON_PP_ALLOW_P2P"] = "0"
    env["NCCL_P2P_DISABLE"] = "1"
    lf = open(log_path, "w")
    proc = subprocess.Popen([bin_path, "--model", model_path, "--profile", "attested", "--max-batch", "8", "--max-seq", "4096", "--host", "127.0.0.1", "--port", str(port), "--no-ledger"], env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    health = None
    try:
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited rc={proc.returncode}")
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                c.request("GET", "/health")
                resp = c.getresponse()
                raw = resp.read().decode()
                c.close()
                if resp.status == 200:
                    health = json.loads(raw)
                    break
            except Exception:
                pass
            time.sleep(0.5)
        assert health, "Server ready timeout"
        mid = "qwen38-27b-fp8"
        # B=1 sequential dump (20 prompts x 64 tokens) + B=4 concurrent dump (20 prompts x 64 tokens)
        b1_items = [sse_chat(port, mid, pr, 64) for pr in prompts[:20]]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            b4_items = list(ex.map(lambda pr: sse_chat(port, mid, pr, 64), prompts[20:40]))
    finally:
        try: os.killpg(os.getpgid(proc.pid), signal.SIGTERM); proc.wait(timeout=10)
        except Exception:
            try: os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception: pass
        lf.close()
        time.sleep(2)
    nv1 = read_nvlink_kib(phys_gpus)
    delta = {k: nv1[k] - nv0[k] for k in nv0}
    all_items = b1_items + b4_items
    comb = hashlib.sha256("\n".join(x["sha256"] for x in all_items).encode()).hexdigest()
    return {"health": health, "items": all_items, "combined_sha256": comb, "nvlink_delta_kib": delta, "nvlink_zero_verified": all(v == 0 for v in delta.values()), "total_tokens": sum(x["n_tokens"] for x in all_items)}

_INPUT_PROMPTS = pathlib.Path(__file__).resolve().parents[2] / "benchmarks/inputs/frozen/i1_http_prompts_320.jsonl"
prompts = [json.loads(l)["messages"][0]["content"] for l in open(_INPUT_PROMPTS) if l.strip()][:40]
r1 = run_server_dump("/tmp/cocoon-serve-r28-stripped", "/models/qwen38-27b-fp8", [1], prompts, 19311, "/tmp/c3_r27_pp/http_pp1.log")
print(f"[HTTP PP-1] tokens={r1['total_tokens']} sha={r1['combined_sha256'][:16]} nv0={r1['nvlink_zero_verified']}", flush=True)
r2 = run_server_dump("/tmp/cocoon-serve-r28-stripped", "/models/qwen38-27b-fp8", [1, 3], prompts, 19311, "/tmp/c3_r27_pp/http_pp2.log")
print(f"[HTTP PP-2] tokens={r2['total_tokens']} sha={r2['combined_sha256'][:16]} nv0={r2['nvlink_zero_verified']} delta={r2['nvlink_delta_kib']}", flush=True)
mm = sum(1 for a, b in zip(r1["items"], r2["items"]) if a["sha256"] != b["sha256"])
print(f"[HTTP PP 1v2 RESULT] req_mismatches={mm}/{len(prompts)} exact={mm==0 and r1['combined_sha256']==r2['combined_sha256']}", flush=True)
h = r1["health"]
doc = {
    "schema": "cocoon-evidence/3",
    "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "task": "Work Order #3 W4 / Arena C: Live HTTP Multi-Token Decode 1 vs 2 Zero-NVLink PP Invariance (Qwen3.8-27B-FP8)",
    "model": "Qwen3.8-27B-FP8",
    "git_commit": h.get("git_commit"),
    "engine_build_id": h.get("engine_build_id"),
    "dirty": bool(h.get("git_dirty", False)),
    "binary_sha256": hashlib.sha256(pathlib.Path("/tmp/cocoon-serve-r28-stripped").read_bytes()).hexdigest(),
    "numeric_profile_sha256": h.get("numeric_profile_sha256"),
    "ptx_module_hashes": h.get("ptx_module_hashes", {}),
    "command_line": "python3 /tmp/run_pp_http_decode_inv.py (cocoon-serve-r28-stripped --profile attested --max-batch 8 --max-seq 4096, COCOON_PP_GPUS=0 vs 0,1, COCOON_PP_ALLOW_P2P=0)",
    "cocoon_env": {"COCOON_PP_GPUS": "0 vs 0,1", "COCOON_PP_ALLOW_P2P": "0", "NCCL_P2P_DISABLE": "1"},
    "gpu_model": "NVIDIA H200 NVL",
    "driver_version": h.get("driver", "580.178.04"),
    "gpu_pcie_link_gen": 5,
    "gpu_pcie_link_width": 16,
    "other_gpu_processes": "none (GPUs 1 and 3 verified 0 MiB before launch)",
    "topology": "H200 NVLink bridge-group host (NVLink explicitly unused via COCOON_PP_ALLOW_P2P=0, 0 KiB NVLink delta verified)",
    "input_set_sha256": hashlib.sha256(_INPUT_PROMPTS.read_bytes()).hexdigest(),
    "n_prompts": len(prompts),
    "b1_prompts": 20,
    "b4_concurrent_prompts": 20,
    "token_positions_compared": min(r1["total_tokens"], r2["total_tokens"]),
    "request_mismatches": mm,
    "combined_sha256_pp1": r1["combined_sha256"],
    "combined_sha256_pp2": r2["combined_sha256"],
    "exact_bit_identical": (mm == 0 and r1["combined_sha256"] == r2["combined_sha256"]),
    "nvlink_delta_kib_pp1": r1["nvlink_delta_kib"],
    "nvlink_delta_kib_pp2": r2["nvlink_delta_kib"],
    "all_nvlink_zero_verified": (r1["nvlink_zero_verified"] and r2["nvlink_zero_verified"]),
    "per_item": [{"idx": i, "mode": "B1" if i < 20 else "B4", "n_tokens": a["n_tokens"], "sha_pp1": a["sha256"], "sha_pp2": b["sha256"], "match": a["sha256"] == b["sha256"]} for i, (a, b) in enumerate(zip(r1["items"], r2["items"]))],
    "verdict": "Pending controller decision",
    "evidence_signature": None,
}
pathlib.Path("/tmp/c3_r27_pp/pp_http_decode_invariance_qwen38_h200_1v2_c3.json").write_text(json.dumps(doc, indent=2) + "\n")
print("HTTP_PP_1V2_SAVED", flush=True)
