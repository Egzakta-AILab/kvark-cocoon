#!/usr/bin/env python3
"""Daily Radar: Automated tracking of competitor inference engines & new models/quants.

Private lab tooling ONLY (excluded from public export). Queries public GitHub Releases /
commits and HuggingFace org/model APIs with zero credentials, appends a dated JSONL
snapshot to `docs/internal/daily_radar_history.jsonl`, diffs against the prior snapshot,
and generates `docs/internal/DAILY_RADAR.md` highlighting:
  - New releases / commits across all Arena A/B/C competitors (including Amendment 10 B2
    SoloSpec self-speculation checks across Basalt, SGLang, vLLM, llama.cpp, FLYX, etc.)
  - New models, DFlash2/SoloSpec drafters, and NVFP4/EXL3/GGUF packs from tracked HF orgs
  - Actionable alerts (new opponent versions, new self-speculation support, new flagship models)

Usage:
  python scripts/daily_radar.py [--write] [--quiet]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import pathlib
import re
import sys
import urllib.error
import urllib.request
from typing import Any

REPO = pathlib.Path(__file__).resolve().parent.parent
HISTORY_JSONL = REPO / "docs" / "internal" / "daily_radar_history.jsonl"
REPORT_MD = REPO / "docs" / "internal" / "DAILY_RADAR.md"
FACTORY_QUEUE_JSONL = REPO / "docs" / "internal" / "factory_queue.jsonl"

USER_AGENT = "kvark-cocoon-daily-radar/1.0"

# GitHub repositories tracked for competitor engines & speculation methods
COMPETITOR_REPOS: list[dict[str, str]] = [
    {"name": "Basalt", "repo": "jesdga95/basalt", "scope": "Arena B (sm_120)", "watch": "solospec,dflash,qwen4,qwen3.8,blackwell"},
    {"name": "FLYX", "repo": "enwove/flyx", "scope": "Arena B (all GPUs)", "watch": "parallel,slots,batch,concurrent,dflash,solospec"},
    {"name": "llama.cpp", "repo": "ggml-org/llama.cpp", "scope": "Arena B (all GPUs)", "watch": "dflash,solospec,qwen4,qwen3.8,nvfp4,cuda"},
    {"name": "vLLM", "repo": "vllm-project/vllm", "scope": "Arena A/B/C", "watch": "solospec,dflash,batch_invariant,deterministic,qwen4,blackwell"},
    {"name": "SGLang", "repo": "sgl-project/sglang", "scope": "Arena A/B/C", "watch": "solospec,dflash,deterministic,qwen4,qwen3.8,blackwell"},
    {"name": "Hyperflare", "repo": "NVIDIA/hyperflare-inference", "scope": "Arena B/C (Blackwell)", "watch": "qwen3.8,qwen4,core,solospec"},
    {"name": "Magnitude", "repo": "magnitudedev/magnitude", "scope": "Arena B (all GPUs)", "watch": "qwen4,qwen3.8,drafter,dflash,solospec"},
    {"name": "NInfer", "repo": "Neroued/ninfer", "scope": "Arena B (sm_120a)", "watch": "qwen4,qwen3.8,solospec,dflash"},
    {"name": "NInfer-3090 (fork)", "repo": "Don-Chad/ninfer-3090", "scope": "Arena B (sm_86 fork)", "watch": "qwen4,qwen3.8"},
    {"name": "SoloSpec (NVIDIA)", "repo": "NVlabs/SoloSpec", "scope": "Amendment 10 (self-spec)", "watch": "one-pass,gemma,inkling,qwen3.8,sglang,vllm"},
    {"name": "Ollama", "repo": "ollama/ollama", "scope": "Arena B (consumer D4)", "watch": "qwen4,qwen3.8,dflash"},
    {"name": "llm.asm", "repo": "alesha-pro/llm.asm", "scope": "Diagnostic (sm_86)", "watch": "qwen4,mtp,sm_86"},
]

# GitHub orgs watched for newly published repos / packages
COMPETITOR_ORGS: list[dict[str, str]] = [
    {"name": "HyperQwen (syv-ai)", "org": "syv-ai", "scope": "Arena B (KVM Docker)"},
]

# HuggingFace orgs watched for newly updated models, drafters, and quantization packs
HF_ORGS: list[dict[str, Any]] = [
    {"name": "Qwen", "author": "Qwen", "limit": 10, "category": "base_models"},
    {"name": "DeepSeek", "author": "deepseek-ai", "limit": 10, "category": "base_models"},
    {"name": "Google (Gemma)", "author": "google", "search": "gemma-4", "limit": 8, "category": "base_models"},
    {"name": "NVIDIA (NVFP4/SoloSpec)", "author": "nvidia", "search": "SoloSpec", "limit": 10, "category": "drafters_quants"},
    {"name": "NVIDIA (NVFP4 Qwen)", "author": "nvidia", "search": "NVFP4", "limit": 10, "category": "drafters_quants"},
    {"name": "RadixArk (NVFP4/DFlash2)", "author": "RadixArk", "limit": 10, "category": "drafters_quants"},
    {"name": "z-lab (DFlash2)", "author": "z-lab", "limit": 10, "category": "drafters_quants"},
    {"name": "Strata Engine Packs", "author": "strata-engine", "limit": 15, "category": "competitor_packs"},
    {"name": "Meta-Models (Muse)", "author": "meta-models", "limit": 10, "category": "base_models"},
    {"name": "Z.ai (GLM)", "author": "zai-org", "limit": 8, "category": "base_models"},
    {"name": "Moonshot (Kimi)", "author": "moonshotai", "limit": 8, "category": "base_models"},
    {"name": "MiniMax", "author": "MiniMaxAI", "limit": 8, "category": "base_models"},
    {"name": "Unsloth (GGUF)", "author": "unsloth", "search": "Qwen4", "limit": 8, "category": "drafters_quants"},
]


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_json(url: str, timeout: int = 15) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", errors="replace"))


def check_github_repo(spec: dict[str, str]) -> dict[str, Any]:
    repo = spec["repo"]
    out: dict[str, Any] = {
        "name": spec["name"],
        "repo": repo,
        "scope": spec["scope"],
        "latest_tag": "",
        "release_date": "",
        "release_url": "",
        "latest_commit_sha": "",
        "latest_commit_date": "",
        "latest_commit_msg": "",
        "watch_hits": [],
        "error": "",
    }
    watch_terms = [w.strip().lower() for w in spec.get("watch", "").split(",") if w.strip()]
    text_blob = ""
    try:
        rel = fetch_json(f"https://api.github.com/repos/{repo}/releases/latest")
        out["latest_tag"] = str(rel.get("tag_name") or "")
        out["release_date"] = str(rel.get("published_at") or "")[:10]
        out["release_url"] = str(rel.get("html_url") or "")
        text_blob += " " + str(rel.get("name") or "") + " " + str(rel.get("body") or "")[:4000]
    except urllib.error.HTTPError as e:
        if e.code != 404:
            out["error"] = f"release HTTP {e.code}"
    except Exception as e:
        out["error"] = str(e)[:120]

    try:
        commits = fetch_json(f"https://api.github.com/repos/{repo}/commits?per_page=3")
        if isinstance(commits, list) and commits:
            c0 = commits[0]
            out["latest_commit_sha"] = str(c0.get("sha") or "")[:10]
            cm = c0.get("commit") or {}
            out["latest_commit_date"] = str((cm.get("committer") or {}).get("date") or "")[:10]
            msg0 = str(cm.get("message") or "").splitlines()[0][:110]
            out["latest_commit_msg"] = msg0
            for c in commits:
                text_blob += " " + str((c.get("commit") or {}).get("message") or "")[:300]
    except Exception as e:
        if not out["error"]:
            out["error"] = f"commits: {str(e)[:100]}"

    low = text_blob.lower()
    out["watch_hits"] = sorted({w for w in watch_terms if w in low})
    return out


def check_github_org(spec: dict[str, str]) -> dict[str, Any]:
    org = spec["org"]
    out: dict[str, Any] = {"name": spec["name"], "org": org, "scope": spec["scope"], "repos": [], "error": ""}
    try:
        arr = fetch_json(f"https://api.github.com/orgs/{org}/repos?sort=pushed&per_page=15")
        if isinstance(arr, list):
            out["repos"] = [
                {
                    "full_name": str(x.get("full_name") or ""),
                    "pushed_at": str(x.get("pushed_at") or "")[:10],
                    "description": str(x.get("description") or "")[:100],
                }
                for x in arr
            ]
    except Exception as e:
        out["error"] = str(e)[:120]
    return out


def check_hf_org(spec: dict[str, Any]) -> dict[str, Any]:
    author = spec["author"]
    limit = int(spec.get("limit", 10))
    search = str(spec.get("search") or "")
    url = f"https://huggingface.co/api/models?author={author}&sort=lastModified&direction=-1&limit={limit}"
    if search:
        url += f"&search={urllib.request.quote(search)}"
    out: dict[str, Any] = {
        "name": spec["name"],
        "author": author,
        "search": search,
        "category": spec["category"],
        "models": [],
        "error": "",
    }
    try:
        arr = fetch_json(url)
        if isinstance(arr, list):
            for m in arr:
                out["models"].append({
                    "id": str(m.get("id") or ""),
                    "last_modified": str(m.get("lastModified") or "")[:10],
                    "downloads": int(m.get("downloads") or 0),
                    "likes": int(m.get("likes") or 0),
                })
    except Exception as e:
        out["error"] = str(e)[:120]
    return out


def load_last_snapshot() -> dict[str, Any] | None:
    if not HISTORY_JSONL.is_file():
        return None
    lines = [l.strip() for l in HISTORY_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not lines:
        return None
    try:
        return json.loads(lines[-1])
    except Exception:
        return None


def compute_deltas(prev: dict[str, Any] | None, curr: dict[str, Any]) -> list[str]:
    if not prev:
        return ["Initial baseline snapshot captured; deltas will populate from the next daily run."]
    alerts: list[str] = []
    prev_repos = {r["repo"]: r for r in prev.get("competitor_repos", [])}
    for r in curr.get("competitor_repos", []):
        pr = prev_repos.get(r["repo"])
        if not pr:
            alerts.append(f"[NEW TRACKED ENGINE] `{r['name']}` (`{r['repo']}`): tag=`{r['latest_tag']}` commit=`{r['latest_commit_sha']}`")
            continue
        if r["latest_tag"] and r["latest_tag"] != pr.get("latest_tag"):
            alerts.append(
                f"[NEW RELEASE] **`{r['name']}`** (`{r['repo']}`): `{pr.get('latest_tag') or 'none'}` -> **`{r['latest_tag']}`** "
                f"({r['release_date']}; watch hits: {', '.join(r['watch_hits']) or 'none'})"
            )
        elif r["latest_commit_sha"] and r["latest_commit_sha"] != pr.get("latest_commit_sha"):
            alerts.append(
                f"[NEW COMMIT] `{r['name']}` (`{r['repo']}`): `{pr.get('latest_commit_sha')}` -> `{r['latest_commit_sha']}` "
                f"({r['latest_commit_date']}): {r['latest_commit_msg']}"
            )
    prev_orgs = {o["org"]: {x["full_name"] for x in o.get("repos", [])} for o in prev.get("competitor_orgs", [])}
    for o in curr.get("competitor_orgs", []):
        old_set = prev_orgs.get(o["org"], set())
        for rr in o.get("repos", []):
            if rr["full_name"] not in old_set:
                alerts.append(f"[NEW ORG REPO] **`{o['name']}`**: `{rr['full_name']}` ({rr['pushed_at']})")
    prev_hf: dict[str, set[str]] = {}
    for h in prev.get("hf_orgs", []):
        key = f"{h['author']}|{h.get('search', '')}"
        prev_hf[key] = {m["id"] for m in h.get("models", [])}
    for h in curr.get("hf_orgs", []):
        key = f"{h['author']}|{h.get('search', '')}"
        old_ids = prev_hf.get(key, set())
        for m in h.get("models", []):
            if m["id"] not in old_ids:
                alerts.append(f"[NEW MODEL/PACK] **`{h['name']}`**: `{m['id']}` (modified `{m['last_modified']}`, likes={m['likes']})")
    if not alerts:
        alerts.append("No new competitor releases, org repos, or watched HF models since the previous snapshot.")
    return alerts


def render_markdown(snap: dict[str, Any], prev_ts: str, alerts: list[str]) -> str:
    lines: list[str] = [
        "# Kvark Cocoon — Daily Competitor & Model Radar (Internal)",
        "",
        f"> **Snapshot UTC:** `{snap['utc_timestamp']}` · **Previous snapshot:** `{prev_ts or 'none (baseline)'}`  ",
        "> **Scope:** Daily automated tracking of Arena A/B/C inference engines, Amendment 10 B2 SoloSpec/self-speculation releases, and flagship HuggingFace model/drafter/quant drops.",
        "",
        "## 1. Changes & Alerts Since Previous Snapshot",
        "",
    ]
    for a in alerts:
        lines.append(f"- {a}")
    lines.extend([
        "",
        "## 2. Competitor Inference Engines (GitHub Releases & Latest Commits)",
        "",
        "| Engine | Repo | Scope | Latest Release | Release Date | Latest Commit | Commit Date | Watch Hits (SoloSpec/DFlash/Batch) |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for r in snap["competitor_repos"]:
        tag = f"`{r['latest_tag']}`" if r["latest_tag"] else "*(no release)*"
        sha = f"`{r['latest_commit_sha']}`" if r["latest_commit_sha"] else f"*(err: {r['error']})*"
        hits = ", ".join(f"`{h}`" for h in r["watch_hits"]) if r["watch_hits"] else "—"
        lines.append(
            f"| **{r['name']}** | `{r['repo']}` | {r['scope']} | {tag} | {r['release_date'] or '—'} | {sha} | {r['latest_commit_date'] or '—'} | {hits} |"
        )
    for o in snap["competitor_orgs"]:
        rnames = ", ".join(f"`{x['full_name']}` ({x['pushed_at']})" for x in o.get("repos", [])[:5]) or (f"*(err: {o['error']})*" if o.get("error") else "—")
        lines.append(f"| **{o['name']}** | `org:{o['org']}` | {o['scope']} | — | — | — | — | {rnames} |")

    lines.extend([
        "",
        "## 3. Watched Models, Drafters & Quantization Packs (HuggingFace — Most Recently Updated)",
        "",
        "| Source | Category | Top Recent Models / Packs (id · last modified) |",
        "|---|---|---|",
    ])
    for h in snap["hf_orgs"]:
        if h.get("error"):
            m_str = f"*(err: {h['error']})*"
        else:
            m_str = "; ".join(f"`{m['id']}` ({m['last_modified']})" for m in h.get("models", [])[:4]) or "—"
        lines.append(f"| **{h['name']}** | `{h['category']}` | {m_str} |")

    lines.extend([
        "",
        "## 4. Unverified Community Claims (No Action)",
        "",
        "| Source | Claim | Disposition |",
        "|---|---|---|",
        "| **NeuralSplice README** (`RTX 3090`) | `Strata Q4Lite + DFlash2, 303.79 tok/s` (`240K` context; no model/parameter count, no batch size, no evidence link) | Unverified community claim — not a reproducible opponent configuration for our Arena B rows; no action (recorded `2026-12-21`). |",
        "",
        "---",
        "_Generated automatically by `scripts/daily_radar.py`. Appended to `docs/internal/daily_radar_history.jsonl`. Private lab only — never exported._",
        "",
    ])
    return "\n".join(lines)


def enqueue_candidates(snap: dict[str, Any], queue_file: pathlib.Path = FACTORY_QUEUE_JSONL) -> int:
    """Append newly observed HF model candidates to a local Factory review queue.

    Strict safety boundary (Brief C F4): NEVER downloads model weights and NEVER rents GPUs.
    Every queued entry records `auto_download: false`, `auto_rent_gpu: false`, and
    `status: "queued_for_review"`, deduplicated by `(repo_id, last_modified)`.
    """
    existing_keys: set[tuple[str, str]] = set()
    if queue_file.is_file():
        for line in queue_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                existing_keys.add((str(rec.get("repo_id") or ""), str(rec.get("last_modified") or "")))
            except Exception:
                continue

    added = 0
    queue_file.parent.mkdir(parents=True, exist_ok=True)
    with queue_file.open("a", encoding="utf-8", newline="\n") as fh:
        for h in snap.get("hf_orgs", []):
            if h.get("category") != "base_models":
                continue
            for m in h.get("models", []):
                repo_id = str(m.get("id") or "")
                last_mod = str(m.get("last_modified") or "")
                if not repo_id or (repo_id, last_mod) in existing_keys:
                    continue
                entry = {
                    "schema": "cocoon-factory-queue-item/1",
                    "enqueued_at_utc": snap.get("utc_timestamp") or utc_now(),
                    "repo_id": repo_id,
                    "source": h.get("name"),
                    "category": h.get("category"),
                    "last_modified": last_mod,
                    "likes": int(m.get("likes") or 0),
                    "downloads": int(m.get("downloads") or 0),
                    "status": "queued_for_review",
                    "auto_download": False,
                    "auto_rent_gpu": False,
                }
                fh.write(json.dumps(entry) + "\n")
                existing_keys.add((repo_id, last_mod))
                added += 1
    return added


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="Write docs/internal/DAILY_RADAR.md and append to daily_radar_history.jsonl")
    ap.add_argument("--enqueue", action="store_true", help="Enqueue new HF base-model candidates into local Factory queue (never downloads weights or rents GPUs)")
    ap.add_argument("--queue-file", default=str(FACTORY_QUEUE_JSONL), help="Local JSONL queue path for --enqueue")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    prev = load_last_snapshot()
    prev_ts = str(prev.get("utc_timestamp", "")) if prev else ""

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        f_repos = [ex.submit(check_github_repo, s) for s in COMPETITOR_REPOS]
        f_orgs = [ex.submit(check_github_org, s) for s in COMPETITOR_ORGS]
        f_hf = [ex.submit(check_hf_org, s) for s in HF_ORGS]
        repos_res = [f.result() for f in f_repos]
        orgs_res = [f.result() for f in f_orgs]
        hf_res = [f.result() for f in f_hf]

    snap = {
        "schema": "cocoon-daily-radar/1",
        "utc_timestamp": utc_now(),
        "competitor_repos": repos_res,
        "competitor_orgs": orgs_res,
        "hf_orgs": hf_res,
    }
    alerts = compute_deltas(prev, snap)
    md = render_markdown(snap, prev_ts, alerts)

    if args.write:
        HISTORY_JSONL.parent.mkdir(parents=True, exist_ok=True)
        with HISTORY_JSONL.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(snap) + "\n")
        REPORT_MD.write_text(md, encoding="utf-8", newline="\n")

    enqueued = 0
    if args.enqueue:
        enqueued = enqueue_candidates(snap, pathlib.Path(args.queue_file))

    if not args.quiet:
        print(f"=== Daily Radar ({snap['utc_timestamp']}) ===")
        for a in alerts:
            print(" ", a)
        print(f"Checked {len(repos_res)} competitor repos, {len(orgs_res)} orgs, {len(hf_res)} HF feeds.")
        if args.write:
            print(f"Wrote {REPORT_MD} and appended to {HISTORY_JSONL}")
        if args.enqueue:
            print(f"Enqueued {enqueued} candidate(s) into {args.queue_file} (no auto-download, no GPU rental)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
