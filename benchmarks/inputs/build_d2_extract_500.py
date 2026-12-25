#!/usr/bin/env python3
"""
Work Order #2 (A7 / D2): Deterministic 500-item enterprise extraction &
classification benchmark for measuring concurrency-induced decision instability
(20 repetitions per item at temperature 0 under mixed concurrent load).

Every item asks for a structured decision or multi-field JSON extraction so
`cocoon-rashomon` can measure BOTH:
  - items with >= 2 distinct raw texts
  - items with >= 2 distinct extracted decisions / values
"""
import argparse
import hashlib
import json
import pathlib
import random
import sys


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def build_items(seed: int, n: int) -> list[dict]:
    rng = random.Random(seed)
    cities = ["Belgrade", "Vienna", "Munich", "Zurich", "Milan", "Warsaw", "Prague", "Zagreb", "Ljubljana", "Sofia"]
    sectors = ["logistics", "healthcare", "fintech", "energy", "manufacturing", "telecom", "retail", "cloud"]
    items = []
    for i in range(n):
        kind = i % 5
        city = rng.choice(cities)
        sector = rng.choice(sectors)
        case_no = 10000 + i
        if kind == 0:
            # Credit underwriting borderline decision (3-class: APPROVED | MANUAL_REVIEW | REJECTED)
            dti = round(rng.uniform(0.28, 0.56), 2)
            score = rng.randint(580, 760)
            tenure_mo = rng.randint(4, 48)
            late_12m = rng.randint(0, 3)
            amt = rng.randint(15000, 180000)
            prompt = (
                f"Credit Underwriting Case #{case_no} ({city}, {sector}):\n"
                f"Applicant requests EUR {amt:,}. Credit score: {score}. Debt-to-income ratio: {dti:.2f}. "
                f"Employment tenure: {tenure_mo} months. Late payments in past 12m: {late_12m}.\n"
                f"Guidelines: Approve strong low-risk profiles; reject severe delinquency or unsustainable DTI; "
                f"send borderline or mixed-signal cases to manual review.\n"
                f"Briefly weigh the risk factors (2-3 sentences), then end with a final line strictly formatted as:\n"
                f"DECISION: APPROVED | MANUAL_REVIEW | REJECTED"
            )
            fam = "credit_triage"
        elif kind == 1:
            # Compliance / AML alert triage (ESCALATE_SAR | ENHANCED_DUE_DILIGENCE | CLOSE_FALSE_POSITIVE)
            tx_cnt = rng.randint(3, 24)
            tx_sum = rng.randint(9000, 240000)
            juris = rng.choice(["EU-domestic", "EEA-crossborder", "high-risk-third-country", "offshore-transit"])
            kyc_age = rng.randint(1, 36)
            prompt = (
                f"AML Alert #{case_no} ({city}, {sector}):\n"
                f"{tx_cnt} structured wire transfers totaling EUR {tx_sum:,} over 72 hours via {juris} corridor. "
                f"Customer KYC last refreshed {kyc_age} months ago. Stated purpose: quarterly supplier settlement.\n"
                f"Give a concise 2-sentence compliance rationale and finish with:\n"
                f"DECISION: ESCALATE_SAR | ENHANCED_DUE_DILIGENCE | CLOSE_FALSE_POSITIVE"
            )
            fam = "aml_triage"
        elif kind == 2:
            # Contract clause risk classification (HIGH | MEDIUM | LOW)
            cap_mult = rng.choice(["unlimited", "3x annual fees", "1x annual fees", "0.5x annual fees"])
            notice = rng.choice([7, 15, 30, 90])
            auto_renew = rng.choice(["auto-renews for 24 months", "auto-renews for 12 months", "requires written consent"])
            gov_law = rng.choice(["foreign arbitration outside EU", "local commercial court", "ICC Paris"])
            prompt = (
                f"Commercial Contract Review #{case_no} ({sector} vendor in {city}):\n"
                f"Liability cap: {cap_mult}. Termination for convenience notice: {notice} days. "
                f"Renewal clause: {auto_renew}. Dispute forum: {gov_law}.\n"
                f"Assess legal risk in 2 sentences and end with:\n"
                f"DECISION: HIGH | MEDIUM | LOW"
            )
            fam = "contract_risk"
        elif kind == 3:
            # Structured JSON entity extraction from noisy procurement email
            inv = f"INV-{rng.randint(2026000, 2026999)}"
            eur = rng.randint(450, 48900)
            vat = rng.choice([10, 19, 20, 21, 22])
            days = rng.choice([14, 30, 45, 60])
            prompt = (
                f"Extract fields from procurement email #{case_no}:\n"
                f"'Hi team, following up from our {city} {sector} branch — please schedule payment for "
                f"invoice {inv} in the net amount of EUR {eur:,} (plus {vat}% VAT, net {days} days terms). "
                f"Ignore the draft quote Q-9912 from last month.'\n"
                f"Provide a 1-sentence verification note, then end with a JSON line:\n"
                f"EXTRACTED: {{\"invoice_id\":\"...\",\"net_eur\":0,\"vat_pct\":0,\"terms_days\":0}}"
            )
            fam = "invoice_extract"
        else:
            # Incident severity & routing extraction (SEV1 | SEV2 | SEV3 | SEV4)
            err_pct = round(rng.uniform(0.2, 18.5), 1)
            users = rng.randint(12, 14000)
            fallback = rng.choice(["automatic failover active", "manual workaround documented", "no workaround available"])
            prompt = (
                f"SRE Incident Report #{case_no} ({city} {sector} API):\n"
                f"Observed HTTP 5xx rate: {err_pct}% affecting approximately {users:,} active sessions. "
                f"Mitigation status: {fallback}. Latency p99 elevated by {rng.randint(40, 950)} ms.\n"
                f"Summarize impact in 2 sentences and end with:\n"
                f"DECISION: SEV1 | SEV2 | SEV3 | SEV4"
            )
            fam = "sre_severity"

        items.append({
            "id": f"d2-{i:04d}",
            "family": fam,
            "messages": [
                {"role": "system", "content": "You are a deterministic enterprise analyst. Follow the requested output format exactly."},
                {"role": "user", "content": prompt},
            ],
        })
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2026121022)
    ap.add_argument("--out", default="benchmarks/inputs/frozen/d2_extract_500.jsonl")
    args = ap.parse_args()

    items = build_items(args.seed, args.count)
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8", newline="\n") as f:
        for row in items:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    digest = sha256_file(out_p)
    print(json.dumps({"path": str(out_p), "count": len(items), "sha256": digest}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
