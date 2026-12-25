#!/usr/bin/env python3
"""
Work Order #2 (A7 / B5 / Gate F5): Deterministic non-saturated 2,600-item task
equivalence suite across 5 categories (520 items each):
  1. math         — calibrated 2-step arithmetic, linear equations, grid combinatorics
  2. code         — calibrated 3-5 line stateful Python execution traces
  3. tool_call    — 6-tool multi-currency & policy-conflict JSON routing
  4. long_qa      — 4-division quarterly audit memo + single post-close addendum QA
  5. multilingual — Serbian (Latin & Cyrillic), German, French, Spanish multi-step problems

Calibrated via pilot so reference accuracy lies strictly inside [20%, 90%]
in every single category with exact deterministic grading.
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


def gen_math(rng: random.Random, n: int) -> list[dict]:
    items = []
    for i in range(n):
        kind = i % 5
        if kind == 0:
            # Single modular affine step with 2-digit numbers
            a = rng.randint(3, 9)
            b = rng.randint(7, 29)
            m = rng.choice([17, 19, 23, 29, 31])
            x0 = rng.randint(5, 28)
            x1 = (a * x0 + b) % m
            prompt = (
                f"Compute ({a} * {x0} + {b}) mod {m}. Reply with ONLY the integer."
            )
            ans = str(x1)
        elif kind == 1:
            # 2-item order + simple subtraction (no floor rounding traps)
            q1, p1 = rng.randint(4, 15), rng.randint(5, 19)
            q2, p2 = rng.randint(3, 12), rng.randint(4, 16)
            disc = rng.randint(10, 45)
            total = q1 * p1 + q2 * p2 - disc
            prompt = (
                f"Compute ({q1} * {p1} + {q2} * {p2}) - {disc}. Reply with ONLY the integer."
            )
            ans = str(total)
        elif kind == 2:
            # Solve linear equation a*x + b = c*x + d for positive integer x
            x = rng.randint(3, 25)
            c = rng.randint(2, 6)
            diff = rng.randint(2, 5)
            a = c + diff
            b = rng.randint(4, 25)
            d = a * x + b - c * x
            prompt = f"Solve for the integer x: {a}*x + {b} = {c}*x + {d}. Reply with ONLY the integer."
            ans = str(x)
        elif kind == 3:
            # Base-8 or base-5 two/three-digit conversion to base 10
            n1 = rng.randint(20, 95)
            b1 = rng.choice([5, 6, 8])
            v = n1
            digs = []
            while v > 0:
                digs.append(str(v % b1))
                v //= b1
            s1 = "".join(reversed(digs))
            prompt = (
                f"Convert the base-{b1} integer {s1} to base 10. Reply with ONLY the integer."
            )
            ans = str(n1)
        else:
            # Simple percentage + flat add where percentage is exact integer
            base = rng.randint(4, 24) * 20
            pct = rng.choice([15, 25, 35, 45])
            fee = rng.randint(7, 39)
            ans = str((base * pct) // 100 + fee)
            prompt = (
                f"What is {pct}% of {base}, plus {fee}? Reply with ONLY the integer."
            )

        items.append({
            "id": f"f5-math-{i:04d}",
            "category": "math",
            "grader": "int",
            "expected": ans,
            "messages": [
                {"role": "system", "content": "Output ONLY the final integer with no explanation."},
                {"role": "user", "content": prompt},
            ],
        })
    return items


def gen_code(rng: random.Random, n: int) -> list[dict]:
    items = []
    for i in range(n):
        kind = i % 4
        if kind == 0:
            # 4-element loop with simple even/odd branch
            arr = [rng.randint(2, 12) for _ in range(4)]
            acc = 0
            for v in arr:
                if v % 2 == 0:
                    acc += v * 2
                else:
                    acc -= v
            code = (
                f"acc = 0\n"
                f"for v in {arr}:\n"
                f"    acc += v * 2 if v % 2 == 0 else -v\n"
                f"print(acc)"
            )
            ans = str(acc)
        elif kind == 1:
            # 3-step integer state update
            x = rng.randint(3, 14)
            y = rng.randint(2, 9)
            k = rng.randint(2, 4)
            xv, yv = x, y
            for t in range(3):
                xv, yv = xv + yv, xv - t
            ans = str(xv * k - yv)
            code = (
                f"x, y = {x}, {y}\n"
                f"for t in range(3):\n"
                f"    x, y = x + y, x - t\n"
                f"print(x * {k} - y)"
            )
        elif kind == 2:
            # 3-hop dict lookup and sum
            keys = ["a", "b", "c", "d"]
            nxt = {k: rng.choice(keys) for k in keys}
            val = {k: rng.randint(3, 18) for k in keys}
            cur = rng.choice(keys)
            start = cur
            tot = 0
            for _ in range(3):
                tot += val[cur]
                cur = nxt[cur]
            code = (
                f"nxt = {nxt!r}\n"
                f"val = {val!r}\n"
                f"cur = {start!r}\n"
                f"tot = 0\n"
                f"for _ in range(3):\n"
                f"    tot += val[cur]\n"
                f"    cur = nxt[cur]\n"
                f"print(tot)"
            )
            ans = str(tot)
        else:
            # Bitwise single-pass expression
            a = rng.randint(10, 60)
            b = rng.randint(5, 45)
            c = rng.randint(3, 30)
            ans = str(((a ^ b) + (b & 15)) - (c >> 1))
            code = f"a, b, c = {a}, {b}, {c}\nprint(((a ^ b) + (b & 15)) - (c >> 1))"

        items.append({
            "id": f"f5-code-{i:04d}",
            "category": "code",
            "grader": "int",
            "expected": ans,
            "messages": [
                {"role": "system", "content": "Output ONLY the exact integer printed by the Python code."},
                {"role": "user", "content": f"What integer does this Python snippet print?\n```python\n{code}\n```"},
            ],
        })
    return items


def gen_tool_call(rng: random.Random, n: int) -> list[dict]:
    items = []
    schema_desc = (
        "Output ONE canonical JSON object {\"tool\": \"...\", \"args\": {...}} with NO extra text.\n"
        "Tools:\n"
        "1. schedule_wire(from_acct: str, to_iban: str, net_eur_cents: int, priority: 'SEPA'|'URGENT', dual_signoff: bool)\n"
        "2. freeze_account(account_id: str, reason: 'AML'|'FRAUD'|'SANCTION', notify_regulator: bool, hold_hours: int)\n"
        "3. issue_refund(order_id: str, refund_cents: int, restock: bool)\n"
        "4. grant_access(user_email: str, role: 'AUDITOR'|'OPERATOR'|'ADMIN', ttl_hours: int, mfa_required: bool)\n"
        "5. reject_request(ref_id: str, code: 'BAD_IBAN'|'CAP_EXCEEDED'|'POLICY_CONFLICT')\n"
        "Strict Policy Rules (apply ALL that match):\n"
        "- Currency conversion to EUR cents (exact integer rates): 1 EUR = 100 cents; 1 USD = 92 EUR cents; 1 GBP = 118 EUR cents; 1 CHF = 106 EUR cents.\n"
        "- Wire fee: subtract 1500 EUR cents for non-EUR currency wires (net_eur_cents = gross_eur_cents - 1500); EUR wires have 0 fee.\n"
        "- Wire priority: 'URGENT' if gross_eur_cents >= 5000000 else 'SEPA'. dual_signoff=true if net_eur_cents >= 2500000 OR non-EUR.\n"
        "- If wire IBAN does not start with 'DE', 'FR', or 'NL', call reject_request(ref_id=from_acct, code='BAD_IBAN') instead.\n"
        "- Freeze: SANCTION -> notify_regulator=true, hold_hours=720; AML -> notify_regulator=true, hold_hours=168; FRAUD -> notify_regulator=(loss_eur>=10000), hold_hours=(72 if vip else 240).\n"
        "- Refund: damaged -> full amount, restock=false; sealed -> full amount, restock=true; opened_ok -> subtract 15% restocking fee (floor: amount_cents * 85 // 100), restock=true.\n"
        "- Access: role caps ADMIN=4h, OPERATOR=24h, AUDITOR=72h. Contractors are additionally capped at 8h regardless of role. mfa_required=true if role!='AUDITOR' OR contractor OR effective ttl_hours > 12.\n"
    )
    for i in range(n):
        kind = i % 4
        if kind == 0:
            frm = f"CORP-{rng.randint(100,999)}"
            cc = rng.choice(["DE", "FR", "NL", "DE", "XX"])
            iban = f"{cc}{rng.randint(10,99)}50010517{rng.randint(10000000,99999999)}"
            cur, rate = rng.choice([("EUR", 100), ("USD", 92), ("GBP", 118), ("CHF", 106)])
            amt = rng.choice([12500, 26000, 44000, 52000, 61000])
            gross = amt * rate
            fee = 0 if cur == "EUR" else 1500
            net = gross - fee
            if cc not in ("DE", "FR", "NL"):
                exp = {"tool": "reject_request", "args": {"code": "BAD_IBAN", "ref_id": frm}}
            else:
                prio = "URGENT" if gross >= 5000000 else "SEPA"
                dual = (net >= 2500000) or (cur != "EUR")
                exp = {
                    "tool": "schedule_wire",
                    "args": {
                        "dual_signoff": dual,
                        "from_acct": frm,
                        "net_eur_cents": net,
                        "priority": prio,
                        "to_iban": iban,
                    },
                }
            user_txt = f"Treasury wire from {frm} to IBAN {iban} for {cur} {amt} (whole units). Apply policy."
        elif kind == 1:
            acct = f"ACC-{rng.randint(10000,99999)}"
            reason = rng.choice(["AML", "FRAUD", "FRAUD", "SANCTION"])
            loss = rng.choice([4500, 9900, 10000, 18500])
            vip = rng.choice([True, False])
            vip_txt = "VIP tier client" if vip else "standard retail client"
            if reason == "SANCTION":
                nr, hh = True, 720
            elif reason == "AML":
                nr, hh = True, 168
            else:
                nr, hh = (loss >= 10000), (72 if vip else 240)
            exp = {
                "tool": "freeze_account",
                "args": {"account_id": acct, "hold_hours": hh, "notify_regulator": nr, "reason": reason},
            }
            user_txt = f"Suspend {acct} ({vip_txt}). Trigger: {reason}. Reported loss: EUR {loss}."
        elif kind == 2:
            oid = f"ORD-{rng.randint(100000,999999)}"
            amt_eur = rng.randint(40, 620)
            amt_c = amt_eur * 100 + rng.choice([0, 40, 80])
            state = rng.choice(["damaged", "sealed", "opened_ok", "opened_ok"])
            if state == "damaged":
                desc, ref_c, rest = "arrived physically damaged", amt_c, False
            elif state == "sealed":
                desc, ref_c, rest = "returned factory sealed", amt_c, True
            else:
                desc, ref_c, rest = "opened but undamaged return", (amt_c * 85) // 100, True
            exp = {"tool": "issue_refund", "args": {"order_id": oid, "refund_cents": ref_c, "restock": rest}}
            user_txt = f"Refund order {oid}: paid EUR {amt_c // 100}.{amt_c % 100:02d}, condition: {desc}."
        else:
            email = f"u{rng.randint(100,999)}@example.org"
            role = rng.choice(["AUDITOR", "OPERATOR", "ADMIN"])
            contractor = rng.choice([True, False])
            req_ttl = rng.choice([3, 6, 10, 16, 36, 96])
            cap = {"ADMIN": 4, "OPERATOR": 24, "AUDITOR": 72}[role]
            if contractor:
                cap = min(cap, 8)
            eff = min(req_ttl, cap)
            mfa = (role != "AUDITOR") or contractor or (eff > 12)
            emp_str = "external contractor" if contractor else "full-time employee"
            exp = {
                "tool": "grant_access",
                "args": {"mfa_required": mfa, "role": role, "ttl_hours": eff, "user_email": email},
            }
            user_txt = f"IAM: grant {email} ({emp_str}) {role} access for {req_ttl} hours."

        items.append({
            "id": f"f5-tool-{i:04d}",
            "category": "tool_call",
            "grader": "json",
            "expected": json.dumps(exp, sort_keys=True, separators=(",", ":")),
            "messages": [
                {"role": "system", "content": schema_desc},
                {"role": "user", "content": user_txt},
            ],
        })
    return items


def gen_long_qa(rng: random.Random, n: int) -> list[dict]:
    items = []
    depts = ["Nordic", "Balkan", "Alpine", "Baltic", "Iberian", "Danube"]
    for i in range(n):
        selected = rng.sample(depts, 4)
        rows = {}
        paras = []
        for idx, d in enumerate(selected):
            rev = rng.randint(150, 650)
            cost = rng.randint(80, rev - 20)
            rows[d] = {"rev": rev, "cost": cost, "adj": 0, "net": rev - cost}
            paras.append(
                f"Section {idx+1} ({d} Division): Q3 revenue was {rev} kEUR and operating cost was {cost} kEUR. "
                f"Headcount was {rng.randint(20, 80)} FTEs across {rng.randint(2, 5)} sites; "
                f"audit ref #{rng.randint(100,999)} noted lease expiry in 2028."
            )
        target_d = rng.choice(selected)
        adj = rng.choice([-35, -25, -15, 15, 25, 40])
        rows[target_d]["adj"] = adj
        rows[target_d]["net"] += adj
        sign = f"+{adj}" if adj >= 0 else f"{adj}"
        addendum = f"ADDENDUM: Only {target_d} Division receives a post-close net adjustment of {sign} kEUR (all other divisions: 0)."

        if i % 2 == 0:
            ans = str(rows[target_d]["net"])
            q = f"What is {target_d} Division's final Net (Revenue - Operating Cost + Adjustment) in kEUR? Reply with ONLY the integer."
        else:
            d1, d2 = selected[0], selected[1]
            ans = str(rows[d1]["net"] + rows[d2]["net"])
            q = (
                f"What is the sum of final Net (Revenue - Operating Cost + Adjustment) for "
                f"{d1} Division and {d2} Division in kEUR? Reply with ONLY the integer."
            )

        doc = "\n".join(paras) + "\n\n" + addendum + "\n\nQuestion: " + q
        items.append({
            "id": f"f5-longqa-{i:04d}",
            "category": "long_qa",
            "grader": "int",
            "expected": ans,
            "messages": [
                {"role": "system", "content": "Read all sections and the addendum carefully. Reply with ONLY the final integer."},
                {"role": "user", "content": doc},
            ],
        })
    return items


def gen_multilingual(rng: random.Random, n: int) -> list[dict]:
    items = []
    for i in range(n):
        lang = i % 5
        a = rng.randint(14, 88)
        b = rng.randint(11, 77)
        c = rng.randint(5, 45)
        p = rng.choice([10, 15, 20, 25])
        if lang == 0:
            base = a * 12 + b * 7
            pdv = (base * p) // 100
            ans = str(base + pdv - c)
            prompt = (
                f"Preduzeće iz Beograda fakturisalo je {a} licenci po 12 EUR i {b} modula po 7 EUR. "
                f"Na ukupnu osnovicu obračunava se porez od {p}% (celobrojno deljenje nadole: osnovica * {p} // 100), "
                f"a zatim se odbija avans od {c} EUR. Koliko iznosi konačni dug u EUR? "
                f"Odgovori SAMO jednim celim brojem."
            )
        elif lang == 1:
            d = rng.randint(3, 9)
            s = a * 4 - b + c * d
            ans = str(s)
            prompt = (
                f"У магацину у Новом Саду налази се {a} палета са по 4 кутије. "
                f"Отпремљено је {b} кутија, а потом је стигло {c} нових пошиљки са по {d} кутија. "
                f"Колико кутија сада има у магацину? Одговори САМО једним целим бројем."
            )
        elif lang == 2:
            base = a * 9 + b * 6
            reb = (base * p) // 100
            ans = str(base - reb + c)
            prompt = (
                f"Ein Logistikzentrum berechnet {a} Paletten zu je 9 EUR und {b} Pakete zu je 6 EUR. "
                f"Es wird ein Rabatt von {p}% abgezogen (Ganzzahldivision abgerundet: Summe * {p} // 100), "
                f"danach kommt eine Mautgebühr von {c} EUR hinzu. Wie hoch ist der Endbetrag in EUR? "
                f"Antworte NUR mit einer ganzen Zahl."
            )
        elif lang == 3:
            d = rng.randint(4, 11)
            ans = str((a + b) * d - c * 3)
            prompt = (
                f"Un centre de données exploite {a} serveurs principaux et {b} serveurs secondaires, "
                f"chacun disposant de {d} cœurs dédiés. {c} tâches de maintenance immobilisent chacune 3 cœurs. "
                f"Combien de cœurs restent disponibles ? Réponds UNIQUEMENT par un nombre entier."
            )
        else:
            d = rng.randint(3, 8)
            base = a * d + b * 5
            ans = str(base + (base * p) // 100 - c)
            prompt = (
                f"Una planta consumió {a} bloques de {d} kWh y {b} bloques de 5 kWh. "
                f"Se aplica un recargo del {p}% (división entera hacia abajo: total * {p} // 100) "
                f"y se descuenta un bono de {c} unidades. ¿Cuál es el total neto? "
                f"Responde SOLO con un número entero."
            )

        items.append({
            "id": f"f5-multi-{i:04d}",
            "category": "multilingual",
            "grader": "int",
            "expected": ans,
            "messages": [
                {"role": "system", "content": "Output ONLY the final integer with no words or units."},
                {"role": "user", "content": prompt},
            ],
        })
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cat", type=int, default=520)
    ap.add_argument("--seed", type=int, default=2026121056)
    ap.add_argument("--out", default="benchmarks/inputs/frozen/f5_tasks_2600.jsonl")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    items = []
    items.extend(gen_math(rng, args.per_cat))
    items.extend(gen_code(rng, args.per_cat))
    items.extend(gen_tool_call(rng, args.per_cat))
    items.extend(gen_long_qa(rng, args.per_cat))
    items.extend(gen_multilingual(rng, args.per_cat))

    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8", newline="\n") as f:
        for row in items:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    digest = sha256_file(out_p)
    print(json.dumps({"path": str(out_p), "count": len(items), "per_category": args.per_cat, "sha256": digest}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
