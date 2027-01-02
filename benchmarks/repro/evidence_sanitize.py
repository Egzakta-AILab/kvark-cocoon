#!/usr/bin/env python3
"""Source-level evidence sanitizer (Work Order #3 Amendment 12 Section C1).

Runners import this helper before writing evidence JSONs so future evidence records
GPU model, driver, OS, PCIe link, power limits, and engine versions — never user-profile
paths, drive-letter project paths, agent scratch paths, IP addresses, SSH targets,
internal hostnames, or rented instance/offer IDs.
"""
from __future__ import annotations

import copy
import os
import pathlib
import re
from typing import Any

ALLOWED_IPV4 = frozenset({"0.0.0.0", "127.0.0.1"})
RFC5737_PREFIXES = ("192.0.2.", "198.51.100.", "203.0.113.")

# Keys whose values belong strictly in private fleet ledgers, never evidence JSONs
RENTED_ID_KEYS = frozenset({
    "instance_id",
    "offer_id",
    "machine_id",
    "host_id",
    "ssh_host",
    "ssh_port",
})

_RX_WIN_USER = re.compile(r"[A-Za-z]:\\Users\\[^\\/\s\"']+\\?", re.I)
_RX_WIN_USER_FWD = re.compile(r"[A-Za-z]:/Users/[^/\s\"']+/?", re.I)
_RX_UNIX_HOME = re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/", re.I)
_RX_DRIVE_ABS = re.compile(
    r"[A-Za-z]:(?:\\|/)(?:Projects|models|Temp|cocoon-arena-b-tools[^\s\"'\\/]*)(?:(?:\\|/)[^\s\"']*)?",
    re.I,
)
_RX_BRAIN = re.compile(r"[^\s\"']*\.gemini[/\\]antigravity[/\\]brain[/\\][^\s\"']*", re.I)
_RX_SSH = re.compile(r"\b[A-Za-z][A-Za-z0-9._-]{1,31}@(?:[0-9]{1,3}(?:\.[0-9]{1,3}){3}|[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)(?::\d+)?\b")
_RX_SSH_PORT = re.compile(r"ssh\s+-p\s+\d+\s+\S+", re.I)
_RX_IPV4 = re.compile(
    r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?!(?:\.\d|\d))"
)
_RX_RENTED_HASH = re.compile(r"#(?:65|66)\d{6}\b")
_RX_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_RX_SECRET = re.compile(r"\b(?:hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,})\b")


def _extra_terms_rx() -> re.Pattern[str] | None:
    terms = [t.strip() for t in os.environ.get("COCOON_SANITIZE_EXTRA_TERMS", "").split(",") if t.strip()]
    if not terms:
        return None
    return re.compile(r"\b(?:" + "|".join(re.escape(t) for t in terms) + r")\b", re.I)


def _replace_non_doc_ip(m: re.Match[str]) -> str:
    ip = m.group(0)
    if ip in ALLOWED_IPV4 or ip.startswith(RFC5737_PREFIXES):
        return ip
    return "<redacted-ip>"


def sanitize_text(s: str) -> str:
    """Replace sensitive paths, IPs, SSH targets, emails, and secrets."""
    if not s:
        return s
    out = _RX_BRAIN.sub("<agent-scratch>", s)
    out = _RX_DRIVE_ABS.sub(lambda m: "<local-path>/" + pathlib.PureWindowsPath(m.group(0)).name, out)
    out = _RX_WIN_USER.sub("<user-home>/", out)
    out = _RX_WIN_USER_FWD.sub("<user-home>/", out)
    out = _RX_UNIX_HOME.sub("<user-home>/", out)
    out = _RX_SSH_PORT.sub("ssh <redacted-target>", out)
    out = _RX_SSH.sub("<redacted-ssh>", out)
    out = _RX_IPV4.sub(_replace_non_doc_ip, out)
    out = _RX_RENTED_HASH.sub("#<redacted-instance>", out)
    extra = _extra_terms_rx()
    if extra is not None:
        out = extra.sub("<redacted-host>", out)
    out = _RX_EMAIL.sub("<redacted-email>", out)
    out = _RX_SECRET.sub("<redacted-token>", out)
    return out


def sanitize_d2_record(d2: dict[str, Any]) -> dict[str, Any]:
    """Return a clean copy of a D2 machine record keeping hardware/OS specs without rental IDs or host IPs."""
    clean = copy.deepcopy(d2)
    for k in RENTED_ID_KEYS:
        clean.pop(k, None)
    return sanitize_evidence_doc(clean)


def sanitize_evidence_doc(obj: Any) -> Any:
    """Recursively sanitize strings and strip rented/SSH identifier keys without altering any numeric measurements."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in RENTED_ID_KEYS:
                continue
            out[k] = sanitize_evidence_doc(v)
        return out
    if isinstance(obj, list):
        return [sanitize_evidence_doc(x) for x in obj]
    if isinstance(obj, str):
        return sanitize_text(obj)
    return obj
