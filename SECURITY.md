# Security Policy

## Supported Versions

Kvark Cocoon is distributed as a single Apache-2.0 product. Security fixes are applied to the active `main` branch and release lines:

| Version | Supported |
| --- | --- |
| Current release (`0.9.x` / `main`) | Yes |
| Older snapshots | No |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for suspected security vulnerabilities.

Report vulnerabilities privately using **GitHub Private Security Advisories**:
- Go to **Security -> Advisories -> Report a vulnerability** on [github.com/Egzakta-AILab/kvark-cocoon](https://github.com/Egzakta-AILab/kvark-cocoon).

### What to include

- Affected binary or crate (`cocoon-serve`, `cocoon-verify`, `cocoon-format`, `cocoon-engine`, etc.) and exact git commit or release tag.
- Minimal reproduction request, input file, or configuration flags.
- Expected vs actual behavior and observed impact (DoS, auth bypass, memory safety, integrity bypass, etc.).

### Response targets

- Initial acknowledgement: within 3 business days.
- Triage and remediation plan: within 7 business days.
- Coordinated disclosure: we aim to publish a fix and advisory within 30 days of confirmation (or sooner for critical network-facing issues).

## Security Model & Scope

### Included in scope

- Network-facing HTTP/SSE parsing, authentication (`--api-key`, `--admin-key`), connection/body limits, and request handling in `cocoon-serve` / `cocoon-serve-core` / `cocoon-batch` / `dp_router`.
- Model file, tokenizer, and JSON parsers (`cocoon-format`, `cocoon-tok`) handling untrusted inputs.
- Audit ledger cryptography and verification (`cocoon-format::crypto`, `cocoon-format::record`, `cocoon-verify`).
- Release packaging, checksum verification, and installer scripts (`scripts/install.sh`, `scripts/install.ps1`).

### Deployment expectations & out-of-scope items

- **TLS termination:** `cocoon-serve` speaks plaintext HTTP/1.1. Terminate TLS in front of it with a reverse proxy (nginx, Caddy, Envoy) whenever exposing it beyond loopback.
- **Public bind guard:** Binding to a non-loopback address without `--api-key` / `COCOON_API_KEY` is refused by default unless `--allow-unauthenticated-public-bind` is explicitly passed.
- **Admin endpoints:** Destructive or state-resetting endpoints (`/v1/records/shred`, `/reset_prefix_cache`) require `--admin-key` / `COCOON_ADMIN_KEY` and remain disabled (`403`) when unconfigured.
- **Host runtime dependencies:** The Rust workspace has zero external Rust crate dependencies (`Cargo.lock`), but runtime binaries dynamically load the host NVIDIA driver (`libcuda.so.1` / `nvcuda.dll`), OS libc, and system TLS/crypto libraries (when optional features are used). Host OS and driver CVEs remain the host operator's responsibility.
- **Third-party model weights:** Weights downloaded via `--pull hf://org/repo@<revision>` come from external repositories; pin exact commit SHAs for reproducible and auditable deployments.
