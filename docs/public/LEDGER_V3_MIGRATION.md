# Audit log format migration: `cocoon-record/2` to `cocoon-record/3`

`cocoon-record/3` replaces the older v2 plaintext hashing layout to support GDPR Art. 17 erasure requests and stricter offline replay checks. In Kvark Cocoon `0.9.0`, treat the audit log and `cocoon-verify` replay path as an experimental preview; see [KNOWN_ISSUES.md](../../KNOWN_ISSUES.md) for remaining hardening work.

## Key changes from v2 to v3

1. Unlinkable subject references (`subject_ref`):
   v2 wrote a deterministic hash of `subject_id` into plaintext, so anyone holding `ledger.jsonl` could confirm a guessed user ID even after key deletion. v3 keeps a 256-bit `deployment.secret` inside `keys/` (never written to `ledger.jsonl`), names per-subject encryption-key files (`DEK` = data encryption key) using `HMAC-SHA256(deployment.secret, "cocoon-dek-slot/3|" + subject_id)`, and writes only `subject_ref = "sref_" + HMAC-SHA256(DEK, "cocoon-subject-ref/3")[..32]` into plaintext. Once a subject's DEK is deleted, nobody can link a guessed `subject_id` back to `subject_ref`.

2. Per-record salted commitments:
   v2 wrote unsalted SHA-256 hashes of prompts and outputs, allowing offline confirmation of predictable short answers like `"APPROVED"` or `"REJECTED"`. v3 generates a random 256-bit `commit_salt` per record, encrypts it inside the AES-256-GCM payload, and writes keyed HMAC-SHA256 commitments into plaintext. Chain verification still works without decryption keys, while offline content guessing after erasure is blocked.

3. Encrypted metadata and fixed-size payload padding:
   `finish_reason`, token counts, log-probability lengths, `temperature`, `top_p`, `top_k`, and `seed` move inside the AES-256-GCM encrypted payload. Each payload is padded with zero bytes to the next power-of-two bucket (at least `1,024` bytes) under a `CPAD` length-prefixed header so ciphertext size does not leak exact prompt or answer length.

4. Profile and build binding:
   `EngineFingerprint` records `numeric_profile_sha256`, `engine_build_id`, and `git_dirty` alongside batch-invariance mode, KV precision, quantization mode, driver version, and CUDA version.

5. Asymmetric checkpoint signatures (ECDSA P-256):
   `cocoon-verify keygen --out-priv /etc/cocoon/signing.key --out-pub /etc/cocoon/signing.pub.pem` creates a NIST P-256 keypair through the OS cryptographic library (Windows CNG `bcrypt.dll` or Linux OpenSSL `libcrypto.so.3`). Load the private key from a path strictly outside the ledger directory (`COCOON_CHECKPOINT_SIGNING_KEY=<path>`) to sign each checkpoint into `checkpoint.json`. Auditors verify signatures with only the public key: `cocoon-verify verify <dir> --pubkey /etc/cocoon/signing.pub.pem`.

6. External checkpoint anchoring (`cocoon-anchor/3`):
   Setting `COCOON_EXTERNAL_ANCHOR_LOG=<path>` appends each checkpoint to an external JSONL stream strictly outside the ledger directory so you can forward it to a write-once store (WORM), an RFC 3161 timestamp authority (TSA), or an independent witness. `cocoon-verify verify <dir> --pubkey <pub.pem> --anchor-series <anchors.jsonl>` detects tail truncation or full ledger regeneration.

7. Strict offline verification:
   `cocoon-verify verify` prints `PASS` (exit `0`) only when hash-chain integrity, ECDSA P-256 signature verification against an auditor-supplied `--pubkey`, and external `--anchor-series` validation all succeed. Checking only with the operator's local HMAC key prints `PARTIAL (operator trust only)` and exits `2` unless `--allow-partial` is passed.

## Fixes added in `0.9.0`

- The batched server (`cocoon-enterprise`) now appends audit-log entries on streaming OpenAI and Anthropic responses and on stop-string early breaks, and reports append failures explicitly instead of returning silent HTTP 200 or empty text.
- `cocoon-verify replay` now restores the recorded `seed` into the replay request body, fails if expected log probabilities are missing from the replay response, and requires a matching `replay_fingerprint` by default (pass `--allow-fingerprint-mismatch` to opt out).

External KMS/HSM key wrapping, OS-validated FIPS 140-3 crypto modules, and automated WORM/TSA forwarding remain on the roadmap.

## Migration and key lifecycle

- Existing `cocoon-record/2` directories cannot be appended to or verified under `cocoon-record/3`. Archive v2 directories before starting a new v3 `--record-dir`.
- Keep the ECDSA P-256 signing private key outside `--record-dir` on a separate permission boundary, and share only the public key (`SPKI` PEM format) with auditors.
- Forward the `cocoon-anchor/3` stream to storage the serving operator cannot overwrite.
- Deleting a key file on flash storage or leaving `keys/` in filesystem snapshots does not guarantee physical erasure. Exclude `keys/` (including `deployment.secret` and `dek_*.key`) from all backups and snapshots, and plan to wrap DEKs under a hardware-backed key-encryption key (KEK: TPM, HSM, or KMS) once available.
- Automated regression tests cover erasure probing (`appendix_a_erasure_probe_finds_no_match`), asymmetric signing and anchor checks (`wp6_asymmetric_ecdsa_p256_external_anchor_and_regeneration_regression`), and CLI rejection of truncated or regenerated ledgers (`wp6_cli_appendix_a_and_pubkey_external_anchor_regeneration_regression`).
