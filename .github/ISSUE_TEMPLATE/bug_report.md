---
name: Bug report
about: Report a bug in Kvark Cocoon
title: "[bug] "
labels: bug
---

## Summary
Describe what happened and what you expected to happen.

## Environment
Paste the output of `cocoon-serve doctor --json` (or fill in manually):

- **Kvark Cocoon version / git commit:**
- **OS & kernel:**
- **GPU model & VRAM:**
- **NVIDIA driver version:**
- **Model checkpoint & revision SHA (if applicable):**

## Reproduction
Provide the exact `cocoon-serve` launch command and HTTP/CLI request needed to reproduce the issue.

```bash
# Launch command
cocoon-serve ...

# Triggering request
curl ...
```

## Logs / Error Output
Paste the relevant stderr logs or HTTP status/body (remove any API keys or private hostnames).
