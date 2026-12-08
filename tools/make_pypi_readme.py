#!/usr/bin/env python3
"""Generate a PyPI-safe README from the repo README.md.

Differences from the GitHub version (written to stdout):
  1. the GitHub-only <div align="center"> header (badges + TOC) is replaced
     by a plain Markdown header (PyPI does not need the TOC, and the
     relative badge links would break);
  2. the ```mermaid block is replaced by an ASCII diagram (PyPI renders
     mermaid as a raw code block);
  3. repo-relative links (VERSIONING.md, LICENSE, docs/..., ...) are
     rewritten to absolute GitHub blob URLs.

Usage:  python tools/make_pypi_readme.py > README.pypi.md
"""

import re
import sys
from pathlib import Path

REPO = "https://github.com/HappyLite-AI/HL-HexCore/blob/main"

PLAIN_HEADER = """# HL-HexCore

**A paged, prefix-sharing, quantized (FP16 / INT4 / INT2) KV-cache & CUDA attention engine for LLM inference**

*Engineered in C++20 and CUDA by [Happy Lite](https://github.com/HappyLite-AI)*

---
"""

ASCII_DIAGRAM = """```text
Inference Scheduler
      │  begin / grow / share / end
      ▼
PagedKVCache (C++20 host allocator) ──telemetry──▶ Metrics + Prometheus exporter
      │ export_block_table
      ▼
Contiguous Device Block Tables
      │
      ▼                                   ▲ fixed-size paged blocks
Paged-Attention CUDA Kernels ◀──────── Physical GPU KV Arena
      │                     (direct FP16 / INT4 / INT2 read)
      ▼
Attention Output Tensor
```"""


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    text = (root / "README.md").read_text(encoding="utf-8")

    # 1. GitHub header div -> plain header
    m = re.search(r'\A<div align="center">.*?</div>\s*\n---\n', text, re.S)
    if m:
        text = PLAIN_HEADER + text[m.end():]

    # 2. mermaid -> ASCII
    text = re.sub(r"```mermaid\n.*?```", ASCII_DIAGRAM, text, count=1, flags=re.S)

    # 3. repo-relative links -> absolute GitHub URLs
    text = re.sub(
        r"\]\((?!https?://|mailto:|#)([^)]+)\)",
        rf"]({REPO}/\1)",
        text,
    )

    sys.stdout.write(text)


if __name__ == "__main__":
    main()
