#!/usr/bin/env python3
"""Thin wrapper so the final-eval CLI can be run without installing the package."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from authorship.cli import final_eval_main  # noqa: E402

if __name__ == "__main__":
    final_eval_main()
