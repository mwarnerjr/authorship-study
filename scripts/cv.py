#!/usr/bin/env python3
"""Thin wrapper so the validation-cycling CLI can be run without installing the package."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from authorship.cli import cv_main  # noqa: E402

if __name__ == "__main__":
    cv_main()
