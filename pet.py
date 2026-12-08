#!/usr/bin/env python3
"""
pet.py — Entrypoint for Cozmo's autonomous cat-pet brain.

Usage:
    python3 pet.py
    uv run pet.py --provider strata
    python3 pet.py --duration-mins 30 --use-computer-speaker
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from cozmo_mcp.cli.pet import main  # noqa: E402


if __name__ == "__main__":
    sys.exit(main())
