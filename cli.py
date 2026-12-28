#!/usr/bin/env python3
"""
Top-level CLI shim delegating to the v3 PyTorch package (`lineament_learning.cli`).
"""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lineament_learning.cli import main

if __name__ == "__main__":
    sys.exit(main())
