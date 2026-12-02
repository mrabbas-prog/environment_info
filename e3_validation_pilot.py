#!/usr/bin/env python3
"""Compatibility launcher for :mod:`quantbench.e3_pilot`."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "src"))

from quantbench.e3_pilot import main


if __name__ == "__main__":
    main()
