#!/usr/bin/env python3
"""Compatibility launcher for :mod:`quantbench.train_baselines`."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "src"))

from quantbench.train_baselines import main


if __name__ == "__main__":
    main()
