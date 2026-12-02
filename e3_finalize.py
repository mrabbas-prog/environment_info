"""Audit and freeze E3; use --verify to check the frozen manifest."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "src"))
from quantbench.e3_review import main

if __name__ == "__main__":
    main()
