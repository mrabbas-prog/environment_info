"""Prepare, inspect, or launch the frozen E6 QAT budget study."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from quantbench.e6_qat import main


if __name__ == "__main__":
    main()
