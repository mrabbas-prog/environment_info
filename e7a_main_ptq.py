"""Prepare, inspect, launch, or resume E7a calibration-size/granularity PTQ."""
from pathlib import Path
import os
import sys
import tempfile

root = Path(__file__).resolve().parent
temp_root = root / "results/e7a/runtime_tmp"
if os.name == "nt":
    temp_root.mkdir(parents=True, exist_ok=True)
    original_mkdir = os.mkdir
    def mkdir(path, mode=0o777, *, dir_fd=None):
        if mode == 0o700 and Path(path).resolve().is_relative_to(temp_root):
            mode = 0o777
        return original_mkdir(path, mode, dir_fd=dir_fd)
    os.mkdir = mkdir
    tempfile.tempdir = str(temp_root)
    os.environ["TEMP"] = str(temp_root)
    os.environ["TMP"] = str(temp_root)

sys.path.insert(0, str(root / "src"))
from quantbench.e7a_ptq import main

if __name__ == "__main__":
    main()
