"""Launch or resume the fixed E4 main PTQ experiment."""
from pathlib import Path
import os
import sys
import tempfile


def configure_windows_temporary_directories():
    """Use inherited ACLs inside the task's own temporary directory.

    Python 3.11's Windows mode-0700 directories exclude this managed execution
    token. Keep the workaround local to E4 temporary files; other paths retain
    their requested permissions.
    """
    if os.name != "nt":
        return
    temporary_root = Path(__file__).resolve().parent / "results/e4/runtime_tmp"
    temporary_root.mkdir(parents=True, exist_ok=True)
    original_mkdir = os.mkdir

    def mkdir(path, mode=0o777, *, dir_fd=None):
        if mode == 0o700 and Path(path).resolve().is_relative_to(temporary_root):
            mode = 0o777
        return original_mkdir(path, mode, dir_fd=dir_fd)

    os.mkdir = mkdir
    tempfile.tempdir = str(temporary_root)
    os.environ["TEMP"] = str(temporary_root)
    os.environ["TMP"] = str(temporary_root)

sys.path.insert(0, str(Path(__file__).parent / "src"))
from quantbench.e4_ptq import main

if __name__ == "__main__":
    configure_windows_temporary_directories()
    main()
