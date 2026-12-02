"""Resolve E3 records in the organized layout or an older live pilot."""
from pathlib import Path


def e3_result_path(root, name):
    root = Path(root)
    locations = {
        "pilot_results.csv": ("records/pilot_results.csv", "pilot_results.csv"),
        "qat_inference_results.csv": (
            "records/qat_inference_results.csv", "qat_inference_review/pilot_results.csv",
        ),
        "pilot_protocol.json": ("protocols/pilot_protocol.json", "pilot_protocol.json"),
    }
    organized, legacy = locations[name]
    path = root / organized
    return path if path.is_file() else root / legacy
