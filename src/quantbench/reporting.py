"""Compatibility-gate logging and environment reports."""
import csv
import json
import os
import platform
import subprocess
import sys
import traceback


class Logger:
    def __init__(self, out_dir):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.rows, self.failures = [], []

    def row(self, model, stage, status, **metrics):
        row = {"model": model, "stage": stage, "status": status}
        row.update(metrics)
        self.rows.append(row)
        extra = " ".join(
            f"{key}={value}" for key, value in metrics.items() if key != "note"
        )
        print(
            f"[{status:<8}] {model:<20} {stage:<24} "
            f"{extra} {metrics.get('note', '')}"
        )

    def fail(self, model, stage, error):
        traceback_tail = traceback.format_exc().strip().splitlines()
        self.failures.append({
            "model": model,
            "stage": stage,
            "error_type": type(error).__name__,
            "message": str(error)[:400].replace("\n", " "),
            "traceback_tail": " | ".join(traceback_tail[-4:])[:800],
        })
        self.row(
            model, stage, "FAIL",
            note=f"{type(error).__name__}: {str(error)[:120]}",
        )

    def save(self, environment):
        def write_csv(path, rows):
            if not rows:
                open(path, "w").close()
                return
            fieldnames = []
            for row in rows:
                for key in row:
                    if key not in fieldnames:
                        fieldnames.append(key)
            with open(path, "w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

        write_csv(os.path.join(self.out_dir, "compat_results.csv"), self.rows)
        write_csv(os.path.join(self.out_dir, "failure_log.csv"), self.failures)
        with open(os.path.join(self.out_dir, "env_report.json"), "w") as file:
            json.dump(environment, file, indent=2)
        self._summary()

    def _summary(self):
        models, stages = [], []
        for row in self.rows:
            if row["model"] not in models:
                models.append(row["model"])
            if row["stage"] not in stages:
                stages.append(row["stage"])
        lines = [
            "# E1 compatibility gate summary",
            "",
            "| model | " + " | ".join(stages) + " |",
            "|---|" + "---|" * len(stages),
        ]
        for model in models:
            cells = []
            for stage in stages:
                statuses = [
                    row["status"] for row in self.rows
                    if row["model"] == model and row["stage"] == stage
                ]
                cells.append(statuses[-1] if statuses else "-")
            lines.append(f"| {model} | " + " | ".join(cells) + " |")
        lines.extend([
            "",
            "Status meanings: PASS, DEGRADED (runs but a check was below its heuristic threshold),",
            "FAIL (exception, see failure_log.csv), SKIPPED (a prerequisite stage failed or the backend is unavailable).",
        ])
        with open(os.path.join(self.out_dir, "summary.md"), "w") as file:
            file.write("\n".join(lines) + "\n")


def environment_report():
    environment = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
    }
    for package in ("numpy", "torch", "torchvision", "torchao", "onnx", "onnxruntime"):
        try:
            module = __import__(package)
            environment[package] = getattr(module, "__version__", "unknown")
        except Exception as error:
            environment[package] = f"not importable ({type(error).__name__})"

    flags = None
    flags_source = "unavailable"
    try:
        if platform.system() == "Linux":
            flags = open("/proc/cpuinfo").read()
            flags_source = "/proc/cpuinfo"
            models = [
                line.split(":", 1)[1].strip()
                for line in flags.splitlines() if line.startswith("model name")
            ]
            environment["cpu_model"] = models[0] if models else "unknown"
        elif platform.system() == "Darwin":
            flags = subprocess.getoutput("sysctl -a | grep machdep.cpu")
            flags_source = "sysctl"
        elif platform.system() == "Windows":
            import torch

            flags = torch.backends.cpu.get_cpu_capability().upper()
            flags_source = "torch.backends.cpu.get_cpu_capability"
        else:
            environment["cpu_model"] = platform.processor()
    except Exception:
        pass
    environment["cpu_flags_source"] = flags_source
    if flags_source == "torch.backends.cpu.get_cpu_capability":
        environment["cpu_flags"] = {
            "avx2": "AVX2" in flags or "AVX512" in flags,
            "avx512f": True if "AVX512" in flags else None,
            "avx512_vnni": None,
            "avx_vnni": None,
            "amx_int8": None,
            "asimddp": None,
        }
    else:
        environment["cpu_flags"] = {
            flag: (flag in flags) if flags is not None else None
            for flag in (
                "avx2", "avx512f", "avx512_vnni",
                "avx_vnni", "amx_int8", "asimddp",
            )
        }

    try:
        import importlib

        importlib.import_module("torch.ao.quantization.quantize_fx")
        environment["torch_ao_fx_available"] = True
    except Exception as error:
        environment["torch_ao_fx_available"] = (
            f"False ({type(error).__name__})"
        )
    try:
        import torch

        environment["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            environment["gpu"] = torch.cuda.get_device_name(0)
            environment["gpu_vram_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1e9, 1
            )
    except Exception:
        pass
    return environment
