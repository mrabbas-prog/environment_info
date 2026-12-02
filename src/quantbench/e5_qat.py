"""Run E5's frozen QAT and matched continued-FP32 control grid."""
import argparse
import contextlib
import csv
import ctypes
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import uuid

# Apply the E4-local Windows temp-directory workaround before importing ORT,
# PyTorch, or the E3 modules that use tempfile.
def _configure_windows_temp():
    if os.name != "nt":
        return
    import tempfile
    root = Path(__file__).resolve().parents[2] / "results/e5/runtime_tmp"
    root.mkdir(parents=True, exist_ok=True)
    original_mkdir = os.mkdir

    def mkdir(path, mode=0o777, *, dir_fd=None):
        if mode == 0o700 and Path(path).resolve().is_relative_to(root):
            mode = 0o777
        return original_mkdir(path, mode, dir_fd=dir_fd)

    os.mkdir = mkdir
    tempfile.tempdir = str(root)
    os.environ["TEMP"] = str(root)
    os.environ["TMP"] = str(root)


_configure_windows_temp()

import numpy as np

from .data import DATASET_NAMES, NUM_CLASSES
from .e3_pilot import (
    GIB, _WindowsMemoryLimitedJob, _available_physical_memory_bytes,
    _atomic_json, _read_json, _sha256_file, _verify_worker_job,
)
from .e3_review import verify_manifest as verify_e3_manifest
from .evaluation import macro_f1_from_logits
from .models import MODEL_NAMES

SUCCESS = ("PASS", "DEGRADED", "CONTROL")
SEEDS = (42, 123, 2026)
ARCH_LABELS = {
    "resnet18": "ResNet-18", "mobilenet_v2": "MobileNetV2",
    "shufflenet_v2_x1_0": "ShuffleNetV2", "efficientnet_b0": "EfficientNet-B0",
}


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5))).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def record(path):
    path = Path(path)
    return {"path": str(path), "sha256": _sha256_file(path)}


def verify_files(records):
    for item in records:
        path = Path(item["path"])
        if not path.is_file() or _sha256_file(path) != item["sha256"]:
            raise RuntimeError(f"E5 input/output changed or is missing: {path}")


def _set_below_normal_priority():
    if os.name != "nt":
        raise OSError("E5 execution requires Windows Job Objects.")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.SetPriorityClass.restype = ctypes.c_int
    if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000):
        raise ctypes.WinError(ctypes.get_last_error())


def pair_grid():
    return [dict(dataset=d, architecture=m, seed=s)
            for d in DATASET_NAMES for m in MODEL_NAMES for s in SEEDS]


def run_grid():
    rows = []
    for pair in pair_grid():
        pair_id = f"{pair['dataset']}-{pair['architecture']}-s{pair['seed']}"
        for condition in ("control", "qat"):
            rows.append({**pair, "condition": condition,
                         "pair_id": pair_id,
                         "run_id": f"E5-{condition}-{pair_id}"})
    return rows


def prepare_protocol(args):
    e3 = Path(args.e3_dir)
    e4 = Path(args.e4_dir)
    verify_e3_manifest(e3)
    e4_manifest_path = e4 / "completion_manifest.json"
    if not e4_manifest_path.is_file():
        raise RuntimeError("E5 requires verified, completed E4 outputs.")
    e4_manifest = _read_json(e4_manifest_path)
    if e4_manifest.get("status") != "complete":
        raise RuntimeError("E5 requires E4 status=complete.")
    verify_files(e4_manifest["files"])
    if len(list(csv.DictReader((e4 / "records/e4_summary.csv").open(encoding="utf-8")))) != 24:
        raise RuntimeError("E5 requires all 24 E4 result records.")

    settings = _read_json(e3 / "selected_settings.json")
    if not settings.get("frozen_for_e4_e5"):
        raise RuntimeError("E3 settings are not frozen for E5.")
    qat = settings["qat"]
    expected_qat = {
        "learning_rate": 0.0001, "epochs": 1, "batch_size": 16,
        "optimizer": "SGD", "momentum": 0.9, "weight_decay": 0.0001,
        "scheduler": "constant", "activation_type": "u8",
        "weight_type": "s8", "weight_granularity": "per-channel",
        "reduce_range": False,
    }
    if any(qat.get(k) != v for k, v in expected_qat.items()):
        raise RuntimeError("E3 QAT settings differ from the E5 preregistered values.")
    software = {"python": platform.python_version(), **{
        name: importlib.metadata.version(name)
        for name in ("torch", "torchvision", "numpy", "onnx", "onnxruntime")}}
    if software != settings["software"]:
        raise RuntimeError("Use the E3-pinned quantenv environment for E5.")

    inputs = [record(e3 / name) for name in (
        "selected_settings.json", "completion_manifest.json", "audits/data_manifest.json")]
    inputs += [record(e4 / name) for name in (
        "completion_manifest.json", "protocol.json", "records/e4_summary.csv")]
    source_root = Path(__file__).parent
    source_names = (
        "e5_qat.py", "e3_pilot.py", "e3_review.py", "models.py", "training.py",
        "baseline_data.py", "evaluation.py", "data.py", "onnx_utils.py",
    )
    inputs += [record(source_root / name) for name in source_names]
    inputs += [record(Path(__file__).resolve().parents[2] / "e5_main_qat.py")]

    grid = run_grid()
    for spec in grid:
        e2 = Path(args.e2_dir) / spec["dataset"] / spec["architecture"] / f"seed_{spec['seed']}"
        summary = _read_json(e2 / "run_summary.json")
        required = {"experiment": "E2", "dataset": spec["dataset"],
                    "architecture": spec["architecture"], "seed": spec["seed"],
                    "resolution": 224, "split_seed": 42, "train_examples": 45000,
                    "validation_examples": 5000, "test_examples": 10000,
                    "epochs": 10}
        if any(summary.get(k) != v for k, v in required.items()):
            raise RuntimeError(f"E2 checkpoint does not match E5: {e2}")
        if summary.get("profile", "pretrained224") != "pretrained224":
            raise RuntimeError(f"E5 requires pretrained 224-pixel E2 checkpoints: {e2}")
        spec["checkpoint"] = record(e2 / "best_fp32.pt")
        spec["e2_summary"] = record(e2 / "run_summary.json")

    data_root = Path(args.data_root)
    data_names = ([f"cifar-10-batches-py/data_batch_{i}" for i in range(1, 6)]
                  + ["cifar-10-batches-py/test_batch", "cifar-100-python/train",
                     "cifar-100-python/test"])
    data_files = [record(data_root / name) for name in data_names]
    config = {
        "qat": {k: qat[k] for k in expected_qat},
        "qat_export": "E3 make_qat_inference_model reference conversion; learned per-channel S8 QDQ; BN folded; stochastic depth disabled for inference",
        "control": "One extra FP32 epoch from the exact matching E2 best-validation checkpoint; same split, seed, batch, SGD schedule and deterministic paired augmentation/order as QAT.",
        "resolution": 224, "split_seed": 42, "epochs_e2": 10,
        "validation_examples": 5000, "test_examples": 10000,
        "validation_max_accuracy_loss_pp": settings["thresholds"]["max_accuracy_loss_pp"],
        "minimum_quantized_kernel_coverage": settings["thresholds"]["min_ort_quantized_kernel_coverage"],
        "evaluation_batch_size": settings["runtime"]["validation_batch_size"],
        "opset": settings["runtime"]["opset"],
        "runtime": "ONNX Runtime CPUExecutionProvider",
        "test_policy": "Run only after the one-epoch checkpoint is selected on validation. Never select or tune on test metrics.",
        "paired_prediction_policy": "Save logits, labels and original example IDs; pair QAT and continued-FP32 logits on identical examples.",
        "augmentation": "Random horizontal flip, deterministic per source example and shared between paired QAT/control runs; otherwise E2 ImageNet resize/normalization pipeline.",
    }
    scientific = {"experiment": "E5", "config": config, "runs": grid,
                  "software": software, "inputs": inputs, "data_files": data_files}
    protocol = {**scientific, "signature": digest(scientific), "registered_at": now(),
                "source_e3_dir": str(e3), "source_e4_dir": str(e4),
                "data_root": str(data_root),
                "execution": {"device": "cuda", "workers": 1,
                              "worker_cap_gib": args.max_worker_memory_gb,
                              "system_reserve_gib": args.min_free_memory_gb,
                              "minimum_free_memory_before_start_gib": args.max_worker_memory_gb + args.min_free_memory_gb,
                              "process_priority": "below normal",
                              "reason": "Match E3's QAT safeguards: 5 GiB worker cap, at least 10 GiB free before start, at least 5 GiB free while running, one below-normal-priority worker."},
                "counts": {"pairs": 24, "qat_runs": 24,
                           "continued_fp32_controls": 24, "total_runs": 48},
                "outcomes": {"qat": "PASS if validation accuracy loss is within the frozen E3 threshold and optimized quantized-kernel coverage meets the frozen E3 minimum; otherwise DEGRADED. Runtime/training errors are FAIL.",
                             "control": "CONTROL when training, validation, export and final test evaluation complete; otherwise FAIL."}}
    root = Path(args.out_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "protocol.json"
    if path.is_file():
        existing = _read_json(path)
        if existing["signature"] != protocol["signature"]:
            raise RuntimeError("Existing E5 protocol differs; preserving its outputs.")
        return existing
    if any(root.glob("runs/*/result.json")):
        raise RuntimeError("E5 results exist without their registered protocol.")
    _atomic_json(path, protocol)
    _atomic_json(root / "state.json", {"status": "prepared", "training_started": False,
                                       "planned_runs": 48, "updated_at": now()})
    (root / "README.md").write_text(
        "# E5 QAT and continued-FP32 control\n\n"
        "Protocol prepared; no E5 training has started.\n\n"
        "Run `python e5_main_qat.py --status` to inspect state. Run `python e5_main_qat.py` only after reviewing protocol.json and ensuring the memory gate is met.\n",
        encoding="utf-8")
    return protocol


def _seed(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _atomic_torch_save(payload, path):
    import torch
    path = Path(path); temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _state(directory, phase, **details):
    _atomic_json(directory / "state.json", {"phase": phase, "updated_at": now(), **details})


class _PairedTrainSubset:
    """Dataset with deterministic per-example flips shared across paired runs."""
    def __init__(self, base, indices, seed):
        self.base, self.indices, self.seed = base, np.asarray(indices), int(seed)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        from PIL import Image
        from torchvision.transforms import ToTensor
        import hashlib as _hashlib
        source_index = int(self.indices[item])
        raw = self.base.data[source_index]
        key = f"{self.seed}:{source_index}:e5-flip".encode()
        flip = _hashlib.sha256(key).digest()[0] < 128
        if flip:
            raw = raw[:, ::-1].copy()
        return ToTensor()(Image.fromarray(raw)), int(self.base.targets[source_index])


def _inference_logits(model_path, images, batch_size):
    from .onnx_utils import ort_session
    from .e3_pilot import _prep_batches
    session = ort_session(str(model_path), low_memory=True)
    input_name = session.get_inputs()[0].name
    outputs=[]
    for batch in _prep_batches(images, batch_size=batch_size):
        logits=session.run(None, {input_name: batch})[0]
        if logits.ndim != 2 or not np.isfinite(logits).all():
            raise RuntimeError("E5 ONNX inference produced invalid logits.")
        outputs.append(logits.astype(np.float32, copy=False))
    return np.concatenate(outputs, axis=0)


def _save_predictions(path, logits, labels, ids):
    temporary=Path(path).with_suffix(".npz.tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(file, logits=logits, labels=np.asarray(labels, dtype=np.int64),
                            example_ids=np.asarray(ids, dtype=np.int64))
    os.replace(temporary, path)


def _metrics(logits, labels):
    return {"accuracy": float((logits.argmax(1)==labels).mean()),
            "macro_f1": macro_f1_from_logits(logits, labels, int(labels.max())+1)}


def worker_run(args, protocol, spec):
    import torch
    from torch.utils.data import DataLoader
    from torchvision import datasets
    from .baseline_data import stratified_split
    from .data import IMAGENET_MEAN, IMAGENET_STD
    from .e3_pilot import _prep_batches
    from .evaluation import torch_logits
    from .models import build_model, make_qat_model
    from .onnx_utils import export_onnx, ort_quantized_kernels, qdq_coverage
    config=protocol["config"]; root=Path(args.out_dir)
    directory=root/"runs"/spec["run_id"]
    directory.mkdir(parents=True, exist_ok=True)
    sig=digest({"protocol":protocol["signature"],"run":spec["run_id"]})
    _state(directory,"verify_inputs")
    verify_files(protocol["inputs"]+protocol["data_files"]+[spec["checkpoint"],spec["e2_summary"]])
    if not torch.cuda.is_available():
        raise RuntimeError("E5 is preregistered for CUDA training; refusing CPU substitution.")
    device=torch.device("cuda")
    summary=_read_json(spec["e2_summary"]["path"])
    checkpoint=torch.load(spec["checkpoint"]["path"],map_location="cpu",weights_only=True)
    if (checkpoint.get("model")!=spec["architecture"] or checkpoint.get("dataset")!=spec["dataset"]
        or checkpoint.get("seed")!=spec["seed"] or checkpoint.get("epoch")!=summary["best_epoch"]):
        raise RuntimeError("E2 checkpoint metadata differs from its registered summary.")
    data_type=datasets.CIFAR10 if spec["dataset"]=="cifar10" else datasets.CIFAR100
    train_base=data_type(protocol["data_root"],train=True,download=False)
    classes=NUM_CLASSES[spec["dataset"]]
    train_indices,val_indices=stratified_split(train_base.targets,classes,5000//classes,42)
    manifest=_read_json(Path(protocol["source_e3_dir"])/"audits/data_manifest.json")["datasets"][spec["dataset"]]
    if hashlib.sha256(train_indices.astype("<i8").tobytes()).hexdigest()!=manifest["training_indices_sha256"]:
        raise RuntimeError("E5 train/validation split differs from E2/E3.")
    val_images=np.ascontiguousarray(train_base.data[val_indices])
    val_labels=np.asarray(train_base.targets,dtype=np.int64)[val_indices]
    train_ds=_PairedTrainSubset(train_base,train_indices,spec["seed"])
    sampler_generator=torch.Generator().manual_seed(spec["seed"])
    loader=DataLoader(train_ds,batch_size=config["qat"]["batch_size"],shuffle=True,
                      generator=sampler_generator,num_workers=0,pin_memory=True)

    artifact=directory/("qat_int8.onnx" if spec["condition"]=="qat" else "continued_fp32.onnx")
    candidate=directory/"candidate_checkpoint.pt"
    selected=directory/("qat_checkpoint.pt" if spec["condition"]=="qat" else "control_checkpoint.pt")
    if selected.is_file():
        saved=torch.load(selected,map_location="cpu",weights_only=True)
        if saved.get("signature")!=sig: raise RuntimeError("Saved E5 checkpoint has another protocol signature.")
        state_dict=saved["state_dict"]
        training=saved["training"]
    elif candidate.is_file():
        saved=torch.load(candidate,map_location="cpu",weights_only=True)
        if saved.get("signature")!=sig: raise RuntimeError("Saved E5 candidate has another protocol signature.")
        state_dict=saved["state_dict"]
        training=saved["training"]
    else:
        _seed(spec["seed"])
        model=build_model(spec["architecture"],classes,pretrained=False)
        model.load_state_dict(checkpoint["state_dict"],strict=True)
        if spec["condition"]=="qat":
            model=make_qat_model(model,config["resolution"])
        model=model.to(device)
        # Reseed after QAT graph preparation so paired optimizer-side stochastic
        # operations begin from the same seed as the FP32 control.
        _seed(spec["seed"])
        optimizer=torch.optim.SGD(model.parameters(),lr=config["qat"]["learning_rate"],
                                  momentum=config["qat"]["momentum"],
                                  weight_decay=config["qat"]["weight_decay"])
        from .training import train_epoch
        _state(directory,"training",completed_epochs=0,total_epochs=1)
        started=time.perf_counter()
        train_metrics=train_epoch(model,loader,optimizer,device,config["resolution"],
                                  mean=IMAGENET_MEAN,std=IMAGENET_STD)
        training={"training_time_sec":time.perf_counter()-started,
                  "train_loss":train_metrics["loss"],"train_accuracy":train_metrics["accuracy"],
                  "epochs":1,"device":"cuda"}
        if spec["condition"]=="qat":
            model.apply(torch.ao.quantization.disable_observer)
        state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()}
        _atomic_torch_save({"signature":sig,"state_dict":state_dict,"training":training},candidate)
        del model,optimizer; torch.cuda.empty_cache()

    if not artifact.is_file():
        _state(directory,"export")
        _seed(spec["seed"])
        model=build_model(spec["architecture"],classes,pretrained=False)
        model.load_state_dict(checkpoint["state_dict"],strict=True)
        if spec["condition"]=="qat":
            model=make_qat_model(model,config["resolution"])
            saved_state=torch.load(candidate if candidate.is_file() else selected,
                                   map_location="cpu",weights_only=True)
            model.load_state_dict(saved_state["state_dict"],strict=True)
            model.apply(torch.ao.quantization.disable_observer)
            from .models import make_qat_inference_model, prepare_qat_eval_model
            eval_model=prepare_qat_eval_model(model)
            fake_logits=torch_logits(eval_model,np.ascontiguousarray(val_images.transpose(0,3,1,2)),
                                     config["resolution"],torch.device("cpu"),
                                     batch_size=config["evaluation_batch_size"])
            del eval_model
            model=make_qat_inference_model(model)
        else:
            saved_state=torch.load(candidate if candidate.is_file() else selected,
                                   map_location="cpu",weights_only=True)
            model.load_state_dict(saved_state["state_dict"],strict=True)
        export_onnx(model,str(artifact),config["resolution"],config["opset"])
        del model; torch.cuda.empty_cache()
    else:
        fake_logits=None

    _state(directory,"validation")
    val_logits=_inference_logits(artifact,val_images,config["evaluation_batch_size"])
    val_metrics=_metrics(val_logits,val_labels)
    val_metrics["examples"]=len(val_labels)
    val_metrics["predictions"]=str(directory/"validation_predictions.npz")
    _save_predictions(val_metrics["predictions"],val_logits,val_labels,val_indices)
    fake_metrics=None
    if spec["condition"]=="qat":
        # Reconstruct only if this is a resumed export with validation still pending.
        if fake_logits is None:
            _seed(spec["seed"])
            qmodel=make_qat_model(build_model(spec["architecture"],classes,pretrained=False),config["resolution"])
            qstate=torch.load(selected if selected.is_file() else candidate,map_location="cpu",weights_only=True)
            qmodel.load_state_dict(qstate["state_dict"],strict=True); qmodel.apply(torch.ao.quantization.disable_observer)
            from .models import prepare_qat_eval_model
            fake_model=prepare_qat_eval_model(qmodel)
            fake_logits=torch_logits(fake_model,np.ascontiguousarray(val_images.transpose(0,3,1,2)),
                                     config["resolution"],torch.device("cpu"),batch_size=config["evaluation_batch_size"])
            del qmodel,fake_model
        fake_metrics=_metrics(fake_logits,val_labels)
        val_metrics["fake_quant_accuracy"]=fake_metrics["accuracy"]
        val_metrics["fake_quant_to_onnx_accuracy_gap_pp"]=(fake_metrics["accuracy"]-val_metrics["accuracy"])*100
        val_metrics["fake_quant_onnx_prediction_agreement"]=float((fake_logits.argmax(1)==val_logits.argmax(1)).mean())
        del fake_logits
    if spec["condition"]=="qat":
        q,f=ort_quantized_kernels(str(artifact),str(directory),low_memory=True)
        total,qdq=qdq_coverage(str(artifact)); coverage=q/(q+f) if q+f else None
        val_loss=max(0.,100*(summary["best_val_accuracy"]-val_metrics["accuracy"]))
        status=("PASS" if val_loss<=config["validation_max_accuracy_loss_pp"]+1e-9
                and coverage is not None and coverage+1e-12>=config["minimum_quantized_kernel_coverage"]
                else "DEGRADED")
        conversion={"quantized_kernels":q,"fp32_kernels":f,"kernel_coverage":coverage,
                    "qdq_nodes":total,"qdq_quantized_nodes":qdq,"qdq_coverage":qdq/total if total else None}
    else:
        status="CONTROL"; val_loss=max(0.,100*(summary["best_val_accuracy"]-val_metrics["accuracy"]))
        conversion={"quantized_kernels":0,"fp32_kernels":None,"kernel_coverage":None,
                    "qdq_nodes":None,"qdq_quantized_nodes":None,"qdq_coverage":None}
    if not selected.is_file():
        os.replace(candidate,selected)

    # The official test set is loaded only after the one-epoch checkpoint has
    # been selected using validation and its deployed ONNX artifact is fixed.
    _state(directory,"load_final_test",validation_status=status)
    test_set=data_type(protocol["data_root"],train=False,download=False)
    if len(test_set)!=10000: raise RuntimeError("Expected 10,000 official test examples.")
    test_images=np.ascontiguousarray(test_set.data)
    test_labels=np.asarray(test_set.targets,dtype=np.int64)
    _state(directory,"test",completed_examples=0,total_examples=len(test_labels))
    test_logits=_inference_logits(artifact,test_images,config["evaluation_batch_size"])
    test_metrics=_metrics(test_logits,test_labels); test_metrics["examples"]=len(test_labels)
    test_path=directory/"test_predictions.npz"
    _save_predictions(test_path,test_logits,test_labels,np.arange(len(test_labels)))
    val_control_delta=None; test_control_delta=None
    paired_outputs=[]
    if spec["condition"]=="qat":
        control_dir=root/"runs"/f"E5-control-{spec['pair_id']}"
        for name,ids,labels,logits,metrics in (
            ("validation",val_indices,val_labels,val_logits,val_metrics),
            ("test",np.arange(len(test_labels)),test_labels,test_logits,test_metrics)):
            cp=control_dir/f"{name}_predictions.npz"
            if not cp.is_file(): raise RuntimeError(f"Matched control predictions missing: {cp}")
            with np.load(cp) as control:
                if not np.array_equal(control["example_ids"],ids) or not np.array_equal(control["labels"],labels):
                    raise RuntimeError("QAT and control example ordering/labels differ.")
                control_logits=control["logits"]
            pair_path=directory/f"paired_{name}_predictions.npz"
            temp=pair_path.with_suffix(".npz.tmp")
            with temp.open("wb") as file:
                np.savez_compressed(file,qat_logits=logits,control_logits=control_logits,
                                    labels=labels,example_ids=ids)
            os.replace(temp,pair_path); paired_outputs.append(record(pair_path))
            metrics["continued_fp32_control_accuracy"]=float((control_logits.argmax(1)==labels).mean())
            metrics["qat_vs_control_delta_pp"]=(metrics["accuracy"]-metrics["continued_fp32_control_accuracy"])*100
            if name=="validation": val_control_delta=metrics["qat_vs_control_delta_pp"]
            else: test_control_delta=metrics["qat_vs_control_delta_pp"]
    del train_base,test_set,loader,val_images,test_images
    outputs=[record(artifact),record(selected),record(directory/"validation_predictions.npz"),
             record(test_path),*paired_outputs]
    result={"experiment":"E5","run_id":spec["run_id"],"pair_id":spec["pair_id"],
            "condition":spec["condition"],"dataset":spec["dataset"],
            "architecture":spec["architecture"],"seed":spec["seed"],
            "signature":sig,"status":status,"completed_at":now(),
            "checkpoint":spec["checkpoint"],"training":training,
            "validation":val_metrics,"test":test_metrics,"conversion":conversion,
            "e2_validation_accuracy":summary["best_val_accuracy"],
            "e2_test_accuracy":summary["test_accuracy"],
            "validation_accuracy_loss_pp":val_loss,
            "test_accuracy_delta_vs_e2_pp":100*(test_metrics["accuracy"]-summary["test_accuracy"]),
            "qat_vs_control_validation_delta_pp":val_control_delta,
            "qat_vs_control_test_delta_pp":test_control_delta,
            "artifact":record(artifact),"outputs":outputs}
    result["content_sha256"]=digest({k:v for k,v in result.items() if k!="content_sha256"})
    _atomic_json(directory/"result.json",result)
    _state(directory,"complete",status=status)
    print(f"[{status}] {spec['run_id']} test_acc={test_metrics['accuracy']:.4f}",flush=True)
    return result


def read_result(root,spec,protocol,verify=True):
    path=root/"runs"/spec["run_id"]/"result.json"
    if not path.is_file(): return None
    result=_read_json(path)
    if result.get("content_sha256")!=digest({k:v for k,v in result.items() if k!="content_sha256"}):
        raise RuntimeError(f"E5 result checksum mismatch: {path}")
    if result.get("signature")!=digest({"protocol":protocol["signature"],"run":spec["run_id"]}):
        raise RuntimeError(f"E5 result protocol mismatch: {path}")
    if result.get("status") not in (*SUCCESS,"FAIL"):
        raise RuntimeError(f"Invalid E5 result status: {path}")
    if verify and result["status"] in SUCCESS: verify_files(result["outputs"])
    return result


def write_reports(root,protocol):
    results=[read_result(root,s,protocol,verify=False) for s in protocol["runs"]]
    results=[r for r in results if r]
    fields=("run_id","pair_id","condition","dataset","architecture","seed","status",
            "validation_accuracy","validation_macro_f1","validation_accuracy_loss_pp",
            "fake_quant_accuracy","fake_quant_to_onnx_accuracy_gap_pp",
            "continued_fp32_control_accuracy","qat_vs_control_delta_pp",
            "e2_test_accuracy","test_accuracy","test_macro_f1","test_accuracy_delta_vs_e2_pp",
            "qat_vs_control_validation_delta_pp","qat_vs_control_test_delta_pp",
            "quantized_kernels","fp32_kernels","kernel_coverage","qdq_coverage",
            "training_time_sec","artifact_path","note")
    dest=root/"records/e5_summary.csv"; dest.parent.mkdir(parents=True,exist_ok=True)
    temp=dest.with_suffix(".csv.tmp")
    with temp.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for r in results:
            v,t,c=r.get("validation",{}),r.get("test",{}),r.get("conversion",{})
            writer.writerow({"run_id":r["run_id"],"pair_id":r["pair_id"],"condition":r["condition"],
                "dataset":r["dataset"],"architecture":r["architecture"],"seed":r["seed"],"status":r["status"],
                "validation_accuracy":v.get("accuracy"),"validation_macro_f1":v.get("macro_f1"),
                "validation_accuracy_loss_pp":r.get("validation_accuracy_loss_pp"),
                "fake_quant_accuracy":v.get("fake_quant_accuracy"),
                "fake_quant_to_onnx_accuracy_gap_pp":v.get("fake_quant_to_onnx_accuracy_gap_pp"),
                "continued_fp32_control_accuracy":t.get("continued_fp32_control_accuracy"),
                "qat_vs_control_delta_pp":t.get("qat_vs_control_delta_pp"),
                "e2_test_accuracy":r.get("e2_test_accuracy"),"test_accuracy":t.get("accuracy"),
                "test_macro_f1":t.get("macro_f1"),"test_accuracy_delta_vs_e2_pp":r.get("test_accuracy_delta_vs_e2_pp"),
                "qat_vs_control_validation_delta_pp":r.get("qat_vs_control_validation_delta_pp"),
                "qat_vs_control_test_delta_pp":r.get("qat_vs_control_test_delta_pp"),
                "quantized_kernels":c.get("quantized_kernels"),"fp32_kernels":c.get("fp32_kernels"),
                "kernel_coverage":c.get("kernel_coverage"),"qdq_coverage":c.get("qdq_coverage"),
                "training_time_sec":r.get("training",{}).get("training_time_sec"),
                "artifact_path":r.get("artifact",{}).get("path"),"note":r.get("error","")})
    os.replace(temp,dest)
    counts={s:sum(r["status"]==s for r in results) for s in ("PASS","DEGRADED","CONTROL","FAIL")}
    (root/"summary.md").write_text("\n".join([
        "# E5 QAT and continued-FP32 control", "",
        f"Completed runs: {len(results)}/48. Counts: {counts}.", "",
        "Frozen settings: one QAT epoch, LR 0.0001, batch 16, SGD momentum 0.9, weight decay 0.0001, constant schedule.", "",
        "The QAT result is the converted E3 reference-inference ONNX artifact. Continued-FP32 controls use the same paired E2 checkpoint and training recipe.", "",
        "All gates use validation results. Official test metrics are reported only after checkpoint selection. Paired validation/test logits, labels, and original IDs are retained for E10.", "",
        "Detailed results: records/e5_summary.csv.",""]),encoding="utf-8")
    return counts


def _controller_state(root,protocol,status,**details):
    counts=write_reports(root,protocol)
    _atomic_json(root/"state.json",{"status":status,"updated_at":now(),
        "controller_pid":os.getpid(),"planned_runs":48,
        "completed_runs":sum(counts.values()),"counts":counts,**details})


@contextlib.contextmanager
def _lock(root):
    import msvcrt
    with (root/"controller.lock").open("a+b") as f:
        if f.tell()==0: f.write(b"0"); f.flush()
        f.seek(0)
        try: msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as e: raise RuntimeError("An E5 controller already owns this output directory.") from e
        try: yield
        finally: f.seek(0); msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def controller(args,protocol):
    if os.name!="nt": raise OSError("E5 requires Windows Job Objects for a hard worker memory cap.")
    _set_below_normal_priority()
    root=Path(args.out_dir)
    with _lock(root):
        manifest=root/"completion_manifest.json"
        if manifest.is_file():
            saved=_read_json(manifest)
            if saved["signature"]!=protocol["signature"]: raise RuntimeError("E5 completion manifest protocol mismatch.")
            verify_files(saved["files"])
            if saved.get("status")=="complete" or not args.retry_failed:
                print("E5 is complete; frozen outputs verified.",flush=True); return
            history=root/"history"; history.mkdir(exist_ok=True)
            manifest.replace(history/f"completion_manifest_{time.time_ns()}.json")
        _controller_state(root,protocol,"running",active_run_id=None)
        for spec in protocol["runs"]:
            existing=read_result(root,spec,protocol)
            if existing and (existing["status"]!="FAIL" or not args.retry_failed):
                print(f"[REUSE {existing['status']}] {spec['run_id']}",flush=True); continue
            if spec["condition"]=="qat":
                control=next(s for s in protocol["runs"] if s["pair_id"]==spec["pair_id"] and s["condition"]=="control")
                control_result=read_result(root,control,protocol)
                if not control_result or control_result["status"]!="CONTROL":
                    failure={"experiment":"E5","run_id":spec["run_id"],"pair_id":spec["pair_id"],
                        "condition":"qat","dataset":spec["dataset"],"architecture":spec["architecture"],
                        "seed":spec["seed"],"signature":digest({"protocol":protocol["signature"],"run":spec["run_id"]}),
                        "status":"FAIL","completed_at":now(),"error":"Matched continued-FP32 control did not complete."}
                    failure["content_sha256"]=digest(failure); _atomic_json(root/"runs"/spec["run_id"]/"result.json",failure)
                    continue
            cap=int(args.max_worker_memory_gb*GIB); reserve=int(args.min_free_memory_gb*GIB)
            available=_available_physical_memory_bytes()
            while available<cap+reserve:
                _controller_state(root,protocol,"waiting_for_memory",active_run_id=spec["run_id"],
                                  available_memory_bytes=available,required_memory_bytes=cap+reserve)
                print(f"[WAIT MEMORY] {spec['run_id']}: {available/GIB:.2f} GiB free; need {(cap+reserve)/GIB:.2f}",flush=True)
                time.sleep(10); available=_available_physical_memory_bytes()
            directory=root/"runs"/spec["run_id"]; directory.mkdir(parents=True,exist_ok=True)
            if existing:
                history=directory/"history"; history.mkdir(exist_ok=True)
                (directory/"result.json").replace(history/f"result_{time.time_ns()}.json")
            name=f"Local\\QuantbenchE5-{uuid.uuid4().hex}"
            command=[sys.executable,str(Path(__file__).resolve().parents[2]/"e5_main_qat.py"),
                     "--out-dir",str(root),"--worker-run-id",spec["run_id"],
                     "--worker-job-name",name,"--max-worker-memory-gb",str(args.max_worker_memory_gb),
                     "--min-free-memory-gb",str(args.min_free_memory_gb)]
            env=os.environ.copy(); temp_root=str(Path(__file__).resolve().parents[2]/"results/e5/runtime_tmp")
            env["TEMP"]=temp_root; env["TMP"]=temp_root
            memory_stop=False; print(f"[WORKER START] {spec['run_id']}",flush=True)
            with (directory/"worker.log").open("a",encoding="utf-8") as log:
                log.write(f"\nE5 attempt started {now()}\n"); log.flush()
                with _WindowsMemoryLimitedJob(cap,name) as job:
                    process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,
                        creationflags=_WindowsMemoryLimitedJob.CREATE_SUSPENDED|0x00004000)
                    job.assign_and_resume(process); last_phase=None
                    while True:
                        try: exit_code=process.wait(timeout=5); break
                        except subprocess.TimeoutExpired:
                            if _available_physical_memory_bytes()<reserve:
                                memory_stop=True; job.terminate(); exit_code=process.wait(); break
                            state_path=directory/"state.json"
                            try: progress=_read_json(state_path) if state_path.is_file() else {}
                            except (OSError,json.JSONDecodeError): progress={}
                            _controller_state(root,protocol,"running",active_run_id=spec["run_id"],
                                worker_pid=process.pid,worker_cap_bytes=cap,system_reserve_bytes=reserve,
                                progress=progress)
                            if progress.get("phase")!=last_phase:
                                print(f"[PHASE] {spec['run_id']} {progress.get('phase')}",flush=True)
                                last_phase=progress.get("phase")
                    peak=job.peak_process_memory_bytes()
            resource={"process_id":process.pid,"exit_code":exit_code,
                      "peak_process_memory_bytes":peak,"worker_cap_bytes":cap,
                      "system_reserve_bytes":reserve,"completed_at":now()}
            _atomic_json(directory/"resource_usage.json",resource)
            if memory_stop:
                _controller_state(root,protocol,"paused_memory_reserve",active_run_id=None,
                                  interrupted_run_id=spec["run_id"],resource_usage=resource); return
            result=read_result(root,spec,protocol)
            if result is None:
                tail=(directory/"worker.log").read_text(encoding="utf-8",errors="replace")[-1600:]
                result={"experiment":"E5","run_id":spec["run_id"],"pair_id":spec["pair_id"],
                    "condition":spec["condition"],"dataset":spec["dataset"],
                    "architecture":spec["architecture"],"seed":spec["seed"],
                    "signature":digest({"protocol":protocol["signature"],"run":spec["run_id"]}),
                    "status":"FAIL","completed_at":now(),
                    "error":f"Worker exit {exit_code} without a result. {tail}"}
                result["content_sha256"]=digest(result); _atomic_json(directory/"result.json",result)
            event={"run_id":spec["run_id"],"completed_at":now(),"outcome":result["status"],
                   "exit_code":exit_code,"error":result.get("error",""),**resource}
            with (root/"records/attempts.jsonl").open("a",encoding="utf-8") as f: f.write(json.dumps(event)+"\n")
            print(f"[WORKER EXIT] {spec['run_id']} {result['status']}; peak={peak/GIB:.2f} GiB",flush=True)
            _controller_state(root,protocol,"running",active_run_id=None)
        counts=write_reports(root,protocol)
        status="complete_with_failures" if counts["FAIL"] else "complete"
        files=[root/"protocol.json",root/"records/e5_summary.csv",root/"summary.md"]
        for spec in protocol["runs"]:
            result=read_result(root,spec,protocol)
            if result is None: raise RuntimeError(f"Missing final E5 result: {spec['run_id']}")
            files.append(root/"runs"/spec["run_id"]/"result.json")
            files.extend(Path(item["path"]) for item in result.get("outputs",[]))
        _atomic_json(manifest,{"experiment":"E5","status":status,"completed_at":now(),
            "signature":protocol["signature"],"files":[record(p) for p in sorted(set(files),key=str)]})
        _controller_state(root,protocol,status,active_run_id=None)
        print(f"E5 finished: {counts}",flush=True)


def build_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",default="data"); p.add_argument("--e2-dir",default="results/e2")
    p.add_argument("--e3-dir",default="results/e3"); p.add_argument("--e4-dir",default="results/e4")
    p.add_argument("--out-dir",default="results/e5")
    p.add_argument("--max-worker-memory-gb",type=float,default=5.)
    p.add_argument("--min-free-memory-gb",type=float,default=5.)
    p.add_argument("--prepare-only",action="store_true")
    p.add_argument("--status",action="store_true")
    p.add_argument("--retry-failed",action="store_true")
    p.add_argument("--worker-run-id",help=argparse.SUPPRESS)
    p.add_argument("--worker-job-name",help=argparse.SUPPRESS)
    return p


def main():
    args=build_parser().parse_args()
    root=Path(args.out_dir)
    if args.status:
        print(json.dumps(_read_json(root/"state.json") if (root/"state.json").is_file()
                         else {"status":"prepared" if (root/"protocol.json").is_file() else "not_started"},indent=2)); return
    if args.max_worker_memory_gb<=0 or args.min_free_memory_gb<=0:
        raise ValueError("Worker cap and free-memory reserve must be positive.")
    if args.worker_run_id:
        protocol_path=root/"protocol.json"
        if not protocol_path.is_file(): raise RuntimeError("E5 worker started without a frozen protocol.")
        protocol=_read_json(protocol_path)
    else:
        protocol=prepare_protocol(args)
    if args.prepare_only:
        print(f"E5 protocol prepared ({protocol['counts']['total_runs']} runs); no training started.",flush=True); return
    if args.worker_run_id:
        spec=next((s for s in protocol["runs"] if s["run_id"]==args.worker_run_id),None)
        if spec is None: raise ValueError("Worker run ID is not in the frozen protocol.")
        _verify_worker_job(args.worker_job_name,int(args.max_worker_memory_gb*GIB))
        if _available_physical_memory_bytes()<args.min_free_memory_gb*GIB:
            raise MemoryError("E5 worker refused to start below its system-memory reserve.")
        _set_below_normal_priority()
        import torch
        torch.set_num_threads(1); torch.set_num_interop_threads(1)
        _state(Path(args.out_dir)/"runs"/spec["run_id"],"worker_verified",
               worker_pid=os.getpid(),worker_cap_gib=args.max_worker_memory_gb)
        try: worker_run(args,protocol,spec)
        except Exception as error:
            directory=Path(args.out_dir)/"runs"/spec["run_id"]
            result={"experiment":"E5","run_id":spec["run_id"],"pair_id":spec["pair_id"],
                "condition":spec["condition"],"dataset":spec["dataset"],
                "architecture":spec["architecture"],"seed":spec["seed"],
                "signature":digest({"protocol":protocol["signature"],"run":spec["run_id"]}),
                "status":"FAIL","completed_at":now(),
                "error":f"{type(error).__name__}: {str(error)[:500]}"}
            result["content_sha256"]=digest(result); _atomic_json(directory/"result.json",result)
            raise
        return
    controller(args,protocol)


if __name__=="__main__": main()
