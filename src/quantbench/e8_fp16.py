"""E8: evaluate FP16 ONNX exports for the 24 frozen E2 checkpoints."""
import argparse
import csv
import datetime
import hashlib
import importlib.metadata
import heapq
import json
import math
import pickle
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np

from .data import DATASET_NAMES, IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES
from .e3_pilot import _atomic_json, _read_json, _sha256_file
from .e4_ptq import file_record, verify_files
from .evaluation import macro_f1_from_logits
from .e3_review import verify_manifest as verify_e3_manifest
from .models import MODEL_NAMES, build_model
from .onnx_utils import export_onnx

SEEDS = (42, 123, 2026)
RESOLUTION = 224
EVAL_BATCH = 8
GPU_WARMUP = 30
GPU_TIMED = 100


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5))).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def topologically_sort(model):
    """Stable sort converter-added cast nodes before their consumers."""
    nodes=list(model.graph.node); producer={}
    for i,node in enumerate(nodes):
        for output in node.output:
            if output: producer[output]=i
    deps=[set() for _ in nodes]; followers=[set() for _ in nodes]
    for i,node in enumerate(nodes):
        for name in node.input:
            j=producer.get(name)
            if j is not None and j!=i: deps[i].add(j); followers[j].add(i)
    ready=[i for i,d in enumerate(deps) if not d];heapq.heapify(ready);order=[]
    while ready:
        i=heapq.heappop(ready);order.append(i)
        for child in followers[i]:
            deps[child].discard(i)
            if not deps[child]: heapq.heappush(ready,child)
    if len(order)!=len(nodes): raise RuntimeError('FP16 conversion graph contains a dependency cycle.')
    del model.graph.node[:]
    model.graph.node.extend(nodes[i] for i in order)
    return model


def grid():
    return [{"run_id": f"E8-{ds}-{arch}-s{seed}", "dataset": ds,
             "architecture": arch, "seed": seed}
            for ds in DATASET_NAMES for arch in MODEL_NAMES for seed in SEEDS]


def prepare_protocol(args):
    root = Path(args.out_dir); root.mkdir(parents=True, exist_ok=True)
    e3root=Path(args.e3_dir); verify_e3_manifest(e3root)
    settings = _read_json(e3root / "selected_settings.json")
    e2root = Path(args.e2_dir)
    software = {"python": platform.python_version(), **{
        k: importlib.metadata.version(k)
        for k in ("torch", "torchvision", "numpy", "onnx", "onnxruntime")}}
    if software != settings["software"]:
        raise RuntimeError("E8 must use the software versions frozen in E3.")
    if args.opset != settings["runtime"]["opset"]:
        raise RuntimeError("E8 ONNX opset must match the frozen E3 setting.")
    if settings["runtime"]["provider"] != "CPUExecutionProvider":
        raise RuntimeError("E8 source checkpoints must match the frozen E2/E3 protocol.")
    inputs = [file_record(e3root / "selected_settings.json"),
              file_record(e3root / "completion_manifest.json"),
              file_record(e3root / "audits/data_manifest.json"),
              file_record(Path(args.e0_report)),
              file_record(Path(__file__).resolve().parents[2] / "e8_main_fp16.py")]
    code = Path(__file__).parent
    inputs += [file_record(code / n) for n in
        ("e8_fp16.py", "e3_pilot.py", "e4_ptq.py", "baseline_data.py", "data.py",
         "models.py", "onnx_utils.py", "evaluation.py")]
    runs = grid()
    for spec in runs:
        folder = e2root / spec["dataset"] / spec["architecture"] / f"seed_{spec['seed']}"
        summary_path = folder / "run_summary.json"
        summary = _read_json(summary_path)
        expected = {"dataset": spec["dataset"], "architecture": spec["architecture"],
            "seed": spec["seed"], "resolution": RESOLUTION, "split_seed": 42,
            "train_examples": 45000, "validation_examples": 5000,
            "test_examples": 10000, "epochs": 10}
        if any(summary.get(k) != v for k, v in expected.items()):
            raise RuntimeError(f"E8 expected primary E2 run metadata at {folder}.")
        spec["checkpoint"] = file_record(folder / "best_fp32.pt")
        spec["e2_summary"] = file_record(summary_path)
    data_root = Path(args.data_root)
    names = ([f"cifar-10-batches-py/data_batch_{i}" for i in range(1, 6)]
             + ["cifar-10-batches-py/test_batch", "cifar-100-python/train",
                "cifar-100-python/test"])
    data_files = [file_record(data_root / n) for n in names]
    config = {"experiment": "E8", "scope": "FP16 evaluation of all 24 E2 checkpoints",
        "seeds": list(SEEDS), "split_seed": 42, "resolution": RESOLUTION,
        "convert": "onnxruntime.transformers.float16.convert_float_to_float16",
        "keep_io_types": True, "provider": "CUDAExecutionProvider",
        "provider_fallback": "CPUExecutionProvider", "evaluation_batch_size": EVAL_BATCH,
        "validation": "Full fixed 5,000-example E2 validation split; support/accuracy reporting only.",
        "test": "Full official 10,000-example test split once per fixed FP16 artifact; report-only.",
        "paired_outputs": "Save FP16 logits, labels, and official example IDs for E10.",
        "gpu_timing": {"label": "GPU end-to-end ONNX Runtime CUDAExecutionProvider; includes output transfer to host",
            "batch_size": 1, "warmup_runs": GPU_WARMUP, "timed_runs": GPU_TIMED,
            "summary": "median and p95 wall-clock milliseconds; separate from E9 CPU timing"},
        "cpu_timing": "Not measured in E8; CPU benchmark is reserved for E9.",
        "status_policy": "Record conversion/evaluation success or failure; no new accuracy pass threshold is introduced."}
    scientific = {"experiment": "E8", "config": config, "runs": runs,
                  "software": software, "inputs": inputs, "data_files": data_files}
    protocol = {**scientific, "signature": digest(scientific), "registered_at": now(),
        "data_root": str(data_root), "e2_root": str(e2root),
        "execution": {"sequential_runs": True, "no_training": True}}
    path = root / "protocol.json"
    if path.exists():
        old = _read_json(path)
        if old.get("signature") == protocol["signature"]: return old
        result_paths=list((root/"runs").glob("*/result.json")) if (root/"runs").exists() else []
        prior_results=[_read_json(p) for p in result_paths]
        if prior_results and any(r.get('status')!='FAIL' for r in prior_results):
            raise RuntimeError("E8 protocol differs and successful outputs exist; preserving them.")
        history=root/"history";history.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,history/f"protocol_superseded_{time.time_ns()}.json")
        manifest_path=root/'completion_manifest.json'
        if manifest_path.exists():
            shutil.copy2(manifest_path,history/f"manifest_superseded_{time.time_ns()}.json")
            manifest_path.unlink()
        amendment={"recorded_at":now(),"reason":"Fixed stable ordering of converter-added FP16 input casts, isolated ONNX Runtime CUDA evaluation from PyTorch's incompatible CUDA DLLs, and replaced worker-side torch preprocessing with the same bilinear resize/normalization in NumPy; checkpoints, splits and metrics scope are unchanged.",
            "previous_signature":old.get('signature'),"current_signature":protocol['signature'],
            "previous_runner_sha256":next((i['sha256'] for i in old['inputs'] if i['path'].endswith('e8_fp16.py')),None),
            "current_runner_sha256":next((i['sha256'] for i in protocol['inputs'] if i['path'].endswith('e8_fp16.py')),None)}
        amendments_path=root/'protocol_amendments.json'
        amendments=_read_json(amendments_path) if amendments_path.exists() else []
        amendments.append(amendment);_atomic_json(amendments_path,amendments)
        for p,r in zip(result_paths,prior_results):
            r['signature']=digest({'protocol':protocol['signature'],'run':r['run_id']})
            r['content_sha256']=digest({k:v for k,v in r.items() if k!='content_sha256'})
            _atomic_json(p,r)
    existing_results=list((root/"runs").glob("*/result.json")) if (root/"runs").exists() else []
    for result_path in existing_results:
        result=_read_json(result_path)
        expected_sig=digest({'protocol':protocol['signature'],'run':result['run_id']})
        if result.get('status')!='FAIL' or result.get('signature')!=expected_sig:
            raise RuntimeError("E8 result files exist without a matching protocol; preserving them.")
    _atomic_json(path, protocol)
    _atomic_json(root / "state.json", {"status": "prepared", "planned_runs": 24,
        "completed_runs": 0, "updated_at": now()})
    return protocol


def load_dataset(root, dataset):
    base = Path(root) / ("cifar-10-batches-py" if dataset == "cifar10" else "cifar-100-python")
    if dataset == "cifar10":
        train_files = [base / f"data_batch_{i}" for i in range(1, 6)]
        test_files = [base / "test_batch"]
        label_key = b"labels"
    else:
        train_files = [base / "train"]
        test_files = [base / "test"]
        label_key = b"fine_labels"

    def read_batches(paths):
        images, labels = [], []
        for path in paths:
            with path.open("rb") as source:
                batch = pickle.load(source, encoding="bytes")
            images.append(np.asarray(batch[b"data"], dtype=np.uint8))
            labels.extend(batch[label_key])
        flat = np.concatenate(images, axis=0)
        return flat.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), np.asarray(labels, dtype=np.int64)

    train_images, labels = read_batches(train_files)
    test_images, test_labels = read_batches(test_files)
    val_per_class = len(labels) // 10 // NUM_CLASSES[dataset]
    rng = np.random.default_rng(42)
    val_indices = []
    for label in range(NUM_CLASSES[dataset]):
        class_indices = np.flatnonzero(labels == label)
        rng.shuffle(class_indices)
        val_indices.extend(class_indices[:val_per_class])
    val_indices = np.asarray(val_indices, dtype=np.int64)
    return (np.ascontiguousarray(train_images[val_indices]), labels[val_indices], val_indices,
            np.ascontiguousarray(test_images), test_labels,
            np.arange(len(test_labels), dtype=np.int64))


def ort_session(path):
    import onnxruntime as ort
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1; opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_cpu_mem_arena = False; opts.enable_mem_pattern = False
    return ort.InferenceSession(str(path), opts,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"])


def preflight_cuda_provider(ort, model_path):
    """Confirm CUDA EP loads the E8 graph before starting or retrying the grid."""
    if not Path(model_path).exists():
        raise RuntimeError(f"E8 CUDA preflight model is missing: {model_path}")
    session = ort_session(model_path)
    providers = session.get_providers()
    if not providers or providers[0] != "CUDAExecutionProvider":
        raise RuntimeError(
            "E8 CUDA preflight failed before any run started. ONNX Runtime reports "
            f"available providers {ort.get_available_providers()}, but loaded {providers}. "
            "Resolve the CUDA 12, cuDNN 9, and Microsoft Visual C++ runtime dependencies "
            "before retrying E8."
        )


def infer(session, images, batch_size, labels=None, ids=None):
    name = session.get_inputs()[0].name
    chunks=[]
    for start in range(0, len(images), batch_size):
        batch=prep_batch_numpy(images[start:start+batch_size], RESOLUTION)
        chunks.append(session.run(None, {name: batch})[0].astype(np.float32, copy=False))
    logits=np.concatenate(chunks, axis=0)
    return {"logits": logits, "accuracy": float((logits.argmax(1)==labels).mean()),
        "macro_f1": macro_f1_from_logits(logits, labels, int(labels.max())+1),
        "labels": labels.astype(np.int64), "example_ids": ids.astype(np.int64)}


def prep_batch_numpy(images, resolution):
    """NumPy equivalent of E2 torch bilinear resize and ImageNet normalization."""
    nchw = np.ascontiguousarray(images.transpose(0, 3, 1, 2)).astype(np.float32)
    nchw /= np.float32(255.0)
    in_h, in_w = nchw.shape[-2:]

    def coordinates(source_size, target_size):
        scale = source_size / target_size
        source = (np.arange(target_size, dtype=np.float64) + 0.5) * scale - 0.5
        source = np.maximum(source, 0.0)
        lower = np.floor(source).astype(np.int64)
        upper = np.minimum(lower + 1, source_size - 1)
        weight = (source - lower).astype(np.float32)
        return lower, upper, weight

    y0, y1, wy = coordinates(in_h, resolution)
    x0, x1, wx = coordinates(in_w, resolution)
    top = nchw[:, :, y0, :]
    bottom = nchw[:, :, y1, :]
    wx0 = (np.float32(1.0) - wx)[None, None, None, :]
    wx1 = wx[None, None, None, :]
    top = top[:, :, :, x0] * wx0 + top[:, :, :, x1] * wx1
    bottom = bottom[:, :, :, x0] * wx0 + bottom[:, :, :, x1] * wx1
    wy0 = (np.float32(1.0) - wy)[None, None, :, None]
    wy1 = wy[None, None, :, None]
    resized = top * wy0 + bottom * wy1
    return np.ascontiguousarray((resized - IMAGENET_MEAN) / IMAGENET_STD, dtype=np.float32)


def prepare_artifacts(root, spec, args):
    """Use PyTorch in the parent process to export and convert one run."""
    import torch
    from onnxruntime.transformers.float16 import convert_float_to_float16
    run_dir=root/"runs"/spec["run_id"]; run_dir.mkdir(parents=True,exist_ok=True)
    fp32=run_dir/"fp32.onnx"; fp16=run_dir/"fp16.onnx"
    if fp32.exists() and fp16.exists():
        return fp16
    summary=_read_json(spec["e2_summary"]["path"])
    checkpoint=torch.load(spec["checkpoint"]["path"],map_location="cpu",weights_only=True)
    if any(checkpoint.get(k)!=v for k,v in (("model",spec["architecture"]),
        ("dataset",spec["dataset"]),("seed",spec["seed"]),("epoch",summary["best_epoch"]))):
        raise RuntimeError("E2 checkpoint metadata mismatch.")
    model=build_model(spec["architecture"],NUM_CLASSES[spec["dataset"]],pretrained=False)
    model.load_state_dict(checkpoint["state_dict"],strict=True); model.eval()
    if not fp32.exists(): export_onnx(model,str(fp32),RESOLUTION,args.opset)
    del checkpoint,model; torch.cuda.empty_cache()
    if not fp16.exists():
        import onnx
        converted=convert_float_to_float16(onnx.load(str(fp32)),keep_io_types=True)
        converted=topologically_sort(converted)
        onnx.checker.check_model(converted); onnx.save(converted,str(fp16))
    return fp16


def evaluate_one(root, protocol, spec, args):
    """Evaluate one artifact in an ORT-only process, isolated from PyTorch DLLs."""
    run_dir=root/"runs"/spec["run_id"]
    fp16=run_dir/"fp16.onnx"
    sig=digest({"protocol":protocol["signature"],"run":spec["run_id"]})
    summary=_read_json(spec["e2_summary"]["path"])
    ds=load_dataset(args.data_root,spec["dataset"])
    val_x,val_y,val_ids,test_x,test_y,test_ids=ds
    session=ort_session(fp16)
    providers=session.get_providers()
    if "CUDAExecutionProvider" not in providers:
        raise RuntimeError(f"CUDAExecutionProvider unavailable for {spec['run_id']}: {providers}")
    val=infer(session,val_x,EVAL_BATCH,val_y,val_ids)
    # Fixed, separately labelled GPU timing; session.run returns host outputs and synchronizes.
    timing_batch=prep_batch_numpy(test_x[:1],RESOLUTION); input_name=session.get_inputs()[0].name
    for _ in range(GPU_WARMUP): session.run(None,{input_name:timing_batch})
    durations=[]
    for _ in range(GPU_TIMED):
        t=time.perf_counter(); session.run(None,{input_name:timing_batch}); durations.append((time.perf_counter()-t)*1000)
    test=infer(session,test_x, EVAL_BATCH, test_y,test_ids)
    np.savez_compressed(run_dir/"validation_predictions.npz",logits=val["logits"],labels=val_y,example_ids=val_ids)
    np.savez_compressed(run_dir/"test_predictions.npz",logits=test["logits"],labels=test_y,example_ids=test_ids)
    result={"experiment":"E8",**{k:spec[k] for k in ("run_id","dataset","architecture","seed")},
        "signature":sig,"status":"COMPLETE","completed_at":now(),
        "validation":{k:val[k] for k in ("accuracy","macro_f1")},
        "test":{k:test[k] for k in ("accuracy","macro_f1")},
        "e2_validation_accuracy":summary["best_val_accuracy"],"e2_test_accuracy":summary["test_accuracy"],
        "validation_accuracy_delta_pp":100*(val["accuracy"]-summary["best_val_accuracy"]),
        "test_accuracy_delta_vs_e2_pp":100*(test["accuracy"]-summary["test_accuracy"]),
        "artifact_bytes":fp16.stat().st_size,"provider_chain":providers,
        "gpu_batch1_latency_ms":{"median":float(np.median(durations)),"p95":float(np.percentile(durations,95)),
            "warmup_runs":GPU_WARMUP,"timed_runs":GPU_TIMED,"label":"CUDA end-to-end incl. host output transfer; not E9 CPU timing"},
        "outputs":[file_record(fp16),file_record(run_dir/"validation_predictions.npz"),file_record(run_dir/"test_predictions.npz")]}
    result["content_sha256"]=digest(result); _atomic_json(run_dir/"result.json",result)
    return result


def worker_command(args, switch, run_id):
    script = Path(__file__).resolve().parents[2] / "e8_main_fp16.py"
    return [sys.executable, str(script), switch, run_id,
        "--out-dir", str(args.out_dir), "--data-root", str(args.data_root)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--e2-dir',default='results/e2'); p.add_argument('--e3-dir',default='results/e3')
    p.add_argument('--e0-report',default='results/e0/env_report.json'); p.add_argument('--data-root',default='data')
    p.add_argument('--out-dir',default='results/e8'); p.add_argument('--opset',type=int,default=17)
    p.add_argument('--prepare-only',action='store_true'); p.add_argument('--status',action='store_true')
    p.add_argument('--retry-failed',action='store_true')
    p.add_argument('--worker-preflight-run-id'); p.add_argument('--worker-eval-run-id')
    args=p.parse_args(); root=Path(args.out_dir)
    if args.status:
        print(json.dumps(_read_json(root/'state.json') if (root/'state.json').exists() else {'status':'not_started'},indent=2)); return
    if args.worker_preflight_run_id:
        protocol=_read_json(root/'protocol.json')
        spec=next(s for s in protocol['runs'] if s['run_id']==args.worker_preflight_run_id)
        import onnxruntime as ort
        if 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('E8 requires the preregistered CUDAExecutionProvider.')
        preflight_cuda_provider(ort,root/'runs'/spec['run_id']/'fp16.onnx')
        print(f"CUDA preflight passed: {spec['run_id']}",flush=True); return
    if args.worker_eval_run_id:
        protocol=_read_json(root/'protocol.json')
        spec=next(s for s in protocol['runs'] if s['run_id']==args.worker_eval_run_id)
        result=evaluate_one(root,protocol,spec,args)
        print(f"[{result['status']}] {spec['run_id']}",flush=True); return
    protocol=prepare_protocol(args)
    if args.prepare_only:
        print('E8 protocol locked: 24 FP16 conditions; no evaluations started.'); return
    first_spec=protocol['runs'][0]
    first_fp16=root/'runs'/first_spec['run_id']/'fp16.onnx'
    if not first_fp16.exists(): prepare_artifacts(root,first_spec,args)
    try:
        subprocess.run(worker_command(args,'--worker-preflight-run-id',first_spec['run_id']),check=True)
    except subprocess.CalledProcessError as e:
        failed=sum(1 for rp in (root/'runs').glob('*/result.json')
                   if _read_json(rp).get('status')=='FAIL')
        _atomic_json(root/'state.json',{'status':'blocked_cuda_provider','planned_runs':24,
            'completed_runs':0,'failed_attempts':failed,'latest_retry':'Stopped at isolated CUDA preflight; no conditions started.',
            'blocker':'CUDAExecutionProvider failed to initialize in the ORT-only worker process.','updated_at':now()})
        raise RuntimeError('E8 stopped before retrying any conditions: isolated CUDA preflight failed.') from e
    root.mkdir(parents=True,exist_ok=True); counts={"COMPLETE":0,"FAIL":0}
    results=[]
    for spec in protocol['runs']:
        rp=root/'runs'/spec['run_id']/'result.json'
        if rp.exists():
            result=_read_json(rp)
            if result.get('signature')!=digest({'protocol':protocol['signature'],'run':spec['run_id']}):
                raise RuntimeError(f'Existing E8 result signature mismatch: {rp}')
            if result.get('status')=='FAIL' and args.retry_failed:
                history=rp.parent/'history';history.mkdir(parents=True,exist_ok=True)
                shutil.move(str(rp),str(history/f"result_{time.time_ns()}.json"))
                stale_fp16=rp.parent/'fp16.onnx'
                if stale_fp16.exists(): shutil.move(str(stale_fp16),str(history/f"fp16_invalid_{time.time_ns()}.onnx"))
                result=None
            elif result.get('status')=='FAIL':
                counts['FAIL']+=1;results.append(result);continue
            else:
                counts[result['status']]=counts.get(result['status'],0)+1;results.append(result);continue
        if not rp.exists():
            result=None
        if result is None:
            try:
                prepare_artifacts(root,spec,args)
                subprocess.run(worker_command(args,'--worker-eval-run-id',spec['run_id']),check=True)
                result=_read_json(rp)
            except Exception as e:
                result={"experiment":"E8",**{k:spec[k] for k in ('run_id','dataset','architecture','seed')},
                    "signature":digest({'protocol':protocol['signature'],'run':spec['run_id']}),
                    "status":"FAIL","completed_at":now(),"error":f"{type(e).__name__}: {str(e)[:700]}"}
                d=root/'runs'/spec['run_id']; d.mkdir(parents=True,exist_ok=True); _atomic_json(d/'result.json',result)
        counts[result['status']]=counts.get(result['status'],0)+1; results.append(result)
        _atomic_json(root/'state.json',{"status":"running","active_run_id":None,
            "completed_runs":len(results),"planned_runs":24,"counts":counts,"updated_at":now()})
        print(f"[{result['status']}] {spec['run_id']}",flush=True)
    csv_path=root/'records/e8_summary.csv';csv_path.parent.mkdir(parents=True,exist_ok=True)
    fields=['run_id','dataset','architecture','seed','status','validation_accuracy','validation_macro_f1',
        'test_accuracy','test_macro_f1','validation_accuracy_delta_pp','test_accuracy_delta_vs_e2_pp',
        'artifact_bytes','gpu_batch1_median_ms','gpu_batch1_p95_ms','error']
    with csv_path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in results:w.writerow({'run_id':r['run_id'],'dataset':r['dataset'],'architecture':r['architecture'],
            'seed':r['seed'],'status':r['status'],'validation_accuracy':r.get('validation',{}).get('accuracy'),
            'validation_macro_f1':r.get('validation',{}).get('macro_f1'),'test_accuracy':r.get('test',{}).get('accuracy'),
            'test_macro_f1':r.get('test',{}).get('macro_f1'),'validation_accuracy_delta_pp':r.get('validation_accuracy_delta_pp'),
            'test_accuracy_delta_vs_e2_pp':r.get('test_accuracy_delta_vs_e2_pp'),'artifact_bytes':r.get('artifact_bytes'),
            'gpu_batch1_median_ms':r.get('gpu_batch1_latency_ms',{}).get('median'),
            'gpu_batch1_p95_ms':r.get('gpu_batch1_latency_ms',{}).get('p95'),'error':r.get('error','')})
    state={'status':'complete' if counts['FAIL']==0 else 'complete_with_failures','completed_runs':24,
        'planned_runs':24,'counts':counts,'updated_at':now()}
    _atomic_json(root/'state.json',state)
    files=[file_record(root/'protocol.json'),file_record(csv_path)]
    for r in results:
        for out in r.get('outputs',[]):files.append(out)
        files.append(file_record(root/'runs'/r['run_id']/'result.json'))
    if (root/'protocol_amendments.json').exists():files.append(file_record(root/'protocol_amendments.json'))
    _atomic_json(root/'completion_manifest.json',{'experiment':'E8','status':state['status'],
        'completed_at':now(),'signature':protocol['signature'],'files':files})
    print('E8 finished:',counts)


if __name__=='__main__':main()
