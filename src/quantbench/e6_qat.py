"""Run the fixed E6 one/three/five/ten-epoch QAT sensitivity study."""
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


def _configure_temp():
    if os.name != "nt": return
    import tempfile
    root=Path(__file__).resolve().parents[2]/"results/e6/runtime_tmp"
    root.mkdir(parents=True,exist_ok=True)
    original=os.mkdir
    def mkdir(path,mode=0o777,*,dir_fd=None):
        if mode==0o700 and Path(path).resolve().is_relative_to(root): mode=0o777
        return original(path,mode,dir_fd=dir_fd)
    os.mkdir=mkdir; tempfile.tempdir=str(root)
    os.environ["TEMP"]=str(root); os.environ["TMP"]=str(root)


_configure_temp()

import numpy as np

from .data import NUM_CLASSES
from .e3_pilot import (GIB,_WindowsMemoryLimitedJob,_available_physical_memory_bytes,
    _atomic_json,_read_json,_sha256_file,_verify_worker_job)
from .e3_review import verify_manifest as verify_e3_manifest
from .evaluation import macro_f1_from_logits

EPOCH_BUDGETS=(1,3,5,10)
PAIRS=(("cifar10","resnet18"),("cifar100","efficientnet_b0"))
LABELS={"resnet18":"ResNet-18","efficientnet_b0":"EfficientNet-B0"}
DATASET_LABELS={"cifar10":"CIFAR-10","cifar100":"CIFAR-100"}


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5))).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def file_record(path):
    path=Path(path)
    return {"path":str(path),"sha256":_sha256_file(path)}


def verify_files(items):
    for item in items:
        path=Path(item["path"])
        if not path.is_file() or _sha256_file(path)!=item["sha256"]:
            raise RuntimeError(f"E6 registered file changed or missing: {path}")


def _set_low_priority():
    if os.name!="nt": raise OSError("E6 requires Windows Job Objects.")
    kernel32=ctypes.WinDLL("kernel32",use_last_error=True)
    kernel32.GetCurrentProcess.restype=ctypes.c_void_p
    kernel32.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint32]
    kernel32.SetPriorityClass.restype=ctypes.c_int
    if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(),0x00004000):
        raise ctypes.WinError(ctypes.get_last_error())


def _gpu_free_bytes():
    try:
        result=subprocess.run(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],
                              check=True,capture_output=True,text=True,timeout=10)
        first=result.stdout.strip().splitlines()[0]
        return int(first.strip())*1024*1024
    except (OSError,ValueError,subprocess.SubprocessError,IndexError):
        return 0


def run_grid():
    rows=[]
    for dataset,architecture in PAIRS:
        for budget in EPOCH_BUDGETS:
            pair_id=f"{dataset}-{architecture}-s42"
            rows.append({"run_id":f"E6-{pair_id}-ep{budget}","pair_id":pair_id,
                         "dataset":dataset,"architecture":architecture,"seed":42,
                         "epoch_budget":budget})
    return rows


def prepare_protocol(args):
    e3=Path(args.e3_dir); e5=Path(args.e5_dir)
    verify_e3_manifest(e3)
    e5m_path=e5/"completion_manifest.json"
    if not e5m_path.is_file(): raise RuntimeError("E6 requires completed E5 outputs.")
    e5m=_read_json(e5m_path)
    if e5m.get("status")!="complete": raise RuntimeError("E6 requires E5 status=complete.")
    verify_files(e5m["files"])
    settings=_read_json(e3/"selected_settings.json")
    if not settings.get("frozen_for_e6",settings.get("frozen_for_e4_e5")):
        raise RuntimeError("E3 QAT settings are not frozen for E6.")
    qat=settings["qat"]
    expected={"learning_rate":0.0001,"epochs":1,"batch_size":16,"optimizer":"SGD",
              "momentum":0.9,"weight_decay":0.0001,"scheduler":"constant",
              "activation_type":"u8","weight_type":"s8","weight_granularity":"per-channel",
              "reduce_range":False}
    if any(qat.get(k)!=v for k,v in expected.items()):
        raise RuntimeError("E6 must use the frozen E3 QAT settings.")
    software={"python":platform.python_version(),**{
        n:importlib.metadata.version(n) for n in ("torch","torchvision","numpy","onnx","onnxruntime")}}
    if software!=settings["software"]: raise RuntimeError("Use the E3-pinned quantenv for E6.")
    inputs=[file_record(e3/n) for n in ("selected_settings.json","completion_manifest.json","audits/data_manifest.json")]
    inputs += [file_record(e5/n) for n in ("completion_manifest.json","protocol.json","summary.md","records/e5_summary.csv")]
    src=Path(__file__).parent
    inputs += [file_record(src/n) for n in ("e6_qat.py","e3_pilot.py","e3_review.py","models.py",
        "training.py","baseline_data.py","data.py","evaluation.py","onnx_utils.py")]
    inputs += [file_record(Path(__file__).resolve().parents[2]/"e6_main_qat.py")]
    specs=run_grid()
    for s in specs:
        run_dir=Path(args.e2_dir)/s["dataset"]/s["architecture"]/"seed_42"
        summary=_read_json(run_dir/"run_summary.json")
        expected_e2={"experiment":"E2","dataset":s["dataset"],"architecture":s["architecture"],
            "seed":42,"resolution":224,"split_seed":42,"train_examples":45000,
            "validation_examples":5000,"test_examples":10000,"epochs":10}
        if any(summary.get(k)!=v for k,v in expected_e2.items()) or summary.get("profile","pretrained224")!="pretrained224":
            raise RuntimeError(f"E6 requires the matching pretrained E2 checkpoint: {run_dir}")
        s["checkpoint"]=file_record(run_dir/"best_fp32.pt")
        s["e2_summary"]=file_record(run_dir/"run_summary.json")
    dr=Path(args.data_root)
    data_names=[*[f"cifar-10-batches-py/data_batch_{i}" for i in range(1,6)],
        "cifar-10-batches-py/test_batch","cifar-100-python/train","cifar-100-python/test"]
    data_files=[file_record(dr/n) for n in data_names]
    config={"pairs":[{"dataset":d,"architecture":a,"seed":42} for d,a in PAIRS],
        "epoch_budgets":list(EPOCH_BUDGETS),"learning_rate":qat["learning_rate"],
        "batch_size":qat["batch_size"],"optimizer":"SGD","momentum":qat["momentum"],
        "weight_decay":qat["weight_decay"],"scheduler":"constant","resolution":224,
        "split_seed":42,"validation_examples":5000,"test_examples":10000,
        "checkpoint_selection":"Highest converted ONNX CPU validation accuracy among completed epochs in each budget; tie keeps earliest epoch.",
        "thresholds":settings["thresholds"],"activation_type":"u8","weight_type":"s8",
        "weight_granularity":"per-channel","reduce_range":False,
        "export":"E3 make_qat_inference_model reference conversion; learned per-channel S8 QDQ; BN folded; stochastic depth disabled for inference",
        "test_policy":"Each of the eight fixed budgets is evaluated once on official test data only after its validation-selected checkpoint and converted artifact are fixed. Test results do not select budgets.",
        "paired_data":"All budgets start from the identical E2 seed-42 checkpoint and share the deterministic epoch permutation and per-example horizontal-flip rule.",
        "evaluation_batch_size":settings["runtime"]["validation_batch_size"],"opset":settings["runtime"]["opset"]}
    scientific={"experiment":"E6","config":config,"runs":specs,"software":software,
                "inputs":inputs,"data_files":data_files}
    protocol={**scientific,"signature":digest(scientific),"registered_at":now(),
        "source_e3_dir":str(e3),"source_e5_dir":str(e5),"data_root":str(dr),
        "counts":{"pairs":2,"budgets_per_pair":4,"total_runs":8},
        "execution":{"device":"cuda","workers":1,"worker_cap_gib":args.max_worker_memory_gb,
          "system_reserve_gib":args.min_free_memory_gb,
          "minimum_free_memory_before_start_gib":args.max_worker_memory_gb+args.min_free_memory_gb,
          "minimum_free_gpu_memory_before_start_gib":args.min_free_gpu_memory_gb,
          "process_priority":"below normal","reason":"Match E3 QAT resource safeguards; enforce a hard 5 GiB process cap, 10 GiB initial RAM headroom, 5 GiB RAM reserve and one worker."}}
    root=Path(args.out_dir); root.mkdir(parents=True,exist_ok=True)
    pp=root/"protocol.json"
    if pp.is_file():
        old=_read_json(pp)
        if old["signature"]!=protocol["signature"]: raise RuntimeError("Existing E6 protocol differs; preserving outputs.")
        return old
    if any(root.glob("runs/*/result.json")): raise RuntimeError("E6 output exists without its protocol.")
    _atomic_json(pp,protocol)
    _atomic_json(root/"state.json",{"status":"prepared","training_started":False,
                                     "planned_runs":8,"updated_at":now()})
    (root/"README.md").write_text("# E6 QAT budget sensitivity\n\nProtocol prepared; no E6 training has started. See `protocol.json`.\n",encoding="utf-8")
    return protocol


def _set_seed(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True


def _atomic_torch_save(payload,path):
    import torch
    path=Path(path); temp=path.with_suffix(path.suffix+".tmp")
    torch.save(payload,temp); os.replace(temp,path)


def _phase(directory,phase,**details):
    _atomic_json(directory/"state.json",{"phase":phase,"updated_at":now(),**details})


class _TrainSet:
    def __init__(self,base,indices,seed): self.base=base; self.indices=np.asarray(indices); self.seed=int(seed)
    def __len__(self): return len(self.indices)
    def __getitem__(self,item):
        import hashlib
        from PIL import Image
        from torchvision.transforms import ToTensor
        i=int(self.indices[item]); image=self.base.data[i]
        flip=hashlib.sha256(f"{self.seed}:{i}:e6-flip".encode()).digest()[0]<128
        if flip: image=image[:,::-1].copy()
        return ToTensor()(Image.fromarray(image)),int(self.base.targets[i])


def _logits(onnx_path,images,batch_size):
    from .e3_pilot import _prep_batches
    from .onnx_utils import ort_session
    session=ort_session(str(onnx_path),low_memory=True); name=session.get_inputs()[0].name; out=[]
    for x in _prep_batches(images,batch_size=batch_size):
        y=session.run(None,{name:x})[0]
        if y.ndim!=2 or not np.isfinite(y).all(): raise RuntimeError("Invalid E6 ONNX logits.")
        out.append(y.astype(np.float32,copy=False))
    return np.concatenate(out)


def _metrics(logits,labels):
    return {"accuracy":float((logits.argmax(1)==labels).mean()),
            "macro_f1":macro_f1_from_logits(logits,labels,int(labels.max())+1)}


def _save_pred(path,logits,labels,ids):
    temp=Path(path).with_suffix(".npz.tmp")
    with temp.open("wb") as f: np.savez_compressed(f,logits=logits,labels=labels,example_ids=ids)
    os.replace(temp,path)


def worker_run(args,protocol,spec):
    import torch
    from torch.utils.data import DataLoader
    from torchvision import datasets
    from .baseline_data import stratified_split
    from .data import IMAGENET_MEAN,IMAGENET_STD
    from .e3_pilot import _prep_batches
    from .evaluation import torch_logits
    from .models import build_model,make_qat_model,make_qat_inference_model,prepare_qat_eval_model
    from .onnx_utils import export_onnx,ort_quantized_kernels,qdq_coverage
    root=Path(args.out_dir); d=root/"runs"/spec["run_id"]; d.mkdir(parents=True,exist_ok=True)
    sig=digest({"protocol":protocol["signature"],"run":spec["run_id"]})
    _phase(d,"verify_inputs")
    verify_files(protocol["inputs"]+protocol["data_files"]+[spec["checkpoint"],spec["e2_summary"]])
    if not torch.cuda.is_available(): raise RuntimeError("E6 protocol requires CUDA training; refusing CPU substitution.")
    if torch.cuda.mem_get_info()[0] < args.min_free_gpu_memory_gb*GIB:
        raise MemoryError("E6 worker refused to start below its GPU-memory reserve.")
    summary=_read_json(spec["e2_summary"]["path"])
    ckpt=torch.load(spec["checkpoint"]["path"],map_location="cpu",weights_only=True)
    if ckpt.get("model")!=spec["architecture"] or ckpt.get("dataset")!=spec["dataset"] or ckpt.get("seed")!=42 or ckpt.get("epoch")!=summary["best_epoch"]:
        raise RuntimeError("E6 E2 checkpoint metadata mismatch.")
    data_type=datasets.CIFAR10 if spec["dataset"]=="cifar10" else datasets.CIFAR100
    train_base=data_type(protocol["data_root"],train=True,download=False)
    classes=NUM_CLASSES[spec["dataset"]]
    train_idx,val_idx=stratified_split(train_base.targets,classes,5000//classes,42)
    dm=_read_json(Path(protocol["source_e3_dir"])/"audits/data_manifest.json")["datasets"][spec["dataset"]]
    if hashlib.sha256(train_idx.astype("<i8").tobytes()).hexdigest()!=dm["training_indices_sha256"]:
        raise RuntimeError("E6 split differs from E2/E3.")
    val_images=np.ascontiguousarray(train_base.data[val_idx]); val_labels=np.asarray(train_base.targets,dtype=np.int64)[val_idx]
    loader_gen=torch.Generator().manual_seed(42)
    loader=DataLoader(_TrainSet(train_base,train_idx,42),batch_size=protocol["config"]["batch_size"],
        shuffle=True,generator=loader_gen,num_workers=0,pin_memory=True)
    model=build_model(spec["architecture"],classes,pretrained=False)
    model.load_state_dict(ckpt["state_dict"],strict=True)
    qat=make_qat_model(model,protocol["config"]["resolution"])
    device=torch.device("cuda"); qat=qat.to(device)
    cfg=protocol["config"]
    optimizer=torch.optim.SGD(qat.parameters(),lr=cfg["learning_rate"],momentum=cfg["momentum"],weight_decay=cfg["weight_decay"])
    progress=d/"training_checkpoint.pt"; best_state=None; best_val=-1.; best_epoch=0; history=[]; start_epoch=1
    if progress.is_file():
        saved=torch.load(progress,map_location="cpu",weights_only=True)
        if saved.get("signature")!=sig: raise RuntimeError("E6 checkpoint belongs to another protocol.")
        qat.load_state_dict(saved["model_state_dict"],strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        loader_gen.set_state(saved["loader_generator_state"])
        best_state=saved["best_state_dict"]; best_val=float(saved["best_validation_accuracy"])
        best_epoch=int(saved["best_epoch"]); history=saved["history"]
        start_epoch=int(saved["completed_epochs"])+1
    else:
        _set_seed(42)
    epoch_budget=spec["epoch_budget"]
    from .training import train_epoch
    for epoch in range(start_epoch,epoch_budget+1):
        _set_seed(42+epoch-1)
        _phase(d,"training",completed_epochs=epoch-1,total_epochs=epoch_budget)
        t0=time.perf_counter()
        train=train_epoch(qat,loader,optimizer,device,cfg["resolution"],mean=IMAGENET_MEAN,std=IMAGENET_STD)
        epoch_time=time.perf_counter()-t0
        # Select each budget's checkpoint using the deployed converted artifact's
        # full validation accuracy. The official test set remains unopened.
        _phase(d,"validation_checkpoint_selection",completed_epochs=epoch,total_epochs=epoch_budget)
        candidate=d/"_selection_epoch.onnx"; started=time.perf_counter()
        inference=make_qat_inference_model(qat)
        export_onnx(inference,str(candidate),cfg["resolution"],cfg["opset"])
        val_logits=_logits(candidate,val_images,cfg["evaluation_batch_size"])
        val_accuracy=_metrics(val_logits,val_labels)["accuracy"]
        selection_time=time.perf_counter()-started
        history.append({"epoch":epoch,"train_loss":train["loss"],"train_accuracy":train["accuracy"],
                        "epoch_training_time_sec":epoch_time,"converted_validation_accuracy":val_accuracy,
                        "selection_export_and_eval_time_sec":selection_time})
        if val_accuracy>best_val+1e-12:
            best_val=val_accuracy; best_epoch=epoch
            best_state={k:v.detach().cpu().clone() for k,v in qat.state_dict().items()}
        try: candidate.unlink()
        except FileNotFoundError: pass
        _atomic_torch_save({"signature":sig,"completed_epochs":epoch,
            "model_state_dict":{k:v.detach().cpu() for k,v in qat.state_dict().items()},
            "optimizer_state_dict":optimizer.state_dict(),"loader_generator_state":loader_gen.get_state(),
            "best_state_dict":best_state,"best_validation_accuracy":best_val,
            "best_epoch":best_epoch,"history":history},progress)

    if best_state is None: raise RuntimeError("E6 has no validation-selected checkpoint.")
    qat.load_state_dict(best_state,strict=True)
    qat.apply(torch.ao.quantization.disable_observer)
    selected=d/"selected_qat_checkpoint.pt"
    _atomic_torch_save({"signature":sig,"experiment":"E6","dataset":spec["dataset"],
        "architecture":spec["architecture"],"seed":42,"epoch_budget":epoch_budget,
        "selected_epoch":best_epoch,"state_dict":best_state,"training_history":history},selected)
    artifact=d/"qat_int8.onnx"; _phase(d,"final_export")
    inference=make_qat_inference_model(qat); export_onnx(inference,str(artifact),cfg["resolution"],cfg["opset"])
    _phase(d,"validation")
    v_logits=_logits(artifact,val_images,cfg["evaluation_batch_size"]); val=_metrics(v_logits,val_labels)
    val["examples"]=len(val_labels); val["selected_epoch"]=best_epoch
    val["selection_validation_accuracy"]=best_val
    if abs(val["accuracy"]-best_val)>1e-8: raise RuntimeError("Final converted validation differs from selected validation checkpoint.")
    val_path=d/"validation_predictions.npz"; _save_pred(val_path,v_logits,val_labels,val_idx)
    q,f=ort_quantized_kernels(str(artifact),str(d),low_memory=True)
    total,qdq=qdq_coverage(str(artifact)); coverage=q/(q+f) if q+f else None
    loss=max(0.,100*(summary["best_val_accuracy"]-val["accuracy"]))
    status="PASS" if loss<=cfg["thresholds"]["max_accuracy_loss_pp"]+1e-9 and coverage is not None and coverage+1e-12>=cfg["thresholds"]["min_ort_quantized_kernel_coverage"] else "DEGRADED"
    conversion={"quantized_kernels":q,"fp32_kernels":f,"kernel_coverage":coverage,
                "qdq_nodes":total,"qdq_quantized_nodes":qdq,"qdq_coverage":qdq/total if total else None,
                "artifact_bytes":artifact.stat().st_size}
    # Official test set is instantiated only after the validation-selected
    # checkpoint and final deployed graph are fixed.
    _phase(d,"load_final_test",validation_status=status)
    test_set=data_type(protocol["data_root"],train=False,download=False)
    if len(test_set)!=10000: raise RuntimeError("Expected the full 10,000-example CIFAR test set.")
    test_images=np.ascontiguousarray(test_set.data); test_labels=np.asarray(test_set.targets,dtype=np.int64)
    _phase(d,"test",completed_examples=0,total_examples=len(test_labels))
    t_logits=_logits(artifact,test_images,cfg["evaluation_batch_size"]); test=_metrics(t_logits,test_labels)
    test["examples"]=len(test_labels); test_path=d/"test_predictions.npz"; ids=np.arange(len(test_labels))
    _save_pred(test_path,t_logits,test_labels,ids)
    e5dir=Path(protocol["source_e5_dir"])/"runs"/f"E5-qat-{spec['pair_id']}"
    e5_val_path=e5dir/"validation_predictions.npz"; e5_test_path=e5dir/"test_predictions.npz"
    paired=[]
    for split,ids_now,labels_now,logits_now,path in (("validation",val_idx,val_labels,v_logits,e5_val_path),
                                                      ("test",ids,test_labels,t_logits,e5_test_path)):
        with np.load(path) as prior:
            if not np.array_equal(prior["example_ids"],ids_now) or not np.array_equal(prior["labels"],labels_now):
                raise RuntimeError("E6 and E5 example IDs or labels differ.")
            prior_logits=prior["logits"]
        paired_path=d/f"paired_{split}_vs_e5.npz"; temp=paired_path.with_suffix(".npz.tmp")
        with temp.open("wb") as fp:
            np.savez_compressed(fp,e6_logits=logits_now,e5_qat_logits=prior_logits,
                                labels=labels_now,example_ids=ids_now)
        os.replace(temp,paired_path); paired.append(file_record(paired_path))
        test_key="test_accuracy" if split=="test" else "validation_accuracy"
        prior_acc=float((prior_logits.argmax(1)==labels_now).mean())
        (test if split=="test" else val)["e5_qat_accuracy"]=prior_acc
        (test if split=="test" else val)["delta_vs_e5_qat_pp"]=(float((logits_now.argmax(1)==labels_now).mean())-prior_acc)*100
    e2test=float(summary["test_accuracy"])
    history_path=d/"epoch_metrics.json"; _atomic_json(history_path,{"epochs":history,"selected_epoch":best_epoch})
    training={"training_time_sec":sum(h["epoch_training_time_sec"] for h in history),
              "selection_export_and_eval_time_sec":sum(h["selection_export_and_eval_time_sec"] for h in history),
              "epochs_completed":epoch_budget,"selected_epoch":best_epoch,"device":"cuda"}
    outputs=[file_record(artifact),file_record(selected),file_record(progress),file_record(history_path),
             file_record(val_path),file_record(test_path),*paired]
    result={"experiment":"E6","run_id":spec["run_id"],"pair_id":spec["pair_id"],
        "dataset":spec["dataset"],"architecture":spec["architecture"],"seed":42,
        "epoch_budget":epoch_budget,"signature":sig,"status":status,"completed_at":now(),
        "checkpoint":spec["checkpoint"],"training":training,"epoch_history":history,
        "selected_epoch":best_epoch,"validation":val,"test":test,"conversion":conversion,
        "e2_validation_accuracy":summary["best_val_accuracy"],"e2_test_accuracy":e2test,
        "validation_accuracy_loss_pp":loss,"test_accuracy_delta_vs_e2_pp":100*(test["accuracy"]-e2test),
        "artifact":file_record(artifact),"outputs":outputs}
    result["content_sha256"]=digest(result)
    _atomic_json(d/"result.json",result); _phase(d,"complete",status=status)
    print(f"[{status}] {spec['run_id']} selected_epoch={best_epoch} val={val['accuracy']:.4f} test={test['accuracy']:.4f}",flush=True)
    return result


def read_result(root,spec,protocol,verify=True):
    p=root/"runs"/spec["run_id"]/"result.json"
    if not p.is_file(): return None
    r=_read_json(p)
    if r.get("content_sha256")!=digest({k:v for k,v in r.items() if k!="content_sha256"}): raise RuntimeError(f"E6 result checksum mismatch: {p}")
    if r.get("signature")!=digest({"protocol":protocol["signature"],"run":spec["run_id"]}): raise RuntimeError(f"E6 result protocol mismatch: {p}")
    if r.get("status") not in ("PASS","DEGRADED","FAIL"): raise RuntimeError(f"E6 invalid result status: {p}")
    if verify and r["status"]!="FAIL": verify_files(r["outputs"])
    return r


def reports(root,protocol):
    results=[read_result(root,s,protocol,verify=False) for s in protocol["runs"]]
    results=[r for r in results if r]
    fields=("run_id","pair_id","dataset","architecture","seed","epoch_budget","selected_epoch","status",
      "validation_accuracy","validation_macro_f1","validation_accuracy_loss_pp","e5_validation_accuracy","delta_vs_e5_validation_pp",
      "e2_test_accuracy","e5_test_accuracy","test_accuracy","test_macro_f1","test_accuracy_delta_vs_e2_pp","delta_vs_e5_test_pp",
      "quantized_kernels","fp32_kernels","kernel_coverage","qdq_coverage","training_time_sec","selection_export_and_eval_time_sec","artifact_path")
    rec=root/"records"; rec.mkdir(exist_ok=True); temp=rec/"e6_summary.csv.tmp"
    with temp.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for r in results:
            v,t,c=r.get("validation",{}),r.get("test",{}),r.get("conversion",{})
            writer.writerow({"run_id":r["run_id"],"pair_id":r["pair_id"],"dataset":r["dataset"],
              "architecture":r["architecture"],"seed":r["seed"],"epoch_budget":r["epoch_budget"],
              "selected_epoch":r["selected_epoch"],"status":r["status"],"validation_accuracy":v.get("accuracy"),
              "validation_macro_f1":v.get("macro_f1"),"validation_accuracy_loss_pp":r.get("validation_accuracy_loss_pp"),
              "e5_validation_accuracy":v.get("e5_qat_accuracy"),"delta_vs_e5_validation_pp":v.get("delta_vs_e5_qat_pp"),
              "e2_test_accuracy":r.get("e2_test_accuracy"),"e5_test_accuracy":t.get("e5_qat_accuracy"),
              "test_accuracy":t.get("accuracy"),"test_macro_f1":t.get("macro_f1"),
              "test_accuracy_delta_vs_e2_pp":r.get("test_accuracy_delta_vs_e2_pp"),
              "delta_vs_e5_test_pp":t.get("delta_vs_e5_qat_pp"),
              "quantized_kernels":c.get("quantized_kernels"),"fp32_kernels":c.get("fp32_kernels"),
              "kernel_coverage":c.get("kernel_coverage"),"qdq_coverage":c.get("qdq_coverage"),
              "training_time_sec":r.get("training",{}).get("training_time_sec"),
              "selection_export_and_eval_time_sec":r.get("training",{}).get("selection_export_and_eval_time_sec"),
              "artifact_path":r.get("artifact",{}).get("path")})
    os.replace(temp,rec/"e6_summary.csv")
    counts={k:sum(r["status"]==k for r in results) for k in ("PASS","DEGRADED","FAIL")}
    lines=["# E6 QAT budget sensitivity","",f"Completed runs: {len(results)}/8. Outcomes: {counts}.","",
      "The four independent budgets (1, 3, 5, 10 epochs) start from the same seed-42 E2 checkpoint for each pair. Checkpoint selection uses converted ONNX validation accuracy; test outcomes do not select a budget.","",
      "| Pair | Epoch budget | Selected epoch | Validation accuracy | Test accuracy | Training seconds | Status |","|---|---:|---:|---:|---:|---:|---|"]
    for r in sorted(results,key=lambda x:(x["dataset"],x["architecture"],x["epoch_budget"])):
        lines.append(f"| {DATASET_LABELS[r['dataset']]} {LABELS[r['architecture']]} | {r['epoch_budget']} | {r['selected_epoch']} | {r['validation']['accuracy']:.2%} | {r['test']['accuracy']:.2%} | {r['training']['training_time_sec']:.1f} | {r['status']} |")
    lines += ["","Every run stores validation/test predictions paired against the E5 one-epoch QAT artifact for E10. The test values report the preregistered budgets; they are not used to choose the best epoch budget.","",
      "Detailed results: `records/e6_summary.csv`."]
    (root/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return counts


def _state(root,protocol,status,**details):
    c=reports(root,protocol)
    _atomic_json(root/"state.json",{"status":status,"updated_at":now(),"controller_pid":os.getpid(),
      "planned_runs":8,"completed_runs":sum(c.values()),"counts":c,**details})


@contextlib.contextmanager
def _lock(root):
    import msvcrt
    with (root/"controller.lock").open("a+b") as f:
        if f.tell()==0: f.write(b"0"); f.flush()
        f.seek(0)
        try: msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as e: raise RuntimeError("An E6 controller already owns this output directory.") from e
        try: yield
        finally: f.seek(0); msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def controller(args,protocol):
    if os.name!="nt": raise OSError("E6 requires Windows Job Objects for a hard memory cap.")
    _set_low_priority(); root=Path(args.out_dir)
    with _lock(root):
        manifest=root/"completion_manifest.json"
        if manifest.is_file():
            m=_read_json(manifest)
            if m["signature"]!=protocol["signature"]: raise RuntimeError("E6 manifest protocol mismatch.")
            verify_files(m["files"]); print("E6 is complete; frozen outputs verified.",flush=True); return
        _state(root,protocol,"running",active_run_id=None)
        for spec in protocol["runs"]:
            old=read_result(root,spec,protocol)
            if old and (old["status"]!="FAIL" or not args.retry_failed):
                print(f"[REUSE {old['status']}] {spec['run_id']}",flush=True); continue
            cap=int(args.max_worker_memory_gb*GIB); reserve=int(args.min_free_memory_gb*GIB)
            need_gpu=int(args.min_free_gpu_memory_gb*GIB)
            free=_available_physical_memory_bytes(); gpu=_gpu_free_bytes()
            while free<cap+reserve or gpu<need_gpu:
                _state(root,protocol,"waiting_for_memory",active_run_id=spec["run_id"],
                    available_memory_bytes=free,required_memory_bytes=cap+reserve,
                    available_gpu_memory_bytes=gpu,required_gpu_memory_bytes=need_gpu)
                print(f"[WAIT MEMORY] {spec['run_id']}: RAM {free/GIB:.2f}/{(cap+reserve)/GIB:.2f} GiB, GPU {gpu/GIB:.2f}/{need_gpu/GIB:.2f} GiB free",flush=True)
                time.sleep(10); free=_available_physical_memory_bytes(); gpu=_gpu_free_bytes()
            d=root/"runs"/spec["run_id"]; d.mkdir(parents=True,exist_ok=True)
            if old:
                h=d/"history"; h.mkdir(exist_ok=True); (d/"result.json").replace(h/f"result_{time.time_ns()}.json")
            name=f"Local\\QuantbenchE6-{uuid.uuid4().hex}"
            command=[sys.executable,str(Path(__file__).resolve().parents[2]/"e6_main_qat.py"),
                "--out-dir",str(root),"--worker-run-id",spec["run_id"],"--worker-job-name",name,
                "--max-worker-memory-gb",str(args.max_worker_memory_gb),"--min-free-memory-gb",str(args.min_free_memory_gb),
                "--min-free-gpu-memory-gb",str(args.min_free_gpu_memory_gb)]
            env=os.environ.copy(); tmp=str(Path(__file__).resolve().parents[2]/"results/e6/runtime_tmp"); env["TEMP"]=tmp; env["TMP"]=tmp
            stopped=False; print(f"[WORKER START] {spec['run_id']}",flush=True)
            with (d/"worker.log").open("a",encoding="utf-8") as log:
                log.write(f"\nE6 attempt started {now()}\n"); log.flush()
                with _WindowsMemoryLimitedJob(cap,name) as job:
                    proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,
                        creationflags=_WindowsMemoryLimitedJob.CREATE_SUSPENDED|0x00004000)
                    job.assign_and_resume(proc); last=None
                    while True:
                        try: code=proc.wait(timeout=5); break
                        except subprocess.TimeoutExpired:
                            if _available_physical_memory_bytes()<reserve:
                                stopped=True; job.terminate(); code=proc.wait(); break
                            phase={}
                            try:
                                sp=d/"state.json"
                                if sp.is_file(): phase=_read_json(sp)
                            except (OSError,json.JSONDecodeError): phase={}
                            _state(root,protocol,"running",active_run_id=spec["run_id"],worker_pid=proc.pid,
                                worker_cap_bytes=cap,system_reserve_bytes=reserve,progress=phase)
                            if phase.get("phase")!=last: print(f"[PHASE] {spec['run_id']} {phase.get('phase')}",flush=True); last=phase.get("phase")
                    peak=job.peak_process_memory_bytes()
            usage={"process_id":proc.pid,"exit_code":code,"peak_process_memory_bytes":peak,
                   "worker_cap_bytes":cap,"system_reserve_bytes":reserve,"completed_at":now()}
            _atomic_json(d/"resource_usage.json",usage)
            if stopped:
                _state(root,protocol,"paused_memory_reserve",active_run_id=None,interrupted_run_id=spec["run_id"],resource_usage=usage); return
            result=read_result(root,spec,protocol)
            if result is None:
                tail=(d/"worker.log").read_text(encoding="utf-8",errors="replace")[-1600:]
                result={"experiment":"E6","run_id":spec["run_id"],"pair_id":spec["pair_id"],
                    "dataset":spec["dataset"],"architecture":spec["architecture"],"seed":42,
                    "epoch_budget":spec["epoch_budget"],"signature":digest({"protocol":protocol["signature"],"run":spec["run_id"]}),
                    "status":"FAIL","completed_at":now(),"error":f"Worker exit {code} without result. {tail}"}
                result["content_sha256"]=digest(result); _atomic_json(d/"result.json",result)
            with (root/"records/attempts.jsonl").open("a",encoding="utf-8") as f:
                f.write(json.dumps({"run_id":spec["run_id"],"outcome":result["status"],"exit_code":code,**usage})+"\n")
            print(f"[WORKER EXIT] {spec['run_id']} {result['status']}; peak={peak/GIB:.2f} GiB",flush=True)
            _state(root,protocol,"running",active_run_id=None)
        counts=reports(root,protocol); status="complete_with_failures" if counts["FAIL"] else "complete"
        files=[root/"protocol.json",root/"records/e6_summary.csv",root/"summary.md"]
        for spec in protocol["runs"]:
            r=read_result(root,spec,protocol)
            if r is None: raise RuntimeError(f"Missing E6 result {spec['run_id']}")
            files.append(root/"runs"/spec["run_id"]/"result.json")
            files.extend(Path(x["path"]) for x in r.get("outputs",[]))
        _atomic_json(manifest,{"experiment":"E6","status":status,"completed_at":now(),
            "signature":protocol["signature"],"files":[file_record(p) for p in sorted(set(files),key=str)]})
        _state(root,protocol,status,active_run_id=None); print(f"E6 finished: {counts}",flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",default="data"); p.add_argument("--e2-dir",default="results/e2")
    p.add_argument("--e3-dir",default="results/e3"); p.add_argument("--e5-dir",default="results/e5")
    p.add_argument("--out-dir",default="results/e6")
    p.add_argument("--max-worker-memory-gb",type=float,default=5.)
    p.add_argument("--min-free-memory-gb",type=float,default=5.)
    p.add_argument("--min-free-gpu-memory-gb",type=float,default=4.)
    p.add_argument("--prepare-only",action="store_true"); p.add_argument("--status",action="store_true")
    p.add_argument("--retry-failed",action="store_true")
    p.add_argument("--worker-run-id",help=argparse.SUPPRESS); p.add_argument("--worker-job-name",help=argparse.SUPPRESS)
    return p


def main():
    args=parser().parse_args(); root=Path(args.out_dir)
    if args.status:
        print(json.dumps(_read_json(root/"state.json") if (root/"state.json").is_file()
            else {"status":"prepared" if (root/"protocol.json").is_file() else "not_started"},indent=2)); return
    if min(args.max_worker_memory_gb,args.min_free_memory_gb,args.min_free_gpu_memory_gb)<=0:
        raise ValueError("Memory limits and reserves must be positive.")
    if args.worker_run_id:
        pp=root/"protocol.json"
        if not pp.is_file(): raise RuntimeError("E6 worker has no frozen protocol.")
        protocol=_read_json(pp); spec=next((x for x in protocol["runs"] if x["run_id"]==args.worker_run_id),None)
        if spec is None: raise ValueError("Worker ID is not in the protocol.")
        _verify_worker_job(args.worker_job_name,int(args.max_worker_memory_gb*GIB))
        if _available_physical_memory_bytes()<args.min_free_memory_gb*GIB: raise MemoryError("E6 worker below RAM reserve.")
        _set_low_priority()
        import torch
        torch.set_num_threads(1); torch.set_num_interop_threads(1)
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<args.min_free_gpu_memory_gb*GIB:
            raise MemoryError("E6 worker below the preregistered CUDA memory requirement.")
        d=root/"runs"/spec["run_id"]; d.mkdir(parents=True,exist_ok=True)
        try: worker_run(args,protocol,spec)
        except Exception as err:
            r={"experiment":"E6","run_id":spec["run_id"],"pair_id":spec["pair_id"],
                "dataset":spec["dataset"],"architecture":spec["architecture"],"seed":42,
                "epoch_budget":spec["epoch_budget"],"signature":digest({"protocol":protocol["signature"],"run":spec["run_id"]}),
                "status":"FAIL","completed_at":now(),"error":f"{type(err).__name__}: {str(err)[:500]}"}
            r["content_sha256"]=digest(r); _atomic_json(d/"result.json",r); raise
        return
    protocol=prepare_protocol(args)
    if args.prepare_only: print("E6 protocol prepared (8 runs); no training started.",flush=True); return
    controller(args,protocol)


if __name__=="__main__": main()
