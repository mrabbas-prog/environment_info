#!/usr/bin/env python3
"""
E1 compatibility gate for the PTQ vs QAT quantization benchmark.

For each architecture it checks, in order:
  S1  FP32 model builds and (quickly) fine-tunes on CIFAR
  S2  FP32 ONNX export, and ONNX Runtime (CPU) reproduces the PyTorch outputs
  S3  Static INT8 PTQ with ONNX Runtime (QDQ), per-channel and per-tensor
  S4  QAT (PyTorch FX fake-quant) -> ONNX QDQ export -> ONNX Runtime evaluation

Everything is logged. Failures are NOT hidden or substituted: they go to
failure_log.csv with the exception and versions, so exclusions can be reported.

This is a feasibility gate, not an accuracy experiment. Fine-tuning is only a
few hundred steps, only to give the head non-degenerate logits. Do not report
its accuracies as results. Uses the validation split only; the test set is
never loaded.

Usage
  python e1_compat_gate.py --smoke-test            # random weights, fake data, tiny
  python e1_compat_gate.py                          # full gate, all four models
  python e1_compat_gate.py --models resnet18 efficientnet_b0
"""
import argparse, csv, json, os, platform, subprocess, sys, time, traceback
from collections import Counter

import numpy as np

MODEL_NAMES = ["resnet18", "mobilenet_v2", "shufflenet_v2_x1_0", "efficientnet_b0"]


# --------------------------------------------------------------------------
# Logging helpers
# --------------------------------------------------------------------------
class Logger:
    def __init__(self, out_dir):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.rows, self.failures = [], []

    def row(self, model, stage, status, **metrics):
        r = {"model": model, "stage": stage, "status": status}
        r.update(metrics)
        self.rows.append(r)
        extra = " ".join(f"{k}={v}" for k, v in metrics.items() if k != "note")
        print(f"[{status:<8}] {model:<20} {stage:<24} {extra} {metrics.get('note', '')}")

    def fail(self, model, stage, exc):
        tb = traceback.format_exc().strip().splitlines()
        self.failures.append({
            "model": model, "stage": stage, "error_type": type(exc).__name__,
            "message": str(exc)[:400].replace("\n", " "),
            "traceback_tail": " | ".join(tb[-4:])[:800]})
        self.row(model, stage, "FAIL", note=f"{type(exc).__name__}: {str(exc)[:120]}")

    def save(self, env):
        def write(path, rows):
            if not rows:
                open(path, "w").close(); return
            keys = []
            for r in rows:
                for k in r:
                    if k not in keys: keys.append(k)
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
        write(os.path.join(self.out_dir, "compat_results.csv"), self.rows)
        write(os.path.join(self.out_dir, "failure_log.csv"), self.failures)
        with open(os.path.join(self.out_dir, "env_report.json"), "w") as f:
            json.dump(env, f, indent=2)
        self._summary()

    def _summary(self):
        models = []
        for r in self.rows:
            if r["model"] not in models: models.append(r["model"])
        stages = []
        for r in self.rows:
            if r["stage"] not in stages: stages.append(r["stage"])
        lines = ["# E1 compatibility gate summary", "",
                 "| model | " + " | ".join(stages) + " |", "|---|" + "---|" * len(stages)]
        for m in models:
            cells = []
            for s in stages:
                st = [r["status"] for r in self.rows if r["model"] == m and r["stage"] == s]
                cells.append(st[-1] if st else "-")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines += ["", "Status meanings: PASS, DEGRADED (runs but a check was below its heuristic threshold),",
                  "FAIL (exception, see failure_log.csv), SKIPPED (a prerequisite stage failed or the backend is unavailable)."]
        with open(os.path.join(self.out_dir, "summary.md"), "w") as f:
            f.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------------
# Environment report
# --------------------------------------------------------------------------
def environment_report():
    env = {"python": sys.version.split()[0], "platform": platform.platform(),
           "processor": platform.processor()}
    for pkg in ["numpy", "torch", "torchvision", "torchao", "onnx", "onnxruntime"]:
        try:
            mod = __import__(pkg)
            env[pkg] = getattr(mod, "__version__", "unknown")
        except Exception as e:
            env[pkg] = f"not importable ({type(e).__name__})"
    # CPU flags relevant to INT8 speed (VNNI, AVX-512, AMX, ARM dot product)
    flags = None
    flags_source = "unavailable"
    try:
        if platform.system() == "Linux":
            flags = open("/proc/cpuinfo").read()
            flags_source = "/proc/cpuinfo"
            model = [l.split(":", 1)[1].strip() for l in flags.splitlines() if l.startswith("model name")]
            env["cpu_model"] = model[0] if model else "unknown"
        elif platform.system() == "Darwin":
            flags = subprocess.getoutput("sysctl -a | grep machdep.cpu")
            flags_source = "sysctl"
        elif platform.system() == "Windows":
            import torch
            flags = torch.backends.cpu.get_cpu_capability().upper()
            flags_source = "torch.backends.cpu.get_cpu_capability"
        else:
            env["cpu_model"] = platform.processor()
    except Exception:
        pass
    env["cpu_flags_source"] = flags_source
    if flags_source == "torch.backends.cpu.get_cpu_capability":
        env["cpu_flags"] = {
            "avx2": "AVX2" in flags or "AVX512" in flags,
            "avx512f": True if "AVX512" in flags else None,
            "avx512_vnni": None,
            "avx_vnni": None,
            "amx_int8": None,
            "asimddp": None,
        }
    else:
        env["cpu_flags"] = {f: (f in flags) if flags is not None else None for f in
                            ["avx2", "avx512f", "avx512_vnni", "avx_vnni", "amx_int8", "asimddp"]}
    # Which QAT backends exist in this torch build
    try:
        import torch.ao.quantization.quantize_fx  # noqa: F401
        env["torch_ao_fx_available"] = True
    except Exception as e:
        env["torch_ao_fx_available"] = f"False ({type(e).__name__})"
    try:
        import torch
        env["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["gpu_vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    except Exception:
        pass
    return env


# --------------------------------------------------------------------------
# Data (validation split only; the CIFAR test set is never loaded)
# --------------------------------------------------------------------------
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def load_data(args):
    """Returns uint8 arrays (N,3,32,32): train, val(<=val_n), calib(stratified from train)."""
    rng = np.random.RandomState(args.seed)
    if args.smoke_test:
        n_total, n_val_pool, ncls = 1000, 200, 10
        x = rng.randint(0, 256, (n_total, 32, 32, 3), dtype=np.uint8)
        y = rng.randint(0, ncls, n_total)
    else:
        import torchvision
        ds = torchvision.datasets.CIFAR10(root=args.data_root, train=True, download=True)
        x, y = ds.data, np.array(ds.targets)           # official 50,000 training images
        n_total, n_val_pool, ncls = len(x), 5000, 10   # 45,000 train / 5,000 validation
    perm = rng.permutation(n_total)
    train_idx, val_idx = perm[:n_total - n_val_pool], perm[n_total - n_val_pool:]
    val_idx = val_idx[:args.val_n]
    # stratified calibration subset, drawn from the TRAINING partition
    per_class = max(1, args.calib_n // ncls)
    calib_idx = []
    for c in range(ncls):
        pool = train_idx[y[train_idx] == c]
        calib_idx.extend(rng.choice(pool, size=min(per_class, len(pool)), replace=False))
    calib_idx = np.array(calib_idx)
    to_chw = lambda a: np.ascontiguousarray(a.transpose(0, 3, 1, 2))
    return {"train": (to_chw(x[train_idx]), y[train_idx]),
            "val": (to_chw(x[val_idx]), y[val_idx]),
            "calib": (to_chw(x[calib_idx]), y[calib_idx]), "num_classes": ncls}


def prep_np(x_uint8, res):
    """uint8 (N,3,32,32) -> normalized float32 (N,3,res,res); bilinear resize via torch if present."""
    import torch, torch.nn.functional as F
    t = torch.from_numpy(x_uint8).float() / 255.0
    t = F.interpolate(t, size=(res, res), mode="bilinear", align_corners=False)
    t = (t - torch.from_numpy(IMAGENET_MEAN)) / torch.from_numpy(IMAGENET_STD)
    return t.numpy().astype(np.float32)


# --------------------------------------------------------------------------
# ONNX Runtime stages (torch-free: numpy + onnx + onnxruntime only)
# --------------------------------------------------------------------------
def ort_session(path, optimized_out=None, threads=1):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.log_severity_level = 3  # silence ORT's optimized-model serialization warning
    if optimized_out:
        so.optimized_model_filepath = optimized_out
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def ort_logits(path, batches, threads=1):
    sess = ort_session(path, threads=threads)
    name = sess.get_inputs()[0].name
    return np.concatenate([sess.run(None, {name: b})[0] for b in batches], axis=0)


def top1(logits, y):
    return float((logits.argmax(1) == y).mean())


def agreement(a, b):
    return float((a.argmax(1) == b.argmax(1)).mean())


def op_counts(path):
    import onnx
    m = onnx.load(path)
    return Counter(n.op_type for n in m.graph.node)


def qdq_coverage(path):
    """How many Conv/Gemm/MatMul nodes have BOTH inputs fed by DequantizeLinear (i.e. are quantized)?"""
    import onnx
    m = onnx.load(path)
    producer = {o: n for n in m.graph.node for o in n.output}
    total = quantized = 0
    for n in m.graph.node:
        if n.op_type in ("Conv", "Gemm", "MatMul"):
            total += 1
            ins = [producer.get(i) for i in n.input[:2]]
            if all(p is not None and p.op_type == "DequantizeLinear" for p in ins):
                quantized += 1
    return total, quantized


def ort_quantized_kernels(path, tmp_dir):
    """Load in ORT with graph optimisation and count what the CPU provider will actually execute."""
    opt = os.path.join(tmp_dir, "_ort_optimized.onnx")
    ort_session(path, optimized_out=opt)
    c = op_counts(opt)
    q = sum(v for k, v in c.items() if k in ("QLinearConv", "QLinearMatMul", "ConvInteger", "MatMulInteger", "QGemm"))
    fp = sum(v for k, v in c.items() if k in ("Conv", "Gemm", "MatMul", "FusedConv"))
    return q, fp


class ArrayReader:
    """ORT CalibrationDataReader over pre-processed numpy batches."""
    def __init__(self, input_name, batches):
        self._it = iter([{input_name: b} for b in batches])
    def get_next(self):
        return next(self._it, None)
    # onnxruntime >= 1.18 also calls these on some code paths
    def rewind(self): pass


def make_calib_reader(input_name, batches):
    from onnxruntime.quantization import CalibrationDataReader
    class _R(ArrayReader, CalibrationDataReader):
        pass
    return _R(input_name, batches)


def run_ptq(fp32_path, out_path, calib_batches, per_channel, reduce_range, act_type, tmp_dir):
    """Static INT8 PTQ, QDQ format, MinMax calibration. Returns notes about pre-processing."""
    from onnxruntime.quantization import quantize_static, QuantFormat, QuantType, CalibrationMethod
    notes = []
    src = fp32_path
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process
        pre = os.path.join(tmp_dir, "_preprocessed.onnx")
        quant_pre_process(fp32_path, pre)
        src = pre
    except Exception as e:  # pre-processing is recommended, not required
        notes.append(f"quant_pre_process skipped ({type(e).__name__})")
    import onnxruntime as ort
    input_name = ort.InferenceSession(src, providers=["CPUExecutionProvider"]).get_inputs()[0].name
    reader = make_calib_reader(input_name, calib_batches)
    atype = QuantType.QUInt8 if act_type == "u8" else QuantType.QInt8
    quantize_static(
        src, out_path, reader,
        quant_format=QuantFormat.QDQ,
        per_channel=per_channel,
        reduce_range=reduce_range,
        weight_type=QuantType.QInt8,
        activation_type=atype,
        calibrate_method=CalibrationMethod.MinMax,
    )
    return notes


# --------------------------------------------------------------------------
# PyTorch stages (imports are local so the ONNX Runtime part above is testable alone)
# --------------------------------------------------------------------------
def build_model(name, num_classes, pretrained):
    import torch.nn as nn
    import torchvision.models as tvm
    spec = {
        "resnet18": (tvm.resnet18, "ResNet18_Weights"),
        "mobilenet_v2": (tvm.mobilenet_v2, "MobileNet_V2_Weights"),
        "shufflenet_v2_x1_0": (tvm.shufflenet_v2_x1_0, "ShuffleNet_V2_X1_0_Weights"),
        "efficientnet_b0": (tvm.efficientnet_b0, "EfficientNet_B0_Weights"),
    }[name]
    fn, wname = spec
    weights = getattr(tvm, wname).IMAGENET1K_V1 if pretrained else None
    m = fn(weights=weights)
    if name in ("resnet18", "shufflenet_v2_x1_0"):
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    return m


def torch_logits(model, x_uint8, y, res, device, bs=100):
    import torch
    model.eval().to(device)
    outs = []
    with torch.no_grad():
        for i in range(0, len(x_uint8), bs):
            xb = torch.from_numpy(prep_np(x_uint8[i:i + bs], res)).to(device)
            outs.append(model(xb).float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def train_steps(model, train, res, steps, lr, device, bs):
    import torch, torch.nn.functional as F
    x, y = train
    model.train().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    rng = np.random.RandomState(0)
    for _ in range(steps):
        idx = rng.choice(len(x), size=min(bs, len(x)), replace=False)
        xb = x[idx].copy()
        flip = rng.rand(len(idx)) < 0.5
        xb[flip] = xb[flip][..., ::-1]
        xt = torch.from_numpy(prep_np(np.ascontiguousarray(xb), res)).to(device)
        yt = torch.from_numpy(y[idx]).long().to(device)
        opt.zero_grad()
        F.cross_entropy(model(xt), yt).backward()
        opt.step()
    return model


def export_onnx(model, path, res, opset, dummy_batch=2):
    """Legacy TorchScript exporter first (best fake-quant -> QuantizeLinear/DequantizeLinear support);
    falls back to the default exporter if the dynamo= argument is unsupported."""
    import torch, inspect
    model = model.cpu().eval()
    dummy = torch.randn(dummy_batch, 3, res, res)
    kwargs = dict(input_names=["input"], output_names=["logits"],
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                  opset_version=opset)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(model, dummy, path, **kwargs)
    import onnx
    exported = onnx.load(path)
    initializers = {tensor.name: tensor for tensor in exported.graph.initializer}
    producers = {output: node for node in exported.graph.node for output in node.output}
    for node in exported.graph.node:
        if node.op_type not in ("QuantizeLinear", "DequantizeLinear"):
            continue
        for index in (1, 2):
            if len(node.input) <= index:
                continue
            name = node.input[index]
            while name in producers and producers[name].op_type == "Identity":
                name = producers[name].input[0]
            tensor = initializers.get(name)
            if tensor is None:
                continue
            value = onnx.numpy_helper.to_array(tensor)
            if value.shape == (1,):
                tensor.CopyFrom(onnx.numpy_helper.from_array(value.reshape(()), name=name))
    onnx.checker.check_model(exported)
    onnx.save(exported, path)


def has_sufficient_quantized_kernels(quantized, fp32, min_fraction):
    total = quantized + fp32
    return total > 0 and quantized / total >= min_fraction


def make_qat_model(fp32_model, res):
    """FX graph-mode QAT with ORT-friendly settings: per-channel symmetric int8 weights,
    per-tensor affine uint8 activations."""
    import torch
    from torch.ao.quantization import QConfig, QConfigMapping
    from torch.ao.quantization.fake_quantize import FakeQuantize
    from torch.ao.quantization.observer import MovingAverageMinMaxObserver, MovingAveragePerChannelMinMaxObserver
    from torch.ao.quantization.quantize_fx import prepare_qat_fx
    act = FakeQuantize.with_args(observer=MovingAverageMinMaxObserver, quant_min=0, quant_max=255,
                                 dtype=torch.quint8, qscheme=torch.per_tensor_affine)
    wgt = FakeQuantize.with_args(observer=MovingAveragePerChannelMinMaxObserver, quant_min=-128,
                                 quant_max=127, dtype=torch.qint8, qscheme=torch.per_channel_symmetric, ch_axis=0)
    qmap = QConfigMapping().set_global(QConfig(activation=act, weight=wgt))
    m = fp32_model.cpu().train()
    return prepare_qat_fx(m, qmap, example_inputs=(torch.randn(2, 3, res, res),))


# --------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------
def run_model(name, args, data, log, work_dir):
    import torch
    res = args.resolution
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu_only) else "cpu")
    mdir = os.path.join(work_dir, name)
    os.makedirs(mdir, exist_ok=True)
    xv, yv = data["val"]
    xc, _ = data["calib"]
    val_batches = [prep_np(xv[i:i + 100], res) for i in range(0, len(xv), 100)]
    calib_batches = [prep_np(xc[i:i + 16], res) for i in range(0, len(xc), 16)]
    torch.manual_seed(args.seed)

    # ---- S1: FP32 build + short fine-tune ---------------------------------
    stage = "S1_fp32_build"
    try:
        t0 = time.time()
        model = build_model(name, data["num_classes"], pretrained=not args.smoke_test)
        steps = 5 if args.smoke_test else args.finetune_steps
        train_steps(model, data["train"], res, steps, 0.01, device, args.batch_size)
        fp32_logits = torch_logits(model, xv, yv, res, device)
        n_params = sum(p.numel() for p in model.parameters())
        log.row(name, stage, "PASS", val_acc=round(top1(fp32_logits, yv), 4), params=n_params,
                time_s=round(time.time() - t0, 1), device=str(device),
                note="short fine-tune only; not a reported result")
    except Exception as e:
        log.fail(name, stage, e)
        for s in ("S2_fp32_onnx", "S3_ptq_channel", "S3_ptq_tensor", "S4_qat_onnx"):
            log.row(name, s, "SKIPPED", note="S1 failed")
        return
    model_cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # ---- S2: FP32 ONNX export + ORT agreement -----------------------------
    stage = "S2_fp32_onnx"
    fp32_onnx = os.path.join(mdir, "fp32.onnx")
    s2_ok = False
    try:
        export_onnx(model, fp32_onnx, res, args.opset)
        ort_fp32 = ort_logits(fp32_onnx, val_batches)
        agree = agreement(ort_fp32, fp32_logits)
        diff = float(np.abs(ort_fp32 - fp32_logits).max())
        status = "PASS" if agree >= args.agree_fp32 else "DEGRADED"
        log.row(name, stage, status, top1_agreement_vs_torch=round(agree, 4), max_abs_logit_diff=round(diff, 5),
                onnx_bytes=os.path.getsize(fp32_onnx), ort_val_acc=round(top1(ort_fp32, yv), 4))
        s2_ok = True
    except Exception as e:
        log.fail(name, stage, e)

    # ---- S3: static INT8 PTQ (ONNX Runtime, QDQ) --------------------------
    for gran in args.ptq_granularities:
        stage = f"S3_ptq_{gran}"
        if not s2_ok:
            log.row(name, stage, "SKIPPED", note="S2 failed"); continue
        try:
            t0 = time.time()
            out = os.path.join(mdir, f"ptq_{gran}.onnx")
            notes = run_ptq(fp32_onnx, out, calib_batches, per_channel=(gran == "channel"),
                            reduce_range=args.reduce_range, act_type=args.act_type, tmp_dir=mdir)
            cal_time = time.time() - t0
            lg = ort_logits(out, val_batches)
            tot, qn = qdq_coverage(out)
            qk, fpk = ort_quantized_kernels(out, mdir)
            agree = agreement(lg, ort_fp32)
            ok = ((qn >= args.min_quant_fraction * max(tot, 1))
                  and has_sufficient_quantized_kernels(qk, fpk, args.min_quant_fraction)
                  and agree >= args.agree_ptq)
            log.row(name, stage, "PASS" if ok else "DEGRADED",
                    val_acc=round(top1(lg, yv), 4), top1_agreement_vs_fp32=round(agree, 4),
                    conv_gemm_total=tot, conv_gemm_quantized=qn,
                    ort_quantized_kernels=qk, ort_fp32_kernels=fpk,
                    onnx_bytes=os.path.getsize(out), calib_time_s=round(cal_time, 1),
                    note="; ".join(notes + [f"act={args.act_type}", f"reduce_range={args.reduce_range}"]))
        except Exception as e:
            log.fail(name, stage, e)

    # ---- S4: QAT -> ONNX QDQ -> ORT --------------------------------------
    stage = "S4_qat_onnx"
    try:
        import torch.ao.quantization.quantize_fx  # noqa: F401
    except Exception as e:
        log.row(name, stage, "SKIPPED", note=f"torch.ao FX QAT unavailable in this torch build ({type(e).__name__}); "
                f"pin an earlier torch or add a torchao PT2E QAT backend")
        return
    try:
        t0 = time.time()
        fresh = build_model(name, data["num_classes"], pretrained=False)
        fresh.load_state_dict(model_cpu_state)           # the SAME FP32 checkpoint as S1
        qat = make_qat_model(fresh, res)
        qsteps = 5 if args.smoke_test else args.qat_steps
        train_steps(qat, data["train"], res, qsteps, 0.001, device, args.batch_size)
        qat.apply(torch.ao.quantization.disable_observer)
        qat = qat.cpu().eval()
        qat_time = time.time() - t0
        fake_logits = torch_logits(qat, xv, yv, res, torch.device("cpu"))
        qat_onnx = os.path.join(mdir, "qat_qdq.onnx")
        export_onnx(qat, qat_onnx, res, args.opset)
        lg = ort_logits(qat_onnx, val_batches)
        tot, qn = qdq_coverage(qat_onnx)
        qk, fpk = ort_quantized_kernels(qat_onnx, mdir)
        agree = agreement(lg, fake_logits)
        ok = ((qn >= args.min_quant_fraction * max(tot, 1))
              and has_sufficient_quantized_kernels(qk, fpk, args.min_quant_fraction)
              and agree >= args.agree_qat)
        log.row(name, stage, "PASS" if ok else "DEGRADED",
                fake_quant_val_acc=round(top1(fake_logits, yv), 4), ort_val_acc=round(top1(lg, yv), 4),
                top1_agreement_ort_vs_fakequant=round(agree, 4),
                conv_gemm_total=tot, conv_gemm_quantized=qn,
                ort_quantized_kernels=qk, ort_fp32_kernels=fpk,
                onnx_bytes=os.path.getsize(qat_onnx), qat_time_s=round(qat_time, 1),
                note="QAT steps are a gate-only budget; see fake_quant vs ort accuracy gap")
    except Exception as e:
        log.fail(name, stage, e)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out-dir", default="./results/e1")
    ap.add_argument("--resolution", type=int, default=224, help="Input resolution decision is still open; 224 is the pretrained default")
    ap.add_argument("--val-n", type=int, default=1000)
    ap.add_argument("--calib-n", type=int, default=128)
    ap.add_argument("--finetune-steps", type=int, default=150)
    ap.add_argument("--qat-steps", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--ptq-granularities", nargs="+", default=["channel", "tensor"], choices=["channel", "tensor"])
    ap.add_argument("--act-type", choices=["u8", "s8"], default="u8", help="activation type for ORT PTQ (U8S8 vs S8S8)")
    ap.add_argument("--reduce-range", action="store_true", help="ORT reduce_range (7-bit); see the non-VNNI saturation note")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--smoke-test", action="store_true", help="random weights, synthetic data, tiny budget")
    # Heuristic pass thresholds. They are gate criteria, not scientific results; report them if used.
    ap.add_argument("--agree-fp32", type=float, default=0.99)
    ap.add_argument("--agree-ptq", type=float, default=0.90)
    ap.add_argument("--agree-qat", type=float, default=0.90)
    ap.add_argument("--min-quant-fraction", type=float, default=0.90)
    args = ap.parse_args()
    if args.smoke_test:
        args.resolution = min(args.resolution, 64)
        args.val_n, args.calib_n = min(args.val_n, 200), min(args.calib_n, 50)

    log = Logger(args.out_dir)
    env = environment_report()
    env["args"] = vars(args)
    print(json.dumps({k: env[k] for k in env if k != "args"}, indent=2))
    data = load_data(args)
    work_dir = os.path.join(args.out_dir, "artifacts")
    for name in args.models:
        print(f"\n===== {name} =====")
        try:
            run_model(name, args, data, log, work_dir)
        except Exception as e:  # never let one model stop the gate
            log.fail(name, "unexpected", e)
    log.save(env)
    print(f"\nWrote results to {args.out_dir}/ (compat_results.csv, failure_log.csv, env_report.json, summary.md)")


if __name__ == "__main__":
    main()
