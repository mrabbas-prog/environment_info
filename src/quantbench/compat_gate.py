#!/usr/bin/env python3
"""Run the E1 PTQ/QAT compatibility gate across supported models."""
import argparse
import json
import os
import time

import numpy as np

from .data import load_compat_data, prep_np
from .evaluation import agreement, top1, torch_logits
from .models import MODEL_NAMES, build_model, make_qat_model
from .onnx_utils import (
    export_onnx,
    has_sufficient_quantized_kernels,
    ort_logits,
    ort_quantized_kernels,
    qdq_coverage,
    run_ptq,
)
from .reporting import Logger, environment_report
from .training import train_steps


def run_model(name, args, data, log, work_dir):
    import torch

    resolution = args.resolution
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu_only else "cpu"
    )
    model_dir = os.path.join(work_dir, name)
    os.makedirs(model_dir, exist_ok=True)
    val_images, val_labels = data["val"]
    calib_images, _ = data["calib"]
    val_batches = [
        prep_np(val_images[start:start + 100], resolution)
        for start in range(0, len(val_images), 100)
    ]
    calib_batches = [
        prep_np(calib_images[start:start + 16], resolution)
        for start in range(0, len(calib_images), 16)
    ]
    torch.manual_seed(args.seed)

    stage = "S1_fp32_build"
    try:
        started = time.time()
        model = build_model(
            name, data["num_classes"], pretrained=not args.smoke_test
        )
        steps = 5 if args.smoke_test else args.finetune_steps
        train_steps(
            model, data["train"], resolution, steps, 0.01,
            device, args.batch_size,
        )
        fp32_logits = torch_logits(
            model, val_images, resolution, device
        )
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        log.row(
            name, stage, "PASS",
            val_acc=round(top1(fp32_logits, val_labels), 4),
            params=parameter_count,
            time_s=round(time.time() - started, 1),
            device=str(device),
            note="short fine-tune only; not a reported result",
        )
    except Exception as error:
        log.fail(name, stage, error)
        for skipped_stage in (
            "S2_fp32_onnx",
            "S3_ptq_channel",
            "S3_ptq_tensor",
            "S4_qat_onnx",
        ):
            log.row(name, skipped_stage, "SKIPPED", note="S1 failed")
        return
    model_cpu_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }

    stage = "S2_fp32_onnx"
    fp32_onnx = os.path.join(model_dir, "fp32.onnx")
    s2_ok = False
    try:
        export_onnx(model, fp32_onnx, resolution, args.opset)
        ort_fp32 = ort_logits(fp32_onnx, val_batches)
        agreement_score = agreement(ort_fp32, fp32_logits)
        max_logit_diff = float(np.abs(ort_fp32 - fp32_logits).max())
        status = "PASS" if agreement_score >= args.agree_fp32 else "DEGRADED"
        log.row(
            name, stage, status,
            top1_agreement_vs_torch=round(agreement_score, 4),
            max_abs_logit_diff=round(max_logit_diff, 5),
            onnx_bytes=os.path.getsize(fp32_onnx),
            ort_val_acc=round(top1(ort_fp32, val_labels), 4),
        )
        s2_ok = True
    except Exception as error:
        log.fail(name, stage, error)

    for granularity in args.ptq_granularities:
        stage = f"S3_ptq_{granularity}"
        if not s2_ok:
            log.row(name, stage, "SKIPPED", note="S2 failed")
            continue
        try:
            started = time.time()
            output_path = os.path.join(
                model_dir, f"ptq_{granularity}.onnx"
            )
            notes = run_ptq(
                fp32_onnx,
                output_path,
                calib_batches,
                per_channel=(granularity == "channel"),
                reduce_range=args.reduce_range,
                act_type=args.act_type,
                tmp_dir=model_dir,
            )
            calibration_time = time.time() - started
            logits = ort_logits(output_path, val_batches)
            total, qdq_quantized = qdq_coverage(output_path)
            runtime_quantized, runtime_fp32 = ort_quantized_kernels(
                output_path, model_dir
            )
            agreement_score = agreement(logits, ort_fp32)
            passed = (
                qdq_quantized
                >= args.min_quant_fraction * max(total, 1)
                and has_sufficient_quantized_kernels(
                    runtime_quantized, runtime_fp32,
                    args.min_quant_fraction,
                )
                and agreement_score >= args.agree_ptq
            )
            log.row(
                name, stage, "PASS" if passed else "DEGRADED",
                val_acc=round(top1(logits, val_labels), 4),
                top1_agreement_vs_fp32=round(agreement_score, 4),
                conv_gemm_total=total,
                conv_gemm_quantized=qdq_quantized,
                ort_quantized_kernels=runtime_quantized,
                ort_fp32_kernels=runtime_fp32,
                onnx_bytes=os.path.getsize(output_path),
                calib_time_s=round(calibration_time, 1),
                note="; ".join(
                    notes + [
                        f"act={args.act_type}",
                        f"reduce_range={args.reduce_range}",
                    ]
                ),
            )
        except Exception as error:
            log.fail(name, stage, error)

    stage = "S4_qat_onnx"
    try:
        import importlib

        importlib.import_module("torch.ao.quantization.quantize_fx")
    except Exception as error:
        log.row(
            name, stage, "SKIPPED",
            note=(
                "torch.ao FX QAT unavailable in this torch build "
                f"({type(error).__name__}); pin an earlier torch or add a "
                "torchao PT2E QAT backend"
            ),
        )
        return
    try:
        started = time.time()
        fresh_model = build_model(name, data["num_classes"], pretrained=False)
        fresh_model.load_state_dict(model_cpu_state)
        qat_model = make_qat_model(fresh_model, resolution)
        qat_steps = 5 if args.smoke_test else args.qat_steps
        train_steps(
            qat_model, data["train"], resolution, qat_steps, 0.001,
            device, args.batch_size,
        )
        qat_model.apply(torch.ao.quantization.disable_observer)
        qat_model = qat_model.cpu().eval()
        qat_time = time.time() - started
        fake_logits = torch_logits(
            qat_model, val_images, resolution, torch.device("cpu")
        )
        qat_onnx = os.path.join(model_dir, "qat_qdq.onnx")
        export_onnx(qat_model, qat_onnx, resolution, args.opset)
        logits = ort_logits(qat_onnx, val_batches)
        total, qdq_quantized = qdq_coverage(qat_onnx)
        runtime_quantized, runtime_fp32 = ort_quantized_kernels(
            qat_onnx, model_dir
        )
        agreement_score = agreement(logits, fake_logits)
        passed = (
            qdq_quantized >= args.min_quant_fraction * max(total, 1)
            and has_sufficient_quantized_kernels(
                runtime_quantized, runtime_fp32, args.min_quant_fraction
            )
            and agreement_score >= args.agree_qat
        )
        log.row(
            name, stage, "PASS" if passed else "DEGRADED",
            fake_quant_val_acc=round(top1(fake_logits, val_labels), 4),
            ort_val_acc=round(top1(logits, val_labels), 4),
            top1_agreement_ort_vs_fakequant=round(agreement_score, 4),
            conv_gemm_total=total,
            conv_gemm_quantized=qdq_quantized,
            ort_quantized_kernels=runtime_quantized,
            ort_fp32_kernels=runtime_fp32,
            onnx_bytes=os.path.getsize(qat_onnx),
            qat_time_s=round(qat_time, 1),
            note="QAT steps are a gate-only budget; see fake_quant vs ort accuracy gap",
        )
    except Exception as error:
        log.fail(name, stage, error)


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--out-dir", default="./results/e1")
    parser.add_argument(
        "--resolution", type=int, default=224,
        help="Input resolution decision is still open; 224 is the pretrained default",
    )
    parser.add_argument("--val-n", type=int, default=1000)
    parser.add_argument("--calib-n", type=int, default=128)
    parser.add_argument("--finetune-steps", type=int, default=150)
    parser.add_argument("--qat-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--ptq-granularities", nargs="+", default=["channel", "tensor"],
        choices=["channel", "tensor"],
    )
    parser.add_argument(
        "--act-type", choices=["u8", "s8"], default="u8",
        help="activation type for ORT PTQ (U8S8 vs S8S8)",
    )
    parser.add_argument(
        "--reduce-range", action="store_true",
        help="ORT reduce_range (7-bit); see the non-VNNI saturation note",
    )
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="random weights, synthetic data, tiny budget",
    )
    parser.add_argument("--agree-fp32", type=float, default=0.99)
    parser.add_argument("--agree-ptq", type=float, default=0.90)
    parser.add_argument("--agree-qat", type=float, default=0.90)
    parser.add_argument("--min-quant-fraction", type=float, default=0.90)
    return parser


def main():
    args = build_parser().parse_args()
    if args.smoke_test:
        args.resolution = min(args.resolution, 64)
        args.val_n = min(args.val_n, 200)
        args.calib_n = min(args.calib_n, 50)

    log = Logger(args.out_dir)
    environment = environment_report()
    environment["args"] = vars(args)
    print(json.dumps(
        {key: value for key, value in environment.items() if key != "args"},
        indent=2,
    ))
    data = load_compat_data(args)
    work_dir = os.path.join(args.out_dir, "artifacts")
    for name in args.models:
        print(f"\n===== {name} =====")
        try:
            run_model(name, args, data, log, work_dir)
        except Exception as error:
            log.fail(name, "unexpected", error)
    log.save(environment)
    print(
        f"\nWrote results to {args.out_dir}/ "
        "(compat_results.csv, failure_log.csv, env_report.json, summary.md)"
    )


if __name__ == "__main__":
    main()
