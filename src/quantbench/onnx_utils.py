"""ONNX export, quantization, and ONNX Runtime evaluation helpers."""
import os
from collections import Counter

import numpy as np


def ort_session(path, optimized_out=None, threads=1, low_memory=False):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.log_severity_level = 3
    if low_memory:
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
    if optimized_out:
        options.optimized_model_filepath = optimized_out
    return ort.InferenceSession(
        path, options, providers=["CPUExecutionProvider"]
    )


def ort_logits(path, batches, threads=1, low_memory=False):
    session = ort_session(path, threads=threads, low_memory=low_memory)
    input_name = session.get_inputs()[0].name
    return np.concatenate(
        [session.run(None, {input_name: batch})[0] for batch in batches],
        axis=0,
    )


def op_counts(path):
    import onnx

    model = onnx.load(path)
    return Counter(node.op_type for node in model.graph.node)


def qdq_coverage(path):
    """Count Conv/Gemm/MatMul nodes with both inputs fed by DequantizeLinear."""
    import onnx

    model = onnx.load(path)
    producer = {
        output: node for node in model.graph.node for output in node.output
    }
    total = quantized = 0
    for node in model.graph.node:
        if node.op_type in ("Conv", "Gemm", "MatMul"):
            total += 1
            inputs = [producer.get(name) for name in node.input[:2]]
            if all(item is not None and item.op_type == "DequantizeLinear" for item in inputs):
                quantized += 1
    return total, quantized


def ort_quantized_kernels(path, tmp_dir, low_memory=False):
    """Count quantized and FP32 kernels in ONNX Runtime's optimized graph."""
    optimized_path = os.path.join(tmp_dir, "_ort_optimized.onnx")
    ort_session(path, optimized_out=optimized_path, low_memory=low_memory)
    counts = op_counts(optimized_path)
    quantized = sum(
        count for op, count in counts.items()
        if op in ("QLinearConv", "QLinearMatMul", "ConvInteger", "MatMulInteger", "QGemm")
    )
    fp32 = sum(
        count for op, count in counts.items()
        if op in ("Conv", "Gemm", "MatMul", "FusedConv")
    )
    return quantized, fp32


class ArrayReader:
    """ONNX Runtime calibration reader over preprocessed NumPy batches."""
    def __init__(self, input_name, batches):
        self._input_name = input_name
        self._batches = batches
        self.rewind()

    def get_next(self):
        batch = next(self._it, None)
        if batch is None:
            return None
        return {self._input_name: batch}

    def rewind(self):
        batches = self._batches() if callable(self._batches) else self._batches
        self._it = iter(batches)


def make_calib_reader(input_name, batches):
    from onnxruntime.quantization import CalibrationDataReader

    class Reader(ArrayReader, CalibrationDataReader):
        pass

    return Reader(input_name, batches)


def run_ptq(
    fp32_path, out_path, calib_batches, per_channel, reduce_range,
    act_type, tmp_dir, calibrate_method="MinMax",
):
    """Run static INT8 QDQ PTQ with the selected ORT calibration method."""
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    notes = []
    source_path = fp32_path
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process

        preprocessed_path = os.path.join(tmp_dir, "_preprocessed.onnx")
        quant_pre_process(fp32_path, preprocessed_path)
        source_path = preprocessed_path
    except Exception as error:
        notes.append(f"quant_pre_process skipped ({type(error).__name__})")

    input_name = ort_session(source_path, threads=1).get_inputs()[0].name
    reader = make_calib_reader(input_name, calib_batches)
    activation_type = QuantType.QUInt8 if act_type == "u8" else QuantType.QInt8
    method_by_name = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
    }
    try:
        calibration_method = method_by_name[calibrate_method.lower()]
    except (AttributeError, KeyError) as error:
        raise ValueError(
            f"Unsupported calibration method: {calibrate_method!r}"
        ) from error
    quantize_static(
        source_path,
        out_path,
        reader,
        quant_format=QuantFormat.QDQ,
        per_channel=per_channel,
        reduce_range=reduce_range,
        weight_type=QuantType.QInt8,
        activation_type=activation_type,
        calibrate_method=calibration_method,
    )
    return notes


def export_onnx(model, path, resolution, opset, dummy_batch=2):
    """Export a model and scalarize one-element quantization parameters."""
    import inspect
    import onnx
    import torch

    model = model.cpu().eval()
    dummy = torch.randn(dummy_batch, 3, resolution, resolution)
    kwargs = {
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {"input": {0: "batch"}, "logits": {0: "batch"}},
        "opset_version": opset,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(model, dummy, path, **kwargs)

    exported = onnx.load(path)
    initializers = {tensor.name: tensor for tensor in exported.graph.initializer}
    producers = {
        output: node for node in exported.graph.node for output in node.output
    }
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
            if tensor is not None:
                value = onnx.numpy_helper.to_array(tensor)
                if value.shape == (1,):
                    tensor.CopyFrom(
                        onnx.numpy_helper.from_array(value.reshape(()), name=name)
                    )
    onnx.checker.check_model(exported)
    onnx.save(exported, path)


def has_sufficient_quantized_kernels(quantized, fp32, min_fraction):
    total = quantized + fp32
    return total > 0 and quantized / total >= min_fraction
