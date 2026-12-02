"""Supported torchvision model construction and QAT model preparation."""
MODEL_NAMES = [
    "resnet18",
    "mobilenet_v2",
    "shufflenet_v2_x1_0",
    "efficientnet_b0",
]


def build_model(name, num_classes, pretrained, cifar_stem=False):
    import torch.nn as nn
    import torchvision.models as tvm

    if cifar_stem and pretrained:
        raise ValueError("CIFAR stems require training from scratch.")

    spec = {
        "resnet18": (tvm.resnet18, "ResNet18_Weights"),
        "mobilenet_v2": (tvm.mobilenet_v2, "MobileNet_V2_Weights"),
        "shufflenet_v2_x1_0": (tvm.shufflenet_v2_x1_0, "ShuffleNet_V2_X1_0_Weights"),
        "efficientnet_b0": (tvm.efficientnet_b0, "EfficientNet_B0_Weights"),
    }[name]
    constructor, weights_name = spec
    weights = getattr(tvm, weights_name).IMAGENET1K_V1 if pretrained else None
    model = constructor(weights=weights)
    if cifar_stem:
        if name == "resnet18":
            model.conv1 = nn.Conv2d(
                3, 64, kernel_size=3, stride=1, padding=1, bias=False
            )
            model.maxpool = nn.Identity()
        elif name == "mobilenet_v2":
            model.features[0][0].stride = (1, 1)
        elif name == "shufflenet_v2_x1_0":
            model.conv1[0].stride = (1, 1)
            model.maxpool = nn.Identity()
        elif name == "efficientnet_b0":
            model.features[0][0].stride = (1, 1)
    if name in ("resnet18", "shufflenet_v2_x1_0"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        model.classifier[-1] = nn.Linear(
            model.classifier[-1].in_features, num_classes
        )
    return model


def make_qat_model(fp32_model, resolution):
    """Prepare FX graph-mode QAT with ORT-friendly quantization settings."""
    import torch
    from torch.ao.quantization import QConfig, QConfigMapping
    from torch.ao.quantization.fake_quantize import FakeQuantize
    from torch.ao.quantization.observer import (
        MovingAverageMinMaxObserver,
        MovingAveragePerChannelMinMaxObserver,
    )
    from torch.ao.quantization.quantize_fx import prepare_qat_fx

    activation = FakeQuantize.with_args(
        observer=MovingAverageMinMaxObserver,
        quant_min=0,
        quant_max=255,
        dtype=torch.quint8,
        qscheme=torch.per_tensor_affine,
    )
    weight = FakeQuantize.with_args(
        observer=MovingAveragePerChannelMinMaxObserver,
        quant_min=-128,
        quant_max=127,
        dtype=torch.qint8,
        qscheme=torch.per_channel_symmetric,
        ch_axis=0,
    )
    qconfig = QConfigMapping().set_global(
        QConfig(activation=activation, weight=weight)
    )
    model = fp32_model.cpu().train()
    return prepare_qat_fx(
        model, qconfig,
        example_inputs=(torch.randn(2, 3, resolution, resolution),),
    )


def prepare_qat_eval_model(qat_model):
    """Make a deterministic evaluation copy of an FX QAT training graph."""
    import copy
    import torch
    from torchvision.ops import stochastic_depth

    model = copy.deepcopy(qat_model).cpu().eval()
    model.apply(torch.ao.quantization.disable_observer)
    for node in model.graph.nodes:
        if node.op == "call_function" and node.target is stochastic_depth:
            args = list(node.args)
            if len(args) >= 4:
                args[3] = False
                node.args = tuple(args)
            else:
                node.kwargs = dict(node.kwargs, training=False)
    model.recompile()
    return model


def make_qat_inference_model(qat_model):
    """Fold QAT batch norms and export learned quantizers as ONNX QDQ.

    Work on a copy so the trained fake-quant checkpoint remains unchanged.
    Reference conversion folds batch norms; ONNX-compatible weight fake-quant
    operators preserve learned per-channel scales without recalibration.
    """
    import torch
    import torch.nn.functional as F
    from torch.ao.nn.quantized.reference.modules.utils import ReferenceQuantizedModule
    from torch.ao.quantization.quantize_fx import convert_to_reference_fx

    model = convert_to_reference_fx(prepare_qat_eval_model(qat_model))

    class ExportWeightQDQ(torch.nn.Module):
        def __init__(self, reference):
            super().__init__()
            if reference.weight_dtype != torch.qint8:
                raise ValueError("QAT inference export requires signed INT8 weights.")
            self.weight = reference.weight
            self.bias = reference.bias
            self.register_buffer("scale", reference.weight_scale)
            self.register_buffer("zero_point", reference.weight_zero_point.to(torch.int32))
            self.axis = reference.weight_axis_int
            self.qscheme = reference.weight_qscheme
            self.is_conv = isinstance(reference, torch.nn.Conv2d)
            if self.is_conv:
                if reference.padding_mode != "zeros":
                    raise ValueError("Only zero-padded Conv2d export is supported.")
                self.stride = reference.stride
                self.padding = reference.padding
                self.dilation = reference.dilation
                self.groups = reference.groups

        def forward(self, inputs):
            if self.qscheme == torch.per_channel_affine:
                weight = torch.fake_quantize_per_channel_affine(
                    self.weight, self.scale, self.zero_point,
                    self.axis, -128, 127,
                )
            elif self.qscheme == torch.per_tensor_affine:
                weight = torch.fake_quantize_per_tensor_affine(
                    self.weight, float(self.scale),
                    int(self.zero_point), -128, 127,
                )
            else:
                raise ValueError(f"Unsupported weight qscheme: {self.qscheme}")
            if self.is_conv:
                return F.conv2d(inputs, weight, self.bias, self.stride,
                                self.padding, self.dilation, self.groups)
            return F.linear(inputs, weight, self.bias)

    def replace_weights(parent):
        for name, child in list(parent.named_children()):
            if isinstance(child, ReferenceQuantizedModule):
                if not isinstance(child, (torch.nn.Conv2d, torch.nn.Linear)):
                    raise ValueError(f"Unsupported reference module: {type(child)}")
                setattr(parent, name, ExportWeightQDQ(child))
            else:
                replace_weights(child)

    replace_weights(model)
    return model.eval()
