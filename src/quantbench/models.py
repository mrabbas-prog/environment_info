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
