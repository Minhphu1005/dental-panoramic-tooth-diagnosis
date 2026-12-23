"""MobileNetV2 (Sandler et al. 2018), tự cài đặt cho ảnh crop răng."""

from __future__ import annotations

import torch
import torch.nn as nn

from models import register_model


def _make_divisible(v: float, divisor: int = 8) -> int:
    """Làm tròn số kênh về bội của 8, không để giảm quá 10%."""
    new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def conv_bn_relu(in_ch: int, out_ch: int, kernel: int = 3, stride: int = 1, groups: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel, stride, (kernel - 1) // 2, groups=groups, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU6(inplace=True),
    )


class InvertedResidual(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, expand: int) -> None:
        super().__init__()
        hidden = in_ch * expand
        self.use_skip = stride == 1 and in_ch == out_ch

        layers: list[nn.Module] = []
        if expand != 1:
            layers.append(conv_bn_relu(in_ch, hidden, kernel=1))  # expand
        layers += [
            conv_bn_relu(hidden, hidden, stride=stride, groups=hidden),  # depthwise
            nn.Conv2d(hidden, out_ch, 1, bias=False),  # project, không ReLU
            nn.BatchNorm2d(out_ch),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_skip else out


class MobileNetV2(nn.Module):
    # t: hệ số mở rộng, c: kênh ra, n: số block, s: stride của block đầu (Table 2)
    CONFIG = [
        (1, 16, 1, 1),
        (6, 24, 2, 2),
        (6, 32, 3, 2),
        (6, 64, 4, 2),
        (6, 96, 3, 1),
        (6, 160, 3, 2),
        (6, 320, 1, 1),
    ]

    def __init__(self, num_classes: int = 5, in_channels: int = 1, width_mult: float = 1.0) -> None:
        super().__init__()
        in_ch = _make_divisible(32 * width_mult)
        last_ch = _make_divisible(1280 * max(1.0, width_mult))

        layers: list[nn.Module] = [conv_bn_relu(in_channels, in_ch, stride=2)]
        for t, c, n, s in self.CONFIG:
            out_ch = _make_divisible(c * width_mult)
            for i in range(n):
                layers.append(InvertedResidual(in_ch, out_ch, s if i == 0 else 1, t))
                in_ch = out_ch
        layers.append(conv_bn_relu(in_ch, last_ch, kernel=1))

        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(last_ch, num_classes))
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.features(x))
        return self.classifier(torch.flatten(x, 1))


@register_model("mobilenetv2", "mobilenet_v2")
def build_mobilenetv2(num_classes: int = 5, in_channels: int = 1, width_mult: float = 1.0, **kwargs) -> nn.Module:
    if kwargs.get("pretrained"):
        raise ValueError("MobileNetV2 tự viết không có trọng số pretrained.")
    return MobileNetV2(num_classes, in_channels, width_mult)


@register_model("mobilenetv2_050")
def build_mobilenetv2_050(num_classes: int = 5, in_channels: int = 1, **kwargs) -> nn.Module:
    return build_mobilenetv2(num_classes, in_channels, width_mult=0.5, **kwargs)
