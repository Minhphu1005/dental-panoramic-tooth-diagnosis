"""ResNet-18 architecture implemented from scratch in PyTorch (TV2).

Reference:
    He et al., "Deep Residual Learning for Image Recognition", CVPR 2016
    (arXiv:1512.03385).

Design notes for 1-channel 224x224 dental tooth crops (5 classes):
- Stem: Conv2d(1 -> 64, 7x7, stride=2, padding=3, bias=False) + BN + ReLU + MaxPool(3x3, s=2, p=1)
- 4 residual stages with [2, 2, 2, 2] BasicBlocks and channel widths [64, 128, 256, 512]
- Projection shortcut (1x1 conv, stride=2 + BN) when spatial resolution or channel count changes
- Global Average Pooling -> Linear(512, num_classes)
- Total parameters for (in_channels=1, num_classes=5): 11,172,805 (matches CHECKLIST.md TV2.2)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models import register_model


class BasicBlock(nn.Module):
    """Standard 2-layer 3x3 residual block used in ResNet-18 and ResNet-34."""

    expansion: int = 1

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        use_skip: bool = True,
    ) -> None:
        super().__init__()
        self.use_skip = use_skip

        self.conv1 = nn.Conv2d(
            in_planes,
            planes,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            planes,
            planes,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.use_skip:
            if self.downsample is not None:
                identity = self.downsample(x)
            out = out + identity

        out = self.relu(out)
        return out


class ResNet18(nn.Module):
    """ResNet-18 implemented from scratch with random Kaiming initialization."""

    def __init__(
        self,
        num_classes: int = 5,
        in_channels: int = 1,
        use_skip: bool = True,
        dropout: float = 0.0,
        **_: object,
    ) -> None:
        super().__init__()
        self.in_planes = 64
        self.use_skip = use_skip

        # Stem: 224x224 -> 112x112 -> 56x56
        self.conv1 = nn.Conv2d(
            in_channels,
            self.in_planes,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(self.in_planes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 4 stages x 2 BasicBlocks: 56x56 -> 56x56 -> 28x28 -> 14x14 -> 7x7
        self.layer1 = self._make_layer(planes=64, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(planes=128, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(planes=256, num_blocks=2, stride=2)
        self.layer4 = self._make_layer(planes=512, num_blocks=2, stride=2)

        # Classification head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

        self._init_weights()

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        downsample: nn.Module | None = None
        if self.use_skip and (stride != 1 or self.in_planes != planes * BasicBlock.expansion):
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_planes,
                    planes * BasicBlock.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * BasicBlock.expansion),
            )

        layers: list[nn.Module] = [
            BasicBlock(
                in_planes=self.in_planes,
                planes=planes,
                stride=stride,
                downsample=downsample,
                use_skip=self.use_skip,
            )
        ]
        self.in_planes = planes * BasicBlock.expansion
        for _ in range(1, num_blocks):
            layers.append(
                BasicBlock(
                    in_planes=self.in_planes,
                    planes=planes,
                    stride=1,
                    downsample=None,
                    use_skip=self.use_skip,
                )
            )
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


@register_model("resnet18")
def build_resnet18(num_classes: int = 5, in_channels: int = 1, **kwargs: object) -> nn.Module:
    return ResNet18(num_classes=num_classes, in_channels=in_channels, use_skip=True, **kwargs)


@register_model("resnet18_noskip")
def build_resnet18_noskip(
    num_classes: int = 5,
    in_channels: int = 1,
    **kwargs: object,
) -> nn.Module:
    return ResNet18(num_classes=num_classes, in_channels=in_channels, use_skip=False, **kwargs)


__all__ = ["BasicBlock", "ResNet18", "build_resnet18", "build_resnet18_noskip"]
