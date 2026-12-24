"""DenseNet-121 (Huang et al. 2017), tự cài đặt cho ảnh crop răng 1x224x224, 5 lớp.

Giữ như bản gốc (Table 1, k = 32): conv 7x7 -> max pool -> 4 dense block [6, 12, 24, 16] xen 3 transition
(conv 1x1 giảm nửa số kênh, avg pool 2x2) -> BN -> ReLU -> global average pool -> Linear 1024 -> output.
Mỗi dense layer là bottleneck BN-ReLU-Conv 1x1 (4k kênh) -> BN-ReLU-Conv 3x3 (k kênh).

Thay đổi so với bản gốc:
1. Input mặc định 1 kênh (X-quang xám) thay vì 3 kênh.
2. Lớp cuối ra num_classes (5) logits thay vì 1000 lớp + softmax, để dùng với CrossEntropyLoss.
3. Không có dropout và không có memory_efficient (checkpointing) như torchvision.
4. Tên module giống torchvision để nạp được trọng số ImageNet. Khi in_channels = 1, trọng số conv0
   được cộng theo chiều kênh: (64, 3, 7, 7) -> (64, 1, 7, 7).
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from models import register_model


class _DenseLayer(nn.Module):
    
    def __init__(self, num_input_features: int, growth_rate: int, bn_size: int) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm2d(num_input_features)
        self.relu1 = nn.ReLU(True)
        self.conv1 = nn.Conv2d(num_input_features, bn_size * growth_rate, 1, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(bn_size * growth_rate)
        self.relu2 = nn.ReLU(True)
        self.conv2 = nn.Conv2d(bn_size * growth_rate, growth_rate, 3, 1, 1, bias=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x)
        x = self.relu1(x)
        x = self.conv1(x)
        x = self.norm2(x)
        x = self.relu2(x)
        x = self.conv2(x)

        return x
    

class _DenseBlock(nn.Module):

    def __init__(self, num_layers: int, num_input_features: int, growth_rate: int, bn_size: int) -> None:
        super().__init__()
        for i in range(num_layers):
            self.add_module(f"denselayer{i+1}", _DenseLayer(num_input_features + i * growth_rate, growth_rate, bn_size))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [x]
        for layer in self.children():
            features.append(layer(torch.concat(features, 1)))
        return torch.concat(features, 1)


class _Transition(nn.Module):

    def __init__(self, num_input_features: int, num_output_features: int) -> None:
        super().__init__()
        self.norm = nn.BatchNorm2d(num_input_features)
        self.relu = nn.ReLU(True)
        self.conv = nn.Conv2d(num_input_features, num_output_features, 1, bias=False)
        self.pool = nn.AvgPool2d(2, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.conv(self.relu(self.norm(x))))
    

class DenseNet121(nn.Module):

    def __init__(self, num_classes: int = 5, in_channels: int = 1, growth_rate: int = 32, block_config: tuple[int,...] = (6, 12, 24, 16), num_init_features: int = 64, bn_size: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential()
        self.features.add_module("conv0", nn.Conv2d(in_channels, num_init_features, 7, 2, 3, bias=False))
        self.features.add_module("norm0", nn.BatchNorm2d(num_init_features))
        self.features.add_module("relu0", nn.ReLU(True))
        self.features.add_module("pool0", nn.MaxPool2d(3, 2, 1))
        
        num_features = num_init_features
        for i, num_layers in enumerate(block_config):
            self.features.add_module(
                f"denseblock{i+1}",
                _DenseBlock(num_layers, num_features, growth_rate, bn_size)
            )
            num_features += growth_rate * num_layers
            if i != len(block_config) - 1:
                self.features.add_module(
                    f"transition{i+1}",
                    _Transition(num_features, num_features // 2)
                )
                num_features //= 2
        
        self.features.add_module("norm5", nn.BatchNorm2d(num_features))
        self.classifier = nn.Linear(num_features, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.Linear):
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.flatten(F.adaptive_avg_pool2d(F.relu(self.features(x)), 1), 1))


def _load_imagenet_weights(model: nn.Module, in_channels: int) -> None:
    from torchvision.models import densenet121, DenseNet121_Weights
    state = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1).state_dict()
    state = {k: v for k, v in state.items() if not k.startswith("classifier.")}
    if in_channels == 1:
        state["features.conv0.weight"] = torch.sum(state["features.conv0.weight"], 1, True)
    result = model.load_state_dict(state, strict=False)
    if sorted(result.missing_keys) != ["classifier.bias", "classifier.weight"] or result.unexpected_keys:
        raise RuntimeError(
            "Nạp trọng số ImageNet không khớp: "
            f"missing={result.missing_keys}, unexpected={result.unexpected_keys}"
        )


@register_model("densenet121", "densenet")
def build_densenet121(num_classes: int = 5, in_channels: int = 1, pretrained: bool = False, **kwargs) -> nn.Module:
    model = DenseNet121(num_classes, in_channels)
    if pretrained:
        _load_imagenet_weights(model, in_channels)
    return model
