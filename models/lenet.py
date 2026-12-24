"""LeNet-5 (LeCun et al. 1998), tự cài đặt cho ảnh crop răng 1x224x224, 5 lớp.

Giữ như bản gốc: conv 5x5 (6 kênh) -> pool -> conv 5x5 (16 kênh) -> pool -> FC 120 -> FC 84 -> output.

Thay đổi so với bản gốc:
1. Input 224 thay vì 32. Nếu giữ nguyên, sau pool thứ hai còn 16x53x53 = 44.944 giá trị và riêng
   FC đầu tiên cần 5,4 triệu tham số. Thêm average pooling để đưa về 16x5x5 = 400 như bản gốc.
2. ReLU thay cho tanh, max pooling thay cho pooling có trọng số: gradient ít bị triệt tiêu hơn.
3. Conv thứ hai nối đủ 6 kênh vào thay vì nối theo bảng chọn kênh (bản gốc làm vậy để giảm phép tính).
4. Lớp cuối là Linear 5 lớp trả về logits thay cho RBF 10 lớp, để dùng với CrossEntropyLoss.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import register_model


class MixedPool2d(nn.Module):
    """(1 - max_ratio) x adaptive average pool + max_ratio x adaptive max pool, tỉ lệ cố định, không có tham số học.

    Average giữ thông tin chung của cả vùng; max giữ phản hồi mạnh nhất (đặc trưng nhỏ cục bộ)
    mà average làm loãng khi gộp vùng lớn (53x53 -> 5x5, mỗi ô khoảng 11x11).
    """

    def __init__(self, output_size: int = 5, max_ratio: float = 0.5) -> None:
        super().__init__()
        if not 0.0 <= max_ratio <= 1.0:
            raise ValueError(f"max_ratio phải trong [0, 1], nhận được {max_ratio}")
        self.output_size = output_size
        self.max_ratio = max_ratio

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = F.adaptive_avg_pool2d(x, self.output_size)
        maximum = F.adaptive_max_pool2d(x, self.output_size)
        return (1.0 - self.max_ratio) * avg + self.max_ratio * maximum


class LeNet5(nn.Module):
    """pool_type="avg" (mặc định) là LeNet-5 chính thức; "mixed" chỉ đổi lớp pool cuối (ablation).

    max_ratio: tỉ lệ max trong pool "mixed" (0,5 = 50% avg + 50% max).
    """

    def __init__(self, num_classes: int = 5, in_channels: int = 1, pool_type: str = "avg",
                 max_ratio: float = 0.5) -> None:
        super().__init__()
        if pool_type not in ("avg", "mixed"):
            raise ValueError(f"pool_type phải là 'avg' hoặc 'mixed', nhận được {pool_type!r}")
        self.pool_type = pool_type
        self.max_ratio = 0.0 if pool_type == "avg" else max_ratio
        last_pool = nn.AdaptiveAvgPool2d(5) if pool_type == "avg" else MixedPool2d(5, max_ratio)
        self.features = nn.Sequential(          # kích thước với input 224
            nn.Conv2d(in_channels, 6, 5),       # 6 x 220 x 220
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                    # 6 x 110 x 110
            nn.Conv2d(6, 16, 5),                # 16 x 106 x 106
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                    # 16 x 53 x 53
            last_pool,                          # 16 x 5 x 5
        )
        self.classifier = nn.Sequential(
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(inplace=True),
            nn.Linear(120, 84),
            nn.ReLU(inplace=True),
            nn.Linear(84, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.flatten(self.features(x), 1))


class LeNet5BN(nn.Module):
    """LeNet-5 cải tiến (ablation), vẫn chỉ 2 conv 5x5 + 3 FC như LeNet-5.

    Khác LeNet5 ở trên:
    1. Rộng hơn: 32 và 64 kênh thay vì 6 và 16 (LeNet5 chưa học thuộc được cả tập train).
    2. BatchNorm sau mỗi conv để train ổn định hơn.
    3. Pool về 7x7 thay vì 5x5 để giữ thêm chi tiết nhỏ (lỗ sâu, vùng quanh chóp).
    """

    def __init__(self, num_classes: int = 5, in_channels: int = 1) -> None:
        super().__init__()
        self.features = nn.Sequential(          # kích thước với input 224
            nn.Conv2d(in_channels, 32, 5, bias=False),   # 32 x 220 x 220
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                    # 32 x 110 x 110
            nn.Conv2d(32, 64, 5, bias=False),   # 64 x 106 x 106
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                    # 64 x 53 x 53
            nn.AdaptiveAvgPool2d(7),            # 64 x 7 x 7
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 120),
            nn.ReLU(inplace=True),
            nn.Linear(120, 84),
            nn.ReLU(inplace=True),
            nn.Linear(84, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.flatten(self.features(x), 1))


@register_model("lenet", "lenet5")
def build_lenet(num_classes: int = 5, in_channels: int = 1, **kwargs) -> nn.Module:
    if kwargs.get("pretrained"):
        raise ValueError("LeNet-5 tự viết không có trọng số pretrained.")
    return LeNet5(num_classes, in_channels)


@register_model("lenet_mixed")
def build_lenet_mixed(num_classes: int = 5, in_channels: int = 1, **kwargs) -> nn.Module:
    if kwargs.get("pretrained"):
        raise ValueError("LeNet-5 tự viết không có trọng số pretrained.")
    return LeNet5(num_classes, in_channels, pool_type="mixed")


@register_model("lenet_mixed25")
def build_lenet_mixed25(num_classes: int = 5, in_channels: int = 1, **kwargs) -> nn.Module:
    """75% avg + 25% max (E7)."""
    if kwargs.get("pretrained"):
        raise ValueError("LeNet-5 tự viết không có trọng số pretrained.")
    return LeNet5(num_classes, in_channels, pool_type="mixed", max_ratio=0.25)


@register_model("lenet_bn")
def build_lenet_bn(num_classes: int = 5, in_channels: int = 1, **kwargs) -> nn.Module:
    if kwargs.get("pretrained"):
        raise ValueError("LeNet-5 tự viết không có trọng số pretrained.")
    return LeNet5BN(num_classes, in_channels)
