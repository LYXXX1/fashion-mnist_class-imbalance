"""轻量 CNN：用于与既有 NumPy MLP 做架构对照。"""
import torch
from torch import nn


class SmallCNN(nn.Module):
    """输入 [N,1,28,28]；两层卷积/池化后接小型分类头。"""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),              # 16 x 14 x 14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),              # 32 x 7 x 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
