"""Grayscale adaptations of the five model families named in the course slides."""
from __future__ import annotations

import torch
from torch import nn


def conv_bn_relu(in_channels, out_channels, kernel=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, stride, kernel // 2, bias=False),
        nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)
    )


class MLP(nn.Module):
    def __init__(self, size, classes=10):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(size * size, 512), nn.ReLU(),
                                 nn.Dropout(0.2), nn.Linear(512, 256), nn.ReLU(),
                                 nn.Dropout(0.2), nn.Linear(256, classes))

    def forward(self, x):
        return self.net(x)


class LeNet(nn.Module):
    def __init__(self, classes=10):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1, 6, 5, padding=2), nn.Tanh(), nn.AvgPool2d(2),
                                      nn.Conv2d(6, 16, 5), nn.Tanh(), nn.AvgPool2d(2),
                                      nn.AdaptiveAvgPool2d((5, 5)))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(16 * 5 * 5, 120), nn.Tanh(),
                                  nn.Linear(120, 84), nn.Tanh(), nn.Linear(84, classes))

    def forward(self, x):
        return self.head(self.features(x))


class AlexNetSmall(nn.Module):
    """AlexNet-style 5 conv layers, scaled for 28/64px inputs."""
    def __init__(self, classes=10):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn_relu(1, 64, 5), nn.MaxPool2d(2),
            conv_bn_relu(64, 128, 3), nn.MaxPool2d(2),
            conv_bn_relu(128, 192), conv_bn_relu(192, 192),
            conv_bn_relu(192, 128), nn.MaxPool2d(2), nn.AdaptiveAvgPool2d((2, 2))
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 2 * 2, 512), nn.ReLU(),
                                  nn.Dropout(0.5), nn.Linear(512, 256), nn.ReLU(),
                                  nn.Dropout(0.5), nn.Linear(256, classes))

    def forward(self, x):
        return self.head(self.features(x))


class Inception(nn.Module):
    def __init__(self, in_channels, c1, c3reduce, c3, c5reduce, c5, pool):
        super().__init__()
        self.b1 = conv_bn_relu(in_channels, c1, 1)
        self.b2 = nn.Sequential(conv_bn_relu(in_channels, c3reduce, 1),
                                conv_bn_relu(c3reduce, c3, 3))
        self.b3 = nn.Sequential(conv_bn_relu(in_channels, c5reduce, 1),
                                conv_bn_relu(c5reduce, c5, 5))
        self.b4 = nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1),
                                conv_bn_relu(in_channels, pool, 1))

    def forward(self, x):
        return torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)


class GoogLeNetSmall(nn.Module):
    """GoogLeNet-style inception branches and global average pooling."""
    def __init__(self, classes=10):
        super().__init__()
        self.net = nn.Sequential(
            conv_bn_relu(1, 64, 3), nn.MaxPool2d(2),
            conv_bn_relu(64, 96, 3),
            Inception(96, 32, 32, 48, 16, 16, 16),  # 112
            Inception(112, 48, 32, 64, 16, 24, 16),  # 152
            nn.MaxPool2d(2),
            Inception(152, 64, 48, 80, 24, 32, 24),  # 200
            Inception(200, 64, 64, 96, 24, 32, 32),  # 224
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(224, classes)
        )

    def forward(self, x):
        return self.net(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.main = nn.Sequential(conv_bn_relu(in_channels, out_channels, 3, stride),
                                  nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(out_channels))
        self.skip = (nn.Identity() if in_channels == out_channels and stride == 1 else
                     nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                                   nn.BatchNorm2d(out_channels)))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.main(x) + self.skip(x))


class ResNetSmall(nn.Module):
    def __init__(self, blocks_per_stage=2, width=24, classes=10):
        super().__init__()
        if blocks_per_stage < 1 or width < 8:
            raise ValueError("blocks_per_stage must be >=1 and width >=8")
        self.stem = conv_bn_relu(1, width, 3)
        stages = []
        in_channels = width
        for stage, out_channels in enumerate((width, 2 * width, 4 * width)):
            for block in range(blocks_per_stage):
                stride = 2 if stage > 0 and block == 0 else 1
                stages.append(ResidualBlock(in_channels, out_channels, stride))
                in_channels = out_channels
        self.features = nn.Sequential(*stages, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifier = nn.Linear(4 * width, classes)

    def forward(self, x):
        return self.classifier(self.features(self.stem(x)))


def build_model(name: str, image_size: int, blocks: int = 2, width: int = 24):
    if name == "mlp":
        return MLP(image_size)
    if name == "lenet":
        return LeNet()
    if name == "alexnet":
        return AlexNetSmall()
    if name == "googlenet":
        return GoogLeNetSmall()
    if name == "resnet":
        return ResNetSmall(blocks, width)
    raise ValueError(f"Unknown model {name}")
