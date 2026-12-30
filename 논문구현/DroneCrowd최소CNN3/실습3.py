from copy import deepcopy

import torch
from torch import concat
from torch.nn import (
    Module, Sequential, LazyConv2d, BatchNorm2d, ReLU, AvgPool2d, Upsample,
    ModuleList, Conv1d, BatchNorm1d
)
from torchvision.models import resnet50
from torchvision.transforms.functional import gaussian_blur


class FPNConfiguration(Module):
    def __init__(self):
        super(FPNConfiguration, self).__init__()

        resnet = resnet50(weights=None)

        self.stem = Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu
        )
        self.maxpool = resnet.maxpool

        self.encoder = Sequential(
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4
        )

        self.lateral5 = Sequential(
            LazyConv2d(out_channels=256, kernel_size=1, stride=1, padding="same"),
            BatchNorm2d(num_features=256),
            ReLU()
        )
        self.lateral4 = Sequential(
            LazyConv2d(out_channels=256, kernel_size=1, stride=1, padding="same"),
            BatchNorm2d(num_features=256),
            ReLU()
        )
        self.lateral3 = Sequential(
            LazyConv2d(out_channels=256, kernel_size=1, stride=1, padding="same"),
            BatchNorm2d(num_features=256),
            ReLU()
        )
        self.lateral2 = Sequential(
            LazyConv2d(out_channels=256, kernel_size=1, stride=1, padding="same"),
            BatchNorm2d(num_features=256),
            ReLU()
        )

        self.upsample = Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        self.anti_aliasingM4 = Sequential(
            LazyConv2d(out_channels=256, kernel_size=3, stride=1, padding="same"),
            BatchNorm2d(num_features=256),
            ReLU()
        )