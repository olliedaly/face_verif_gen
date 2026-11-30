import re
from pathlib import Path

import timm
import torch
import torch.nn as nn


class Block(nn.Module):
    """One residual block: (B, in_channels, H, W) -> (B, out_channels, H / stride, W / stride)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.prelu = nn.PReLU(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(out_channels)
        # The shortcut turns x into the residual branch's output shape, as cheaply as it can.
        if in_channels != out_channels:  # new channels need learned weights
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        elif stride != 1:  # same channels, smaller: keep every other pixel, as AdaFace does
            self.shortcut = nn.MaxPool2d(kernel_size=1, stride=stride)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.bn1(x)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.prelu(out)
        out = self.conv2(out)
        out = self.bn3(out)
        out += self.shortcut(x)
        return out


def preprocess(images: torch.Tensor) -> torch.Tensor:
    """A uint8 RGB batch, values 0 to 255, as float32 in [-1, 1]: the model's declared input."""
    if images.dtype != torch.uint8:  # double normalisation is silent
        raise TypeError(f"expected uint8 images, got {images.dtype}: already preprocessed?")
    return (images.float() / 255 - 0.5) / 0.5


class IResNet(nn.Module):
    """IResNet-18, laid out as AdaFace's: (B, 3, 112, 112) -> (B, 512) embedding, not normalised."""

    embedding_dim = 512  # what a head built for this model takes

    def __init__(self):
        super().__init__()
        # keep 112x112 resolution for the input image (stride=1, padding=1)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.PReLU(64),
        )
        # 4 stages of 2 blocks; each stage's first block halves H and W: 112 -> 56 -> 28 -> 14 -> 7.
        self.body = nn.Sequential(
            Block(64, 64, stride=2),
            Block(64, 64, stride=1),
            Block(64, 128, stride=2),
            Block(128, 128, stride=1),
            Block(128, 256, stride=2),
            Block(256, 256, stride=1),
            Block(256, 512, stride=2),
            Block(512, 512, stride=1),
        )
        # (B, 512, 7, 7) -> (B, 512). Flatten, not average pooling: the faces are aligned, so
        # where a feature is says something (the eyes are always in the same cells).
        self.output = nn.Sequential(
            nn.BatchNorm2d(512),
            nn.Dropout(p=0.4),
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, self.embedding_dim),
            nn.BatchNorm1d(self.embedding_dim, affine=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)  # runs the stem
        x = self.body(x)  # runs the 8 blocks in order
        return self.output(x)


# AdaFace keeps a block's six layers in one Sequential, res_layer; these are their names here.
ADAFACE_RES_LAYER = ["bn1", "conv1", "bn2", "prelu", "conv2", "bn3"]


def load_adaface(weights_path: str | Path) -> IResNet:
    """AdaFace's released IResNet-18 (a Lightning checkpoint) in this IResNet, taking RGB input."""
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    weights = {}
    for name, tensor in checkpoint["state_dict"].items():
        if not name.startswith("model."):  # head.*: their classifier, after the embedding
            continue
        name = name.removeprefix("model.")  # Lightning stored the network as self.model
        name = name.replace("input_layer.", "stem.").replace("output_layer.", "output.")
        name = name.replace("shortcut_layer.", "shortcut.")
        # body.3.res_layer.4.weight -> body.3.conv2.weight
        name = re.sub(r"res_layer\.(\d)", lambda m: ADAFACE_RES_LAYER[int(m[1])], name)
        weights[name] = tensor
    # Their model takes BGR. A conv sums over its input channels, so reversing the first conv's
    # input channels gives exactly their outputs for the same image in RGB.
    weights["stem.0.weight"] = weights["stem.0.weight"][:, [2, 1, 0]]
    model = IResNet()
    model.load_state_dict(weights)  # strict: any name left unmapped, or missing, raises
    return model


# DINOv2 ViT-S/14 as timm names it, at the Hugging Face commit i_use_arc_btw's results used.
DINOV2 = "vit_small_patch14_dinov2.lvd142m"
DINOV2_HF = "timm/vit_small_patch14_dinov2.lvd142m@4610ca143709d58a633b6397a74412c2c3842454"
# The statistics DINOv2 was pretrained with: each channel's mean and standard deviation over
# ImageNet, in [0, 1].
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def imagenet_scale(x: torch.Tensor) -> torch.Tensor:
    """preprocess's [-1, 1] images rescaled as DINOv2 was pretrained: (pixel / 255 - mean) / std."""
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return ((x + 1) / 2 - mean) / std


class DINOv2Face(nn.Module):
    """i_use_arc_btw's model: DINOv2 ViT-S/14 on 112 x 112 faces (8 x 8 patches of 14 pixels),
    its class token, then a Linear and a BatchNorm: (B, 3, 112, 112) -> (B, 384), not normalised.

    It takes preprocess's [-1, 1] images, as IResNet does, and rescales them itself. Its
    state_dict is the "embedder" in i_use_arc_btw's checkpoints, key for key.
    """

    embedding_dim = 384

    def __init__(self, pretrained: bool = False):
        super().__init__()
        # pretrained=False leaves the backbone random, for weights loaded from a checkpoint.
        self.backbone = timm.create_model(
            DINOV2,
            pretrained=pretrained,
            pretrained_cfg_overlay={"hf_hub_id": DINOV2_HF},
            img_size=112,
        )
        width = self.backbone.embed_dim
        self.neck = nn.Sequential(
            nn.Linear(width, self.embedding_dim, bias=False),
            nn.BatchNorm1d(self.embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone.forward_features(imagenet_scale(x))  # after the final LayerNorm
        return self.neck(tokens[:, 0])
