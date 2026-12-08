"""Head pose from a face photo: 6DRepNet (Hempel et al., ICIP 2022), with its released weights.

The network predicts the head's rotation, from which three angles are read in degrees: yaw, the
head turned left or right; pitch, nodding up or down; and roll, tilting towards a shoulder.

Its backbone is RepVGG-B1g2 in deploy form. RepVGG trains each block as three parallel branches
and merges them into one 3 x 3 convolution afterwards, so a block here is that convolution and a
ReLU. Module and parameter names follow the authors' code, so their weights load unchanged.

  https://github.com/thohemp/6DRepNet (MIT licence)
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

# RepVGG-B1g2 after its first convolution: four stages of (channels, blocks).
STAGES = ((128, 4), (256, 6), (512, 16), (2048, 1))
# Numbering those 27 blocks from 1, the even ones up to 26 split their channels into 2 groups.
GROUPED = range(2, 27, 2)
INPUT_SIZE = 224  # 6DRepNet's input side; 112 x 112 photos are enlarged to it
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Block(nn.Module):
    """A RepVGG block in deploy form: one 3 x 3 convolution with a bias, then ReLU."""

    def __init__(self, in_channels: int, out_channels: int, stride: int, groups: int):
        super().__init__()
        self.rbr_reparam = nn.Conv2d(in_channels, out_channels, 3, stride, 1, groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.rbr_reparam(x))


class SixDRepNet(nn.Module):
    """(B, 3, 224, 224) from pose_input -> (B, 3, 3) rotation matrices."""

    def __init__(self):
        super().__init__()
        self.layer0 = Block(3, 64, stride=2, groups=1)
        channels, index = 64, 1
        for number, (width, blocks) in enumerate(STAGES, start=1):
            stage = []
            for b in range(blocks):
                groups = 2 if index in GROUPED else 1
                stage.append(Block(channels, width, stride=2 if b == 0 else 1, groups=groups))
                channels, index = width, index + 1
            setattr(self, f"layer{number}", nn.Sequential(*stage))
        self.linear_reg = nn.Linear(channels, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in (self.layer0, self.layer1, self.layer2, self.layer3, self.layer4):
            x = layer(x)
        return rotation_from_6d(self.linear_reg(x.mean((2, 3))))


def rotation_from_6d(six: torch.Tensor) -> torch.Tensor:
    """(B, 6) -> (B, 3, 3): two 3-vectors made into a rotation matrix (Gram-Schmidt).

    The first vector, scaled to length 1, is the first column. The third column is at right
    angles to both vectors, and the second at right angles to the other two.
    """
    x = F.normalize(six[:, :3], dim=1, eps=1e-8)
    z = F.normalize(torch.linalg.cross(x, six[:, 3:], dim=1), dim=1, eps=1e-8)
    y = torch.linalg.cross(z, x, dim=1)
    return torch.stack([x, y, z], dim=2)


def angles(rotation: torch.Tensor) -> torch.Tensor:
    """(B, 3, 3) rotation matrices -> (B, 3) pitch, yaw and roll in degrees, read as 6DRepNet
    reads them.

    Its code switches to another formula for pitch and roll when yaw is within about 1e-4
    degrees of +-90; yaw is the same either way, so that case is left out.
    """
    r = rotation
    pitch = torch.atan2(r[:, 2, 1], r[:, 2, 2])
    yaw = torch.atan2(-r[:, 2, 0], torch.hypot(r[:, 0, 0], r[:, 1, 0]))
    roll = torch.atan2(r[:, 1, 0], r[:, 0, 0])
    return torch.rad2deg(torch.stack([pitch, yaw, roll], dim=1))


def pose_input(images: torch.Tensor) -> torch.Tensor:
    """A uint8 RGB batch as 6DRepNet's input: enlarged to 224 x 224 and normalised with
    ImageNet's mean and standard deviation, as the authors' transforms do."""
    if images.dtype != torch.uint8:
        raise TypeError(f"expected uint8 images, got {images.dtype}")
    x = F.interpolate(images.float() / 255, size=INPUT_SIZE, mode="bilinear", align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, device=x.device)[:, None, None]
    return (x - mean) / std


def load_sixdrepnet(weights_path: str | Path) -> SixDRepNet:
    """6DRepNet with the authors' released weights, in eval mode."""
    model = SixDRepNet()
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def head_pose(model: SixDRepNet, images: torch.Tensor) -> torch.Tensor:
    """(B, 3) pitch, yaw and roll in degrees for a uint8 RGB batch."""
    return angles(model(pose_input(images))).float()
