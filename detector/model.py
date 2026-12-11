"""Frozen ResNet-18 U-Net RGB architecture and strictly verified checkpoint loader.

The four-channel internal stem/highres layers are intentional and required by
R18_RGB seed456 best.pt. The fourth CLAHE channel is a constant neutral input.
No network downloads occur: all learned weights come from the checkpoint.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .config import EXPECTED_SHA256, FROZEN_THRESHOLD

class DoubleConv(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.ops = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.ops(x)

class ResNet18UNetCLAHE(nn.Module):
    """ResNet18 encoder + five-stage UNet decoder, fixed 4-channel input.

    Internally ImageNet-normalize RGB to preserve pretrained feature scale.
    Fourth channel starts with ZERO conv1 weights when pretrained.
    """
    def __init__(self, resnet):
        super().__init__()
        original = resnet.conv1
        stem = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            if getattr(resnet, '_pretrained_encoder', False):
                stem.weight.zero_()
                stem.weight[:, :3].copy_(original.weight)
            else:
                nn.init.kaiming_normal_(stem.weight, mode='fan_out', nonlinearity='relu')
        self.stem = stem
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.highres = nn.Sequential(
            nn.Conv2d(4, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True)
        )
        self.up3 = DoubleConv(512 + 256, 192)
        self.up2 = DoubleConv(192 + 128, 128)
        self.up1 = DoubleConv(128 + 64, 64)
        self.up0 = DoubleConv(64 + 64, 48)
        self.up_final = DoubleConv(48 + 16, 32)
        self.head = nn.Conv2d(32, 1, 1)
        self.register_buffer('_rgb_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('_rgb_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 4:
            raise ValueError('Expected N x 4 x H x W (RGB + CLAHE) input')
        rgb = (image[:, :3] - self._rgb_mean) / self._rgb_std
        clahe = (image[:, 3:4] - 0.5) / 0.25
        x = torch.cat((rgb, clahe), dim=1)
        fine = self.highres(x)            # H
        x0 = self.relu(self.bn1(self.stem(x)))  # H/2
        x1 = self.layer1(self.maxpool(x0))      # H/4
        x2 = self.layer2(x1)                    # H/8
        x3 = self.layer3(x2)                    # H/16
        x4 = self.layer4(x3)                    # H/32
        z = x4
        for skip, decoder in (
            (x3, self.up3), (x2, self.up2), (x1, self.up1),
            (x0, self.up0), (fine, self.up_final)
        ):
            z = F.interpolate(z, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            z = decoder(torch.cat((z, skip), dim=1))
        return self.head(z)

class RGBOnlyResNet18UNet(ResNet18UNetCLAHE):
    """The original architecture with the optional CLAHE *information* removed.

    Network weights and ImageNet RGB normalization match ResNet18UNetCLAHE.
    At the point where CLAHE would be standardized via (v - 0.5) / 0.25,
    substitute v=0.5, giving a zero feature, while consuming RGB tensors only.
    """

    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError('RGB-only input must have shape N x 3 x H x W')
        neutral = rgb.new_full((rgb.shape[0], 1, *rgb.shape[2:]), 0.5)
        return super().forward(torch.cat((rgb, neutral), dim=1))

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_frozen_model(path: Path, device: torch.device) -> tuple[torch.nn.Module, dict, str]:
    if not path.is_file():
        raise FileNotFoundError('frozen checkpoint does not exist: ' + str(path))
    actual_hash = sha256_file(path)
    if actual_hash != EXPECTED_SHA256:
        raise ValueError('checkpoint SHA256 differs from the one-shot official test. '
                         f'Expected {EXPECTED_SHA256}; got {actual_hash}. '
                         'Stopped to avoid using a different model.')
    checkpoint = torch.load(path, map_location='cpu')
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('model'), dict):
        raise ValueError('invalid checkpoint structure')
    expected = {
        'mode': 'R18_RGB',
        'seed': 456,
        'model_architecture': 'ResNet18UNetRGB_controlled_v1',
        'encoder_pretrained': True,
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise ValueError(f'checkpoint metadata {key}={checkpoint.get(key)!r}, expected {value!r}')
    if abs(float(checkpoint.get('threshold', -1.0)) - FROZEN_THRESHOLD) > 1e-9:
        raise ValueError('checkpoint threshold does not match 0.20')
    if checkpoint.get('training_config', {}).get('input_channels') != 3:
        raise ValueError('checkpoint input configuration is not RGB-only')

    # All learned weights (including ImageNet encoder) are restored from best.pt.
    # No external download or re-initialization of trained weights occurs.
    try:
        from torchvision.models import resnet18
    except Exception as exc:
        raise RuntimeError('torchvision import failed; install a torchvision version matching torch. ' + str(exc)) from exc
    backbone = resnet18(weights=None)
    model = RGBOnlyResNet18UNet(backbone)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.to(device).eval()
    return model, checkpoint, actual_hash
