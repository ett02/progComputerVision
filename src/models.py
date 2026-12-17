"""ViTPose-Base: backbone ViT-B/16 (Hugging Face `VitPoseBackbone`) + Simple Decoder in PyTorch puro.

Struttura (2 sole classi nostre):
    ViTPose
      |- backbone      : VitPoseBackbone (12 blocchi Transformer, 768-D) pre-addestrato su COCO-pose
      `- head          : SimpleDecoder   (2 x [ConvTranspose2d + BN + ReLU] + Conv 1x1 -> 16 heatmap)

Il decoder e' scritto qui (nomi dei parametri identici a quelli di HF), cosi' i pesi COCO
si caricano con un semplice `load_state_dict`.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import MPII_FROM_COCO, NUM_KEYPOINTS

HF_REPO = "usyd-community/vitpose-base"  # ViTPose-B addestrato su COCO, decoder classico (deconv)
COCO_INPUT_SIZE = (256, 192)             # (H, W) della risoluzione originale dei pesi COCO


class SimpleDecoder(nn.Module):
    """Decoder 'classic' di ViTPose: feature 1/16 -> heatmap 1/4 (es. 16x12 -> 64x48)."""

    def __init__(self, in_channels: int = 768, channels: int = 256, num_joints: int = NUM_KEYPOINTS):
        super().__init__()
        self.deconv1 = nn.ConvTranspose2d(in_channels, channels, 4, stride=2, padding=1, bias=False)
        self.batchnorm1 = nn.BatchNorm2d(channels)
        self.deconv2 = nn.ConvTranspose2d(channels, channels, 4, stride=2, padding=1, bias=False)
        self.batchnorm2 = nn.BatchNorm2d(channels)
        self.conv = nn.Conv2d(channels, num_joints, kernel_size=1)
        # init di ViTPose: pesi piccoli, cosi' i canali non pre-addestrati (4 specifici MPII) partono quasi a zero
        for m in (self.deconv1, self.deconv2, self.conv):
            nn.init.normal_(m.weight, std=0.001)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        x = F.relu(self.batchnorm1(self.deconv1(x)))
        x = F.relu(self.batchnorm2(self.deconv2(x)))
        return self.conv(x)


class ViTPose(nn.Module):
    """Crop normalizzato (B, 3, H, W) -> 16 heatmap (B, 16, H/4, W/4)."""

    def __init__(self, backbone: nn.Module, head: SimpleDecoder, patch_size: int = 16):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.patch_size = patch_size

    def forward(self, x):
        b, _, h, w = x.shape
        tokens = self.backbone(x).feature_maps[-1]                   # (B, N, 768)
        fmap = tokens.permute(0, 2, 1).reshape(b, -1, h // self.patch_size, w // self.patch_size)
        return self.head(fmap)                                       # (B, 16, H/4, W/4)


def _resized_pos_embed(pos: torch.Tensor, new_grid: tuple[int, int]) -> torch.Tensor:
    """Interpola bicubicamente i position embedding (slot 0 = cls) alla nuova griglia di patch."""
    cls, grid = pos[:, :1], pos[:, 1:]
    old = (COCO_INPUT_SIZE[0] // 16, COCO_INPUT_SIZE[1] // 16)
    grid = grid.reshape(1, old[0], old[1], -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=new_grid, mode="bicubic", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, new_grid[0] * new_grid[1], -1)
    return torch.cat([cls, grid], dim=1)


def build_model(input_size=COCO_INPUT_SIZE, pretrained: bool = True,
                grad_checkpointing: bool = False) -> ViTPose:
    """Costruisce ViTPose-B a 16 canali (MPII).

    pretrained=True : backbone + decoder dai pesi COCO-pose; i 12 canali dell'ultimo layer in
                      comune con COCO (caviglie, ginocchia, anche, polsi, gomiti, spalle) sono
                      copiati, i 4 specifici MPII (pelvis, thorax, upper neck, head top) no.
    pretrained=False: pesi casuali (utile per i test offline).
    input_size      : (H, W). Se diverso da 256x192 i position embedding vengono interpolati.
    """
    from transformers import VitPoseBackbone, VitPoseForPoseEstimation

    input_size = tuple(input_size)
    if pretrained:
        hf = VitPoseForPoseEstimation.from_pretrained(HF_REPO)
        backbone_sd, head_sd, cfg = hf.backbone.state_dict(), hf.head.state_dict(), hf.backbone.config
    else:
        from transformers import VitPoseBackboneConfig
        cfg = VitPoseBackboneConfig(out_indices=[12])
        backbone_sd, head_sd = None, None

    cfg = copy.deepcopy(cfg)
    cfg.image_size = input_size
    backbone = VitPoseBackbone(cfg)
    head = SimpleDecoder()

    if pretrained:
        key = "embeddings.position_embeddings"
        if input_size != COCO_INPUT_SIZE:
            backbone_sd[key] = _resized_pos_embed(backbone_sd[key], (input_size[0] // 16, input_size[1] // 16))
        backbone.load_state_dict(backbone_sd)

        w, b = head_sd.pop("conv.weight"), head_sd.pop("conv.bias")      # 17 canali COCO
        head.load_state_dict(head_sd, strict=False)
        with torch.no_grad():
            for mpii_j, coco_j in MPII_FROM_COCO.items():
                head.conv.weight[mpii_j] = w[coco_j]
                head.conv.bias[mpii_j] = b[coco_j]

    if grad_checkpointing:
        if hasattr(backbone, "activation_checkpointing_enable"):
            backbone.activation_checkpointing_enable()
        else:
            backbone.gradient_checkpointing_enable()
    return ViTPose(backbone, head)
