"""Stadio 2: ViTPose-Base importato direttamente da Hugging Face (`VitPoseForPoseEstimation`).

Partiamo dal modello ufficiale pre-addestrato su COCO-pose (`usyd-community/vitpose-base`,
17 keypoint a 256x192) e lo adattiamo al nostro dataset MPII (16 keypoint):
  - se `input_size` != (256, 192) (es. 384x288 in P4), interpoliamo bicubicamente i position embedding;
  - impostiamo `num_labels = 16` sull'ultimo layer `head.conv`, copiando i pesi dei 12 keypoint
    condivisi tra COCO e MPII (`MPII_FROM_COCO`) e lasciando i 4 specifici MPII a piccola init casuale.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import VitPoseBackboneConfig, VitPoseConfig, VitPoseForPoseEstimation

from .constants import KEYPOINT_NAMES, MPII_FROM_COCO, NUM_KEYPOINTS

HF_REPO = "usyd-community/vitpose-base"  # ViT-B/16 + decoder classico (2x ConvTranspose2d + Conv 1x1)
COCO_INPUT_SIZE = (256, 192)             # (H, W) nativa dei pesi COCO


def _resized_pos_embed(pos: torch.Tensor, new_grid: tuple[int, int]) -> torch.Tensor:
    """Interpola bicubicamente i position embedding (slot 0 = cls) alla nuova griglia di patch."""
    cls, grid = pos[:, :1], pos[:, 1:]
    old = (COCO_INPUT_SIZE[0] // 16, COCO_INPUT_SIZE[1] // 16)
    grid = grid.reshape(1, old[0], old[1], -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=new_grid, mode="bicubic", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, new_grid[0] * new_grid[1], -1)
    return torch.cat([cls, grid], dim=1)


def build_model(input_size=COCO_INPUT_SIZE, pretrained: bool = True,
                grad_checkpointing: bool = False) -> VitPoseForPoseEstimation:
    """Costruisce `VitPoseForPoseEstimation` configurato per i 16 keypoint MPII.

    - `pretrained=True` : carica i pesi COCO-pose da Hugging Face e trasferisce i 12 giunti condivisi.
    - `pretrained=False`: pesi casuali (usato da `load_pose_checkpoint` e dai test offline).
    - `grad_checkpointing=True`: riduce la VRAM a risoluzione 384x288 ricalcolando le attivazioni.
    """
    input_size = tuple(input_size)
    if pretrained:
        hf = VitPoseForPoseEstimation.from_pretrained(HF_REPO)
        cfg = copy.deepcopy(hf.config)
        sd = hf.state_dict()
    else:
        cfg = VitPoseConfig(
            backbone_config=VitPoseBackboneConfig(image_size=input_size, out_indices=[12]),
            use_simple_decoder=False,
        )
        sd = None

    cfg.backbone_config.image_size = input_size
    cfg.id2label = {i: name for i, name in enumerate(KEYPOINT_NAMES)}
    cfg.label2id = {name: i for i, name in enumerate(KEYPOINT_NAMES)}
    model = VitPoseForPoseEstimation(cfg)

    if pretrained:
        pos_key = "backbone.embeddings.position_embeddings"
        if input_size != COCO_INPUT_SIZE:
            sd[pos_key] = _resized_pos_embed(sd[pos_key], (input_size[0] // 16, input_size[1] // 16))
        old_w, old_b = sd.pop("head.conv.weight"), sd.pop("head.conv.bias")  # 17 canali COCO
        model.load_state_dict(sd, strict=False)
        nn.init.normal_(model.head.conv.weight, std=0.001)
        nn.init.zeros_(model.head.conv.bias)
        with torch.no_grad():
            for mpii_j, coco_j in MPII_FROM_COCO.items():
                model.head.conv.weight[mpii_j] = old_w[coco_j]
                model.head.conv.bias[mpii_j] = old_b[coco_j]

    if grad_checkpointing:
        if hasattr(model.backbone, "activation_checkpointing_enable"):
            model.backbone.activation_checkpointing_enable()
        else:
            model.backbone.gradient_checkpointing_enable()
    return model
