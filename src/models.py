"""ViTPose-Base in PyTorch puro: backbone ViT-B/16 + Simple (classic) Decoder.

Nessuna dipendenza da mmpose/mmcv. I nomi dei parametri seguono la convenzione di `timm`
(patch_embed.proj, pos_embed, blocks.i.attn.qkv, ...) cosi' da caricare facilmente:
  - pesi ViTPose-B COCO da Hugging Face (`usyd-community/vitpose-base`), via mapping chiavi;
  - pesi MAE ImageNet da timm (`vit_base_patch16_224.mae`).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------
# Backbone ViT
# --------------------------------------------------------------------------------------
class PatchEmbed(nn.Module):
    def __init__(self, img_size=(256, 192), patch_size=16, in_chans=3, embed_dim=768, padding=2):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size,
                              padding=padding)
        h = (img_size[0] + 2 * padding - patch_size) // patch_size + 1
        w = (img_size[1] + 2 * padding - patch_size) // patch_size + 1
        self.grid = (h, w)

    def forward(self, x):
        x = self.proj(x)                       # (B, C, Hp, Wp)
        hp, wp = x.shape[2:]
        return x.flatten(2).transpose(1, 2), (hp, wp)


class Attention(nn.Module):
    def __init__(self, dim, num_heads=12, qkv_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)  # flash/mem-efficient attention su GPU
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class DropPath(nn.Module):
    """Stochastic depth: azzera l'intero ramo residuo con probabilita' p (solo training)."""

    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class ViT(nn.Module):
    """ViT plain (stile ViTPose): niente cls token nel forward, output come feature map."""

    def __init__(self, img_size=(256, 192), patch_size=16, embed_dim=768, depth=12, num_heads=12,
                 mlp_ratio=4.0, drop_path_rate=0.3, patch_padding=2, grad_checkpointing=False):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, 3, embed_dim, patch_padding)
        hp, wp = self.patch_embed.grid
        # +1 per compatibilita' con i checkpoint (slot del cls token, sommato a tutti i token)
        self.pos_embed = nn.Parameter(torch.zeros(1, hp * wp + 1, embed_dim))
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio, dpr[i]) for i in range(depth)])
        self.last_norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.embed_dim = embed_dim
        self.depth = depth
        self.grad_checkpointing = grad_checkpointing
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        b = x.shape[0]
        x, (hp, wp) = self.patch_embed(x)
        x = x + self.pos_embed[:, 1:] + self.pos_embed[:, :1]
        for blk in self.blocks:
            if self.grad_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        x = self.last_norm(x)
        return x.transpose(1, 2).reshape(b, self.embed_dim, hp, wp)


# --------------------------------------------------------------------------------------
# Decoder
# --------------------------------------------------------------------------------------
class SimpleDecoder(nn.Module):
    """Decoder 'classic' di ViTPose: 2 x (ConvTranspose2d 4x4 s2 + BN + ReLU) + Conv 1x1.

    Feature 1/16 -> heatmap 1/4 (es. 16x12 -> 64x48).
    """

    def __init__(self, in_channels=768, channels=256, num_joints=16, num_deconv=2):
        super().__init__()
        layers = []
        c_in = in_channels
        for _ in range(num_deconv):
            layers += [
                nn.ConvTranspose2d(c_in, channels, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            ]
            c_in = channels
        self.deconv_layers = nn.Sequential(*layers)
        self.final_layer = nn.Conv2d(channels, num_joints, kernel_size=1)
        for m in self.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.normal_(m.weight, std=0.001)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.final_layer.weight, std=0.001)
        nn.init.zeros_(self.final_layer.bias)

    def forward(self, x):
        return self.final_layer(self.deconv_layers(x))


class ViTPose(nn.Module):
    def __init__(self, img_size=(256, 192), num_joints=16, drop_path_rate=0.3, patch_padding=2,
                 decoder_channels=256, grad_checkpointing=False):
        super().__init__()
        self.backbone = ViT(img_size=img_size, drop_path_rate=drop_path_rate,
                            patch_padding=patch_padding, grad_checkpointing=grad_checkpointing)
        self.head = SimpleDecoder(768, decoder_channels, num_joints)

    def forward(self, x):
        return self.head(self.backbone(x))


# --------------------------------------------------------------------------------------
# Caricamento pesi pre-addestrati
# --------------------------------------------------------------------------------------
def resize_pos_embed(pos_embed: torch.Tensor, old_grid, new_grid) -> torch.Tensor:
    """Interpola bicubicamente i position embedding (con slot cls in posizione 0)."""
    if tuple(old_grid) == tuple(new_grid):
        return pos_embed
    cls, grid = pos_embed[:, :1], pos_embed[:, 1:]
    c = grid.shape[-1]
    grid = grid.reshape(1, old_grid[0], old_grid[1], c).permute(0, 3, 1, 2)
    grid = F.interpolate(grid.float(), size=new_grid, mode="bicubic", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, new_grid[0] * new_grid[1], c)
    return torch.cat([cls, grid.to(pos_embed.dtype)], dim=1)


def _hf_to_ours(key: str) -> str | None:
    """Mapping nomi parametri Hugging Face VitPoseForPoseEstimation -> nostri."""
    k = key
    rep = [
        ("backbone.embeddings.patch_embeddings.projection", "backbone.patch_embed.proj"),
        ("backbone.embeddings.position_embeddings", "backbone.pos_embed"),
        ("backbone.encoder.layer.", "backbone.blocks."),
        (".layernorm_before.", ".norm1."),
        (".layernorm_after.", ".norm2."),
        (".attention.output.dense.", ".attn.proj."),
        (".mlp.fc1.", ".mlp.fc1."),
        (".mlp.fc2.", ".mlp.fc2."),
        ("backbone.layernorm.", "backbone.last_norm."),
        ("head.deconv1.", "head.deconv_layers.0."),
        ("head.batchnorm1.", "head.deconv_layers.1."),
        ("head.deconv2.", "head.deconv_layers.3."),
        ("head.batchnorm2.", "head.deconv_layers.4."),
        ("head.conv.", "head.final_layer."),
    ]
    for a, b in rep:
        k = k.replace(a, b)
    return k


def load_vitpose_hf(model: ViTPose, repo_id: str = "usyd-community/vitpose-base",
                    init_final_from_coco: bool = True) -> dict:
    """Carica i pesi ViTPose (COCO) da Hugging Face nel nostro modello PyTorch puro.

    q/k/v separati di HF vengono concatenati nel nostro qkv. L'ultimo layer (17 canali COCO)
    viene adattato a 16 canali MPII copiando i canali delle articolazioni corrispondenti.
    """
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    from .constants import MPII_FROM_COCO

    path = hf_hub_download(repo_id, "model.safetensors")
    sd = load_file(path)
    new_sd, qkv = {}, {}
    for k, v in sd.items():
        if ".attention.attention." in k:
            # backbone.encoder.layer.{i}.attention.attention.{query,key,value}.{weight,bias}
            parts = k.split(".")
            i = int(parts[3])
            which, kind = parts[-2], parts[-1]
            qkv.setdefault((i, kind), {})[which] = v
            continue
        if ".experts." in k or "gate" in k:
            continue
        new_sd[_hf_to_ours(k)] = v
    for (i, kind), d in qkv.items():
        new_sd[f"backbone.blocks.{i}.attn.qkv.{kind}"] = torch.cat([d["query"], d["key"], d["value"]], 0)

    own = model.state_dict()
    # pos embed
    pe = new_sd.get("backbone.pos_embed")
    if pe is not None and pe.shape != own["backbone.pos_embed"].shape:
        n_old = pe.shape[1] - 1
        old_grid = (16, 12) if n_old == 192 else (int(math.sqrt(n_old)),) * 2
        new_sd["backbone.pos_embed"] = resize_pos_embed(pe, old_grid, model.backbone.patch_embed.grid)
    # ultimo layer 17 -> 16
    w = new_sd.pop("head.final_layer.weight", None)
    b = new_sd.pop("head.final_layer.bias", None)
    if init_final_from_coco and w is not None and w.shape[0] == 17:
        fw, fb = own["head.final_layer.weight"].clone(), own["head.final_layer.bias"].clone()
        for mpii_j, coco_j in MPII_FROM_COCO.items():
            fw[mpii_j] = w[coco_j]
            fb[mpii_j] = b[coco_j]
        new_sd["head.final_layer.weight"], new_sd["head.final_layer.bias"] = fw, fb
    missing, unexpected = model.load_state_dict(new_sd, strict=False)
    return {"missing": missing, "unexpected": unexpected, "source": repo_id}


def load_mae_timm(model: ViTPose, name: str = "vit_base_patch16_224.mae") -> dict:
    """Carica i pesi MAE ImageNet (solo backbone) da timm."""
    import timm

    ref = timm.create_model(name, pretrained=True)
    sd = ref.state_dict()
    new_sd = {}
    for k, v in sd.items():
        if k.startswith(("cls_token", "head", "fc_norm")):
            continue
        k2 = k.replace("norm.", "last_norm.") if k.startswith("norm.") else k
        new_sd["backbone." + k2] = v
    pe = new_sd["backbone.pos_embed"]
    n_old = pe.shape[1] - 1
    g = int(math.sqrt(n_old))
    new_sd["backbone.pos_embed"] = resize_pos_embed(pe, (g, g), model.backbone.patch_embed.grid)
    missing, unexpected = model.load_state_dict(new_sd, strict=False)
    return {"missing": missing, "unexpected": unexpected, "source": name}


def build_model(cfg: dict) -> ViTPose:
    img_size = tuple(cfg.get("input_size", [256, 192]))  # (H, W)
    init = cfg.get("init", "coco")
    model = ViTPose(img_size=img_size, num_joints=16,
                    drop_path_rate=cfg.get("drop_path", 0.3),
                    patch_padding=cfg.get("patch_padding", 2),
                    grad_checkpointing=cfg.get("grad_checkpointing", False))
    if init == "coco":
        info = load_vitpose_hf(model, cfg.get("hf_repo", "usyd-community/vitpose-base"))
    elif init == "mae":
        info = load_mae_timm(model, cfg.get("timm_name", "vit_base_patch16_224.mae"))
    else:
        info = {"source": "scratch"}
    model.init_info = info
    return model


def param_groups_lrd(model: ViTPose, base_lr: float, weight_decay: float, layer_decay: float = 0.75):
    """Gruppi di parametri con layer-wise lr decay sulla backbone (decoder a lr pieno).

    layer_id: 0 = patch_embed/pos_embed, i+1 = blocco i, depth+1 = last_norm e decoder.
    Niente weight decay su bias, norm e pos_embed.
    """
    depth = model.backbone.depth
    num_layers = depth + 1
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone.patch_embed") or name == "backbone.pos_embed":
            lid = 0
        elif name.startswith("backbone.blocks."):
            lid = int(name.split(".")[2]) + 1
        else:
            lid = num_layers
        no_wd = p.ndim == 1 or name.endswith(".bias") or "pos_embed" in name
        scale = layer_decay ** (num_layers - lid)
        key = (lid, no_wd)
        if key not in groups:
            groups[key] = {"params": [], "lr": base_lr * scale, "lr_scale": scale,
                           "weight_decay": 0.0 if no_wd else weight_decay}
        groups[key]["params"].append(p)
    return list(groups.values())
