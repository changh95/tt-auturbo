# SPDX-License-Identifier: Apache-2.0
"""Real production 5-model acceptance suite at full native resolutions and sizes.

Defines exact PyTorch ``nn.Module`` architectures, reference metadata loaders,
and multi-stage specifications for five full-scale autonomous driving and
robotics VLA workloads evaluated on Tenstorrent Blackhole p150b:

  1. ``real_yolox_s_640``     — Official Megvii/Autoware YOLOX-S at ``[1, 3, 640, 640]``
                                (``8.97M`` params, ``26.7 GFLOPs``, ``[1, 8400, 85]`` output)
  2. ``real_meteor2_8cam``    — TIER IV METEOR 2 v1.0 Gather form at ``[8, 3, 648, 1152]``
                                + ``400x250`` BEV trunk (``~19.4M`` params, ``~1.44 TFLOPs``,
                                published p150 baseline ``26.7 ms`` MK / ``74.8 ms`` ttnn)
  3. ``real_bevformer_small`` — Autoware BEVFormer-Small at ``[6, 3, 736, 1280]``
                                + ``150x150`` BEV (ResNet-101+DCNv2, 3L enc, 6L dec,
                                ``59.5M`` params, ``1.97 TFLOPs``, published ``49.3 ms``)
  4. ``real_pi05_3b``         — Physical Intelligence Pi-0.5 (``3.617B`` checkpoint,
                                ``2x224x224`` 27L SigLIP + 18L PaliGemma-2B + 10-step
                                18L Gemma-300M AdaRMS Expert, published ``48.4-55.2 ms``)
  5. ``real_groot_n17_3b``    — NVIDIA Isaac GR00T-N1.7-3B (``3.14B`` active / ``3.46B``
                                total, 24L Qwen3-VL ViT + 16L Qwen3-2B + 4L VLAdapter
                                + 4-step 32L DiT, published ``52.4 ms``)

Multi-billion-parameter stages are designed for zero-RAM instantiation under
``with torch.device("meta"):`` so ``torch.export`` gap auditing runs in seconds
with host RSS well below ``1 GiB``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# Reference Source Paths and Metadata Loaders
# =============================================================================

YOLOX_CONFIG_PATH = Path(
    "/home/ubuntu/experiments/tt-models/upstream/AWML/projects/YOLOX/configs/yolox_s_8xb8-300e_coco.py"
)
METEOR2_REF_DIR = Path("/tmp/auturbo_real_models/meteor2/code/tt_meteor2/reference")
BEVFORMER_REF_DIR = Path("/tmp/auturbo_real_models/bevformer/code/tt_bevformer/reference")
PI05_REF_ROOT = Path("/tmp/auturbo_real_models/pi05/code")
PI05_GOLDEN_MANIFEST_PATH = Path("/home/ubuntu/experiments/tt-models/assets/pi05/golden/manifest.json")
GROOT_N17_REF_ROOT = Path("/tmp/auturbo_real_models/groot_n17/code")


def _load_py_module_safely(module_name: str, path: Path) -> Optional[Any]:
    """Import a standalone pure-Python config file if present on disk."""
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_meteor2_metadata() -> Dict[str, Any]:
    """Load exact METEOR 2 v1.0 constants from ``tt_meteor2/reference/config.py``."""
    cfg = _load_py_module_safely("_auturbo_ref_meteor2_cfg", METEOR2_REF_DIR / "config.py")
    if cfg is not None:
        return {
            "source": str(METEOR2_REF_DIR / "config.py"),
            "n_cam": int(cfg.N_CAM),
            "img_h": int(cfg.IMG_H),
            "img_w": int(cfg.IMG_W),
            "feat_h": int(cfg.FEAT_H),
            "feat_w": int(cfg.FEAT_W),
            "c_fpn": int(cfg.C_FPN),
            "c_ctx": int(cfg.C_CTX),
            "n_bins": int(cfg.N_BINS),
            "c_seg2d": int(cfg.C_SEG2D),
            "c_paint": int(cfg.C_PAINT),
            "bev_h": int(cfg.BEV_H),
            "bev_w": int(cfg.BEV_W),
            "lane_h": int(cfg.LANE_H),
            "lane_w": int(cfg.LANE_W),
            "occ_h": int(cfg.OCC_H),
            "occ_w": int(cfg.OCC_W),
            "occ_z": int(cfg.OCC_Z),
            "occ_rows": tuple(int(v) for v in cfg.OCC_ROWS),
            "occ_cols": tuple(int(v) for v in cfg.OCC_COLS),
            "n_occ_classes": int(cfg.N_OCC_CLASSES),
            "n_lane_classes": int(cfg.N_LANE_CLASSES),
            "c_bev0": int(cfg.C_BEV0),
            "c_bev1": int(cfg.C_BEV1),
            "c_fuse": int(cfg.C_FUSE),
            "n_ego": int(cfg.N_EGO),
            "n_tl": int(cfg.N_TL),
            "ego_hist": int(cfg.EGO_HIST),
            "route": int(cfg.ROUTE),
            "ego_kin_out": int(cfg.EGO_KIN_OUT),
        }
    return {
        "source": "embedded_meteor2_v1_defaults",
        "n_cam": 8,
        "img_h": 648,
        "img_w": 1152,
        "feat_h": 162,
        "feat_w": 288,
        "c_fpn": 128,
        "c_ctx": 64,
        "n_bins": 64,
        "c_seg2d": 21,
        "c_paint": 32,
        "bev_h": 400,
        "bev_w": 250,
        "lane_h": 800,
        "lane_w": 500,
        "occ_h": 200,
        "occ_w": 200,
        "occ_z": 16,
        "occ_rows": (100, 300),
        "occ_cols": (25, 225),
        "n_occ_classes": 10,
        "n_lane_classes": 9,
        "c_bev0": 64,
        "c_bev1": 128,
        "c_fuse": 96,
        "n_ego": 42,
        "n_tl": 4,
        "ego_hist": 32,
        "route": 13,
        "ego_kin_out": 26,
    }


def load_bevformer_metadata() -> Dict[str, Any]:
    """Load exact BEVFormer-Small constants from ``tt_bevformer/reference/config.py``."""
    cfg = _load_py_module_safely("_auturbo_ref_bevformer_cfg", BEVFORMER_REF_DIR / "config.py")
    if cfg is not None:
        return {
            "source": str(BEVFORMER_REF_DIR / "config.py"),
            "num_cams": int(cfg.NUM_CAMS),
            "img_hw": tuple(int(v) for v in cfg.IMG_HW),
            "feat_hw": tuple(int(v) for v in cfg.FEAT_HW),
            "bev_h": int(cfg.BEV_H),
            "bev_w": int(cfg.BEV_W),
            "embed": int(cfg.EMBED),
            "num_heads": int(cfg.NUM_HEADS),
            "ffn_dim": int(cfg.FFN_DIM),
            "enc_layers": int(cfg.ENC_LAYERS),
            "dec_layers": int(cfg.DEC_LAYERS),
            "tsa_points": int(cfg.TSA_POINTS),
            "tsa_queue": int(cfg.TSA_QUEUE),
            "sca_points": int(cfg.SCA_POINTS),
            "pillar_points": int(cfg.PILLAR_POINTS),
            "dec_points": int(cfg.DEC_POINTS),
            "num_query": int(cfg.NUM_QUERY),
            "num_classes": int(cfg.NUM_CLASSES),
            "code_size": int(cfg.CODE_SIZE),
            "ln_eps": float(cfg.LN_EPS),
            "resnet_layers": tuple(int(v) for v in cfg.RESNET_LAYERS),
            "resnet_widths": tuple(int(v) for v in cfg.RESNET_WIDTHS),
            "resnet_strides": tuple(int(v) for v in cfg.RESNET_STRIDES),
            "resnet_dcn": tuple(bool(v) for v in cfg.RESNET_DCN),
        }
    return {
        "source": "embedded_bevformer_small_defaults",
        "num_cams": 6,
        "img_hw": (736, 1280),
        "feat_hw": (23, 40),
        "bev_h": 150,
        "bev_w": 150,
        "embed": 256,
        "num_heads": 8,
        "ffn_dim": 512,
        "enc_layers": 3,
        "dec_layers": 6,
        "tsa_points": 4,
        "tsa_queue": 2,
        "sca_points": 8,
        "pillar_points": 4,
        "dec_points": 4,
        "num_query": 900,
        "num_classes": 10,
        "code_size": 10,
        "ln_eps": 1e-5,
        "resnet_layers": (3, 4, 23, 3),
        "resnet_widths": (64, 128, 256, 512),
        "resnet_strides": (1, 2, 2, 2),
        "resnet_dcn": (False, False, True, True),
    }


def load_pi05_metadata() -> Dict[str, Any]:
    """Load exact Pi-0.5 architecture config and golden manifest tensor shapes."""
    cfg_path = PI05_REF_ROOT / "models/experimental/pi0/common/configs.py"
    cfg_mod = _load_py_module_safely("_auturbo_ref_pi05_cfg", cfg_path)
    meta: Dict[str, Any] = {
        "config_source": str(cfg_path) if cfg_mod is not None else "embedded_pi05_defaults",
        "manifest_source": str(PI05_GOLDEN_MANIFEST_PATH) if PI05_GOLDEN_MANIFEST_PATH.is_file() else "embedded",
        "num_cameras": 2,
        "image_size": 224,
        "patch_size": 14,
        "siglip_hidden": 1152,
        "siglip_layers": 27,
        "siglip_heads": 16,
        "siglip_mlp": 4304,
        "siglip_ln_eps": 1e-6,
        "vlm_width": 2048,
        "vlm_depth": 18,
        "vlm_mlp": 16384,
        "vlm_heads": 8,
        "vlm_kv_heads": 1,
        "vlm_head_dim": 256,
        "vlm_vocab_size": 257152,
        "expert_width": 1024,
        "expert_depth": 18,
        "expert_mlp": 4096,
        "expert_heads": 8,
        "expert_kv_heads": 1,
        "expert_head_dim": 256,
        "rms_norm_eps": 1e-6,
        "prompt_len": 224,
        "action_horizon": 50,
        "action_dim": 32,
        "num_steps": 10,
    }
    if cfg_mod is not None:
        pi_cfg = cfg_mod.PI0ModelConfig(pi05=True)
        meta.update(
            {
                "num_cameras": int(pi_cfg.num_cameras),
                "image_size": int(pi_cfg.siglip_config.image_size),
                "patch_size": int(pi_cfg.siglip_config.patch_size),
                "siglip_hidden": int(pi_cfg.siglip_config.hidden_size),
                "siglip_layers": int(pi_cfg.siglip_config.num_hidden_layers),
                "siglip_heads": int(pi_cfg.siglip_config.num_attention_heads),
                "siglip_mlp": int(pi_cfg.siglip_config.intermediate_size),
                "siglip_ln_eps": float(pi_cfg.siglip_config.layer_norm_eps),
                "vlm_width": int(pi_cfg.vlm_config.width),
                "vlm_depth": int(pi_cfg.vlm_config.depth),
                "vlm_mlp": int(pi_cfg.vlm_config.mlp_dim),
                "vlm_heads": int(pi_cfg.vlm_config.num_heads),
                "vlm_kv_heads": int(pi_cfg.vlm_config.num_kv_heads),
                "vlm_head_dim": int(pi_cfg.vlm_config.head_dim),
                "expert_width": int(pi_cfg.expert_config.width),
                "expert_depth": int(pi_cfg.expert_config.depth),
                "expert_mlp": int(pi_cfg.expert_config.mlp_dim),
                "expert_heads": int(pi_cfg.expert_config.num_heads),
                "expert_kv_heads": int(pi_cfg.expert_config.num_kv_heads),
                "expert_head_dim": int(pi_cfg.expert_config.head_dim),
                "rms_norm_eps": float(pi_cfg.vlm_config.rms_norm_eps),
                "action_horizon": int(pi_cfg.action_horizon),
                "action_dim": int(pi_cfg.action_dim),
                "num_steps": int(pi_cfg.num_denoising_steps),
            }
        )
    if PI05_GOLDEN_MANIFEST_PATH.is_file():
        manifest = json.loads(PI05_GOLDEN_MANIFEST_PATH.read_text(encoding="utf-8"))
        meta["num_cameras"] = int(manifest.get("num_cameras", meta["num_cameras"]))
        meta["prompt_len"] = int(manifest.get("prompt_len", meta["prompt_len"]))
        meta["action_horizon"] = int(manifest.get("action_horizon", meta["action_horizon"]))
        meta["action_dim"] = int(manifest.get("action_dim", meta["action_dim"]))
        meta["num_steps"] = int(manifest.get("num_steps", meta["num_steps"]))
        meta["manifest_tensors"] = dict(manifest.get("tensors", {}))
    patches_per_cam = (meta["image_size"] // meta["patch_size"]) ** 2
    meta["patches_per_cam"] = patches_per_cam
    meta["prefix_len"] = meta["num_cameras"] * patches_per_cam + meta["prompt_len"]
    return meta


def load_groot_n17_metadata() -> Dict[str, Any]:
    """Load GR00T-N1.7-3B architecture specification grounded in the reference modules."""
    ref_dir = GROOT_N17_REF_ROOT / "models/experimental/gr00t/reference"
    return {
        "source": str(ref_dir) if ref_dir.is_dir() else "embedded_groot_n17_defaults",
        "num_images": 4,  # 2 cameras x 2 frames (t-15, t)
        "vit_patches_per_image": 448,  # grid_thw = [1, 16, 28] -> 448 patches -> 112 merged tokens
        "vit_patch_in_dim": 1536,  # 3 * 2 * 16 * 16
        "vit_hidden": 1024,
        "vit_layers": 24,
        "vit_heads": 16,
        "vit_mlp": 4096,
        "vit_pos_rows": 2304,  # 48 x 48
        "vit_deepstack_layers": (5, 11, 17),
        "llm_hidden": 2048,
        "llm_layers": 16,
        "llm_heads": 16,
        "llm_kv_heads": 8,
        "llm_head_dim": 128,
        "llm_mlp": 6144,
        "llm_vocab_size": 151936,
        "llm_seq_len": 469,  # 4 * 112 image tokens + 21 prompt/special tokens
        "llm_image_tokens": 448,
        "vla_adapter_layers": 4,
        "vla_adapter_heads": 32,
        "vla_adapter_head_dim": 64,
        "vla_adapter_ff": 8192,
        "dit_layers": 32,
        "dit_width": 1536,
        "dit_heads": 32,
        "dit_head_dim": 48,
        "dit_ff": 6144,
        "dit_out_dim": 1024,
        "action_horizon": 40,
        "max_action_dim": 132,
        "max_state_dim": 64,
        "num_steps": 4,
    }


# =============================================================================
# 1. RealYoloxS640 — Exact Official Megvii/Autoware YOLOX-S @ [1, 3, 640, 640]
# =============================================================================


class _YoloxBaseConv(nn.Module):
    """YOLOX Conv2d + BatchNorm2d(eps=1e-3, momentum=0.03) + SiLU block."""

    def __init__(self, in_channels: int, out_channels: int, ksize: int, stride: int) -> None:
        super().__init__()
        pad = (ksize - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=ksize,
            stride=stride,
            padding=pad,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class _YoloxBottleneck(nn.Module):
    """Standard CSPDarknet bottleneck: 1x1 conv -> 3x3 conv + optional residual."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        shortcut: bool = True,
        expansion: float = 0.5,
    ) -> None:
        super().__init__()
        hidden = int(out_channels * expansion)
        self.conv1 = _YoloxBaseConv(in_channels, hidden, ksize=1, stride=1)
        self.conv2 = _YoloxBaseConv(hidden, out_channels, ksize=3, stride=1)
        self.use_add = shortcut and (in_channels == out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv2(self.conv1(x))
        return x + y if self.use_add else y


class _YoloxCSPLayer(nn.Module):
    """Cross-Stage Partial layer matching official Megvii/mmdet YOLOX CSPLayer."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n: int = 1,
        shortcut: bool = True,
        expansion: float = 0.5,
    ) -> None:
        super().__init__()
        hidden = int(out_channels * expansion)
        self.conv1 = _YoloxBaseConv(in_channels, hidden, ksize=1, stride=1)
        self.conv2 = _YoloxBaseConv(in_channels, hidden, ksize=1, stride=1)
        self.conv3 = _YoloxBaseConv(2 * hidden, out_channels, ksize=1, stride=1)
        self.m = nn.Sequential(
            *[_YoloxBottleneck(hidden, hidden, shortcut=shortcut, expansion=1.0) for _ in range(n)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_1 = self.m(self.conv1(x))
        x_2 = self.conv2(x)
        return self.conv3(torch.cat((x_1, x_2), dim=1))


class _YoloxSPPBottleneck(nn.Module):
    """Spatial Pyramid Pooling bottleneck with kernel sizes ``(5, 9, 13)``."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes: Tuple[int, ...] = (5, 9, 13),
    ) -> None:
        super().__init__()
        hidden = in_channels // 2
        self.conv1 = _YoloxBaseConv(in_channels, hidden, ksize=1, stride=1)
        self.m = nn.ModuleList(
            [nn.MaxPool2d(kernel_size=ks, stride=1, padding=ks // 2) for ks in kernel_sizes]
        )
        self.conv2 = _YoloxBaseConv(hidden * (len(kernel_sizes) + 1), out_channels, ksize=1, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        pooled = [x] + [pool(x) for pool in self.m]
        return self.conv2(torch.cat(pooled, dim=1))


class _YoloxFocus(nn.Module):
    """Exact official Megvii YOLOX Focus stem (2x2 space-to-depth slice + 3x3 conv)."""

    def __init__(self, in_channels: int = 3, out_channels: int = 32, ksize: int = 3, stride: int = 1) -> None:
        super().__init__()
        self.conv = _YoloxBaseConv(in_channels * 4, out_channels, ksize=ksize, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patch_top_left = x[..., 0::2, 0::2]
        patch_bot_left = x[..., 1::2, 0::2]
        patch_top_right = x[..., 0::2, 1::2]
        patch_bot_right = x[..., 1::2, 1::2]
        stacked = torch.cat((patch_top_left, patch_bot_left, patch_top_right, patch_bot_right), dim=1)
        return self.conv(stacked)


class RealYoloxS640(nn.Module):
    """Exact official Megvii/Autoware YOLOX-S detector at ``[1, 3, 640, 640]``.

    Matches ``yolox_s_8xb8-300e_coco.py`` (``deepen_factor=0.33``,
    ``widen_factor=0.5``, ``spp_kernal_sizes=(5, 9, 13)``, ``YOLOXPAFPN``,
    ``YOLOXHead(num_classes=80, feat_channels=128, stacked_convs=2)``).
    Produces the official flattened ONNX output ``[1, 8400, 85]``
    (``80*80 + 40*40 + 20*20 = 8400`` anchors, ``4 + 1 + 80 = 85`` channels).
    """

    def __init__(self, num_classes: int = 80, feat_channels: int = 128) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.feat_channels = feat_channels

        # CSPDarknet backbone (widen_factor=0.5, deepen_factor=0.33 -> depths 1, 3, 3, 1)
        self.stem = _YoloxFocus(3, 32, ksize=3, stride=1)
        self.dark2 = nn.Sequential(
            _YoloxBaseConv(32, 64, ksize=3, stride=2),
            _YoloxCSPLayer(64, 64, n=1, shortcut=True),
        )
        self.dark3 = nn.Sequential(
            _YoloxBaseConv(64, 128, ksize=3, stride=2),
            _YoloxCSPLayer(128, 128, n=3, shortcut=True),
        )
        self.dark4 = nn.Sequential(
            _YoloxBaseConv(128, 256, ksize=3, stride=2),
            _YoloxCSPLayer(256, 256, n=3, shortcut=True),
        )
        self.dark5 = nn.Sequential(
            _YoloxBaseConv(256, 512, ksize=3, stride=2),
            _YoloxSPPBottleneck(512, 512, kernel_sizes=(5, 9, 13)),
            _YoloxCSPLayer(512, 512, n=1, shortcut=False),
        )

        # YOLOXPAFPN neck (in_channels=[128, 256, 512])
        self.lateral_conv0 = _YoloxBaseConv(512, 256, ksize=1, stride=1)
        self.C3_p4 = _YoloxCSPLayer(512, 256, n=1, shortcut=False)
        self.reduce_conv1 = _YoloxBaseConv(256, 128, ksize=1, stride=1)
        self.C3_p3 = _YoloxCSPLayer(256, 128, n=1, shortcut=False)
        self.bu_conv2 = _YoloxBaseConv(128, 128, ksize=3, stride=2)
        self.C3_n3 = _YoloxCSPLayer(256, 256, n=1, shortcut=False)
        self.bu_conv1 = _YoloxBaseConv(256, 256, ksize=3, stride=2)
        self.C3_n4 = _YoloxCSPLayer(512, 512, n=1, shortcut=False)

        # Decoupled YOLOXHead across P3@80x80, P4@40x40, P5@20x20
        in_channels = (128, 256, 512)
        self.stems = nn.ModuleList([_YoloxBaseConv(c, feat_channels, ksize=1, stride=1) for c in in_channels])
        self.cls_convs = nn.ModuleList(
            [
                nn.Sequential(
                    _YoloxBaseConv(feat_channels, feat_channels, ksize=3, stride=1),
                    _YoloxBaseConv(feat_channels, feat_channels, ksize=3, stride=1),
                )
                for _ in in_channels
            ]
        )
        self.reg_convs = nn.ModuleList(
            [
                nn.Sequential(
                    _YoloxBaseConv(feat_channels, feat_channels, ksize=3, stride=1),
                    _YoloxBaseConv(feat_channels, feat_channels, ksize=3, stride=1),
                )
                for _ in in_channels
            ]
        )
        self.cls_preds = nn.ModuleList(
            [nn.Conv2d(feat_channels, num_classes, kernel_size=1, stride=1, padding=0, bias=True) for _ in in_channels]
        )
        self.reg_preds = nn.ModuleList(
            [nn.Conv2d(feat_channels, 4, kernel_size=1, stride=1, padding=0, bias=True) for _ in in_channels]
        )
        self.obj_preds = nn.ModuleList(
            [nn.Conv2d(feat_channels, 1, kernel_size=1, stride=1, padding=0, bias=True) for _ in in_channels]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.dark2(x)
        c3 = self.dark3(x)
        c4 = self.dark4(c3)
        c5 = self.dark5(c4)

        fpn_out0 = self.lateral_conv0(c5)
        f_out0 = F.interpolate(fpn_out0, scale_factor=2.0, mode="nearest")
        f_out0 = self.C3_p4(torch.cat((f_out0, c4), dim=1))

        fpn_out1 = self.reduce_conv1(f_out0)
        f_out1 = F.interpolate(fpn_out1, scale_factor=2.0, mode="nearest")
        p3 = self.C3_p3(torch.cat((f_out1, c3), dim=1))

        p_out1 = self.bu_conv2(p3)
        p4 = self.C3_n3(torch.cat((p_out1, fpn_out1), dim=1))

        p_out0 = self.bu_conv1(p4)
        p5 = self.C3_n4(torch.cat((p_out0, fpn_out0), dim=1))

        outs: List[torch.Tensor] = []
        for idx, feat in enumerate((p3, p4, p5)):
            h = self.stems[idx](feat)
            cls_feat = self.cls_convs[idx](h)
            reg_feat = self.reg_convs[idx](h)
            cls_out = self.cls_preds[idx](cls_feat)
            reg_out = self.reg_preds[idx](reg_feat)
            obj_out = self.obj_preds[idx](reg_feat)
            scale_out = torch.cat((reg_out, obj_out.sigmoid(), cls_out.sigmoid()), dim=1)
            outs.append(scale_out.flatten(2))
        return torch.cat(outs, dim=2).transpose(1, 2)


# =============================================================================
# 2. RealMeteor2BackboneFPN & RealMeteor2BevTrunk — Exact METEOR 2 v1.0
# =============================================================================


class _Meteor2ResBlock(nn.Module):
    """Two-conv residual block matching METEOR 2 ``resblock`` (folded BN)."""

    def __init__(self, channels: int, dilation: int = 1, relu_out: bool = True) -> None:
        super().__init__()
        self.a = nn.Conv2d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=True)
        self.b = nn.Conv2d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=True)
        self.relu_out = relu_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x + self.b(F.relu(self.a(x)))
        return F.relu(y) if self.relu_out else y


class _Meteor2BasicBlock(nn.Module):
    """ResNet-18 BasicBlock with folded BatchNorm matching ``Meteor2Net.basic``."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.downsample = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=True)
            if (stride != 1 or in_channels != out_channels)
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv2(F.relu(self.conv1(x)))
        idt = self.downsample(x) if self.downsample is not None else x
        return F.relu(h + idt)


class RealMeteor2BackboneFPN(nn.Module):
    """Exact METEOR 2 v1.0 single-camera image encoder + FPN + 2D heads.

    Input: ``[1, 3, 648, 1152]`` (repeated ``8x`` via ``MAP_AXIS`` across the
    8 surround cameras of TIER IV's DRS rig).
    Outputs:
      - ``ctx``:   ``[1, 64, 162, 288]`` (context features after ``pp_mix``)
      - ``depth``: ``[1, 64, 162, 288]`` (64-bin depth probabilities via softmax)
      - ``paint``: ``[1, 32, 162, 288]`` (stride-4 paint features from ``c1``)
      - ``seg2d``: ``[1, 21, 162, 288]`` (21-class 2D semantic logits)
    """

    def __init__(self) -> None:
        super().__init__()
        cfg = load_meteor2_metadata()
        c_fpn = cfg["c_fpn"]
        c_ctx = cfg["c_ctx"]
        n_bins = cfg["n_bins"]
        c_seg2d = cfg["c_seg2d"]
        c_paint = cfg["c_paint"]

        # ResNet-18 backbone (BN folded into conv weights/biases as in meteor2_gather.onnx)
        self.stem0 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1_0 = _Meteor2BasicBlock(64, 64, stride=1)
        self.layer1_1 = _Meteor2BasicBlock(64, 64, stride=1)
        self.layer2_0 = _Meteor2BasicBlock(64, 128, stride=2)
        self.layer2_1 = _Meteor2BasicBlock(128, 128, stride=1)
        self.layer3_0 = _Meteor2BasicBlock(128, 256, stride=2)
        self.layer3_1 = _Meteor2BasicBlock(256, 256, stride=1)
        self.layer4_0 = _Meteor2BasicBlock(256, 512, stride=2)
        self.layer4_1 = _Meteor2BasicBlock(512, 512, stride=1)

        # Top-down FPN (lat4..lat1, nearest upsamples, smooth, f_x)
        self.lat4 = nn.Conv2d(512, c_fpn, kernel_size=1, bias=True)
        self.lat3 = nn.Conv2d(256, c_fpn, kernel_size=1, bias=True)
        self.lat2 = nn.Conv2d(128, c_fpn, kernel_size=1, bias=True)
        self.lat1 = nn.Conv2d(64, c_fpn, kernel_size=1, bias=True)
        self.smooth = nn.Conv2d(c_fpn, c_fpn, kernel_size=3, padding=1, bias=True)
        self.f_x = _Meteor2ResBlock(c_fpn, dilation=1, relu_out=True)

        # 2D image-space heads
        self.seg2d = nn.Conv2d(c_fpn, c_seg2d, kernel_size=1, bias=True)
        self.ctx0 = nn.Conv2d(c_fpn, 96, kernel_size=3, padding=1, bias=True)
        self.ctx1 = nn.Conv2d(96, c_ctx, kernel_size=1, bias=True)
        self.seg_proj = nn.Conv2d(c_seg2d, c_ctx, kernel_size=1, bias=True)
        self.pp_mix = _Meteor2ResBlock(c_ctx, dilation=1, relu_out=False)

        self.depth0 = nn.Conv2d(c_fpn, 96, kernel_size=3, padding=1, bias=True)
        self.depth_x = _Meteor2ResBlock(96, dilation=1, relu_out=True)
        self.depth1 = nn.Conv2d(96, n_bins, kernel_size=1, bias=True)

        self.paint0 = nn.Conv2d(64, c_paint, kernel_size=1, bias=True)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s = self.maxpool(F.relu(self.stem0(x)))
        c1 = self.layer1_1(self.layer1_0(s))
        c2 = self.layer2_1(self.layer2_0(c1))
        c3 = self.layer3_1(self.layer3_0(c2))
        c4 = self.layer4_1(self.layer4_0(c3))

        p3 = self.lat3(c3) + F.interpolate(self.lat4(c4), size=(41, 72), mode="nearest")
        p2 = self.lat2(c2) + F.interpolate(p3, size=(81, 144), mode="nearest")
        sm = F.relu(self.smooth(p2))
        p1 = F.interpolate(sm, size=(162, 288), mode="nearest") + self.lat1(c1)
        fx = self.f_x(p1)

        seg = self.seg2d(fx)
        ctx = self.ctx1(F.relu(self.ctx0(fx))) + self.seg_proj(F.softmax(seg, dim=1))
        ctx = self.pp_mix(ctx)

        d = self.depth_x(F.relu(self.depth0(fx)))
        depth_prob = F.softmax(self.depth1(d), dim=1)
        paint = F.relu(self.paint0(c1))
        return ctx, depth_prob, paint, seg


class RealMeteor2BevTrunk(nn.Module):
    """Exact METEOR 2 v1.0 BEV encoder and multi-task heads.

    Inputs:
      - ``lift``:      ``[1, 64, 400, 250]`` lifted BEV context features
      - ``paint_bev``: ``[1, 32, 400, 250]`` lifted BEV paint features

    Outputs (matching ``tt_meteor2/reference/config.py::DEMO_OUTPUTS``):
      ``(lane_logit, hm, reg, stationary, risk, traj, ego, ego_path_6s, tl, occ_logit)``
    """

    def __init__(self) -> None:
        super().__init__()
        cfg = load_meteor2_metadata()
        c_ctx = cfg["c_ctx"]
        c_paint = cfg["c_paint"]
        c_b0 = cfg["c_bev0"]
        c_b1 = cfg["c_bev1"]
        c_fuse = cfg["c_fuse"]
        self.bev_hw = (cfg["bev_h"], cfg["bev_w"])
        self.lane_hw = (cfg["lane_h"], cfg["lane_w"])
        self.occ_rows = cfg["occ_rows"]
        self.occ_cols = cfg["occ_cols"]
        self.occ_shape = (1, cfg["n_occ_classes"], cfg["occ_z"], cfg["occ_h"], cfg["occ_w"])

        # BEV encoder (b0, b1 with dilation 1/2/4, up_lat + fuse)
        self.b0_0 = nn.Conv2d(c_ctx, c_b0, kernel_size=3, padding=1, bias=True)
        self.b0_1 = _Meteor2ResBlock(c_b0, dilation=1, relu_out=True)
        self.b1_0 = nn.Conv2d(c_b0, c_b1, kernel_size=3, stride=2, padding=1, bias=True)
        self.b1_1 = _Meteor2ResBlock(c_b1, dilation=1, relu_out=True)
        self.b1_2 = _Meteor2ResBlock(c_b1, dilation=2, relu_out=True)
        self.b1_3 = _Meteor2ResBlock(c_b1, dilation=4, relu_out=True)
        self.up_lat = nn.Conv2d(c_b1, c_b0, kernel_size=1, bias=True)
        self.fuse_0 = nn.Conv2d(c_b0, c_fuse, kernel_size=3, padding=1, bias=True)
        self.fuse_1 = _Meteor2ResBlock(c_fuse, dilation=1, relu_out=True)

        # 3D detection, parked, risk, and agent future heads
        self.det_0 = nn.Conv2d(c_fuse, c_fuse, kernel_size=3, padding=1, bias=True)
        self.det_1 = _Meteor2ResBlock(c_fuse, dilation=1, relu_out=True)
        self.det_2 = _Meteor2ResBlock(c_fuse, dilation=2, relu_out=True)
        self.hm = nn.Conv2d(c_fuse, 2, kernel_size=1, bias=True)
        self.hm_x = nn.Conv2d(c_fuse, 2, kernel_size=1, bias=True)
        self.reg = nn.Conv2d(c_fuse, 6, kernel_size=1, bias=True)
        self.reg_x = nn.Conv2d(c_fuse, 6, kernel_size=1, bias=True)
        self.stationary = nn.Conv2d(c_fuse, 1, kernel_size=1, bias=True)
        self.risk = nn.Conv2d(c_fuse, 1, kernel_size=1, bias=True)
        self.traj_0 = nn.Conv2d(c_fuse, c_fuse, kernel_size=3, padding=1, bias=True)
        self.traj_1 = nn.Conv2d(c_fuse, 39, kernel_size=1, bias=True)

        # High-resolution 800x500 lane segmentation head
        self.lane_0 = nn.Conv2d(c_fuse, 48, kernel_size=3, padding=1, bias=True)
        self.seg_x0 = _Meteor2ResBlock(48, dilation=1, relu_out=True)
        self.gipm_0 = nn.Conv2d(c_paint, 48, kernel_size=3, padding=1, bias=True)
        self.gipm_1 = nn.Conv2d(48, 48, kernel_size=1, bias=True)
        self.seg_up = nn.Conv2d(48, 48, kernel_size=3, padding=1, bias=True)
        self.seg_x1 = _Meteor2ResBlock(48, dilation=1, relu_out=True)
        self.lane_2 = nn.Conv2d(48, cfg["n_lane_classes"], kernel_size=1, bias=True)
        self.seg_o = nn.Conv2d(48, cfg["n_lane_classes"], kernel_size=1, bias=True)

        # 3D semantic occupancy head (on 200x200 center crop)
        self.occ_stem = nn.Conv2d(c_fuse, 128, kernel_size=3, padding=1, bias=True)
        self.occ_mid = _Meteor2ResBlock(128, dilation=1, relu_out=True)
        self.occ_mid2_0 = _Meteor2ResBlock(128, dilation=1, relu_out=True)
        self.occ_mid2_1 = _Meteor2ResBlock(128, dilation=1, relu_out=True)
        self.occ_head = nn.Conv2d(128, cfg["n_occ_classes"] * cfg["occ_z"], kernel_size=1, bias=True)

        # Ego planner, kinematic refiner, and traffic-light classifier
        self.ego_stem_0 = nn.Conv2d(c_b1, c_b1, kernel_size=3, stride=2, padding=1, bias=True)
        self.ego_stem_1 = nn.Conv2d(c_b1, c_b1, kernel_size=3, stride=2, padding=1, bias=True)
        self.ego_pool = nn.AvgPool2d(kernel_size=(10, 8), stride=(10, 8))
        self.tl = nn.Linear(2560, cfg["n_tl"])
        self.ego_mlp_0 = nn.Linear(2561, 256)
        self.ae_hist_0 = nn.Linear(cfg["ego_hist"], 128)
        self.ae_hist_2 = nn.Linear(128, 256)
        self.ego_mlp_2 = nn.Linear(256, cfg["n_ego"])
        self.ego_kin_bevtok = nn.Conv2d(c_b1, 16, kernel_size=1, bias=True)
        self.ego_kin_bevproj_0 = nn.Linear(2560, 512)
        self.ego_kin_bevproj_2 = nn.Linear(512, 256)
        self.ego_kin_0 = nn.Linear(3132, 512)
        self.ego_kin_2 = nn.Linear(512, 512)
        self.ego_kin_4 = nn.Linear(512, cfg["ego_kin_out"])

        # Fixed graph constants (pooling projections, 6s path matrices, default ego inputs)
        self.register_buffer("kin_ph", torch.zeros(16, 200))
        self.register_buffer("kin_pw", torch.zeros(125, 10))
        self.register_buffer("path_a", torch.zeros(12, 12))
        self.register_buffer("path_b", torch.zeros(12, 12))
        self.register_buffer("default_v0", torch.zeros(1, 1))
        self.register_buffer("default_acc", torch.zeros(1, 1))
        self.register_buffer("default_ego_hist", torch.zeros(1, cfg["ego_hist"]))
        self.register_buffer("default_route", torch.zeros(1, 1, cfg["route"]))

    def forward(
        self,
        lift: torch.Tensor,
        paint_bev: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        b0 = self.b0_1(F.relu(self.b0_0(lift)))
        b1 = self.b1_3(self.b1_2(self.b1_1(F.relu(self.b1_0(b0)))))
        up = F.interpolate(self.up_lat(b1), size=self.bev_hw, mode="nearest")
        fuse = self.fuse_1(F.relu(self.fuse_0(b0 + up)))

        # Detection heads
        d = self.det_2(self.det_1(F.relu(self.det_0(fuse))))
        hm = self.hm(fuse) + self.hm_x(d)
        reg = self.reg(fuse) + self.reg_x(d)
        stationary = self.stationary(fuse)
        risk = self.risk(fuse)
        traj = self.traj_1(F.relu(self.traj_0(fuse)))

        # Lane head
        l0 = self.seg_x0(F.relu(self.lane_0(fuse)))
        pu = F.interpolate(paint_bev, size=self.lane_hw, mode="nearest")
        g = self.gipm_1(F.relu(self.gipm_0(pu)))
        a13 = F.interpolate(l0, size=self.lane_hw, mode="nearest") + g
        s = self.seg_x1(F.relu(self.seg_up(a13)))
        lane_logit = self.lane_2(a13) + self.seg_o(s)

        # Ego / traffic-light heads
        e = F.relu(self.ego_stem_1(F.relu(self.ego_stem_0(b1))))
        flat = self.ego_pool(e).reshape(1, 2560)
        tl = self.tl(flat)
        cat6 = torch.cat((flat, self.default_v0), dim=1)
        h = F.relu(self.ego_mlp_0(cat6) + self.ae_hist_2(F.relu(self.ae_hist_0(self.default_ego_hist))))
        ego = self.ego_mlp_2(h)

        tok = self.ego_kin_bevtok(b1)
        tok = torch.matmul(torch.matmul(self.kin_ph, tok), self.kin_pw)
        bp = F.relu(self.ego_kin_bevproj_2(F.relu(self.ego_kin_bevproj_0(tok.reshape(1, 2560)))))
        cat7 = torch.cat((cat6, h, self.default_ego_hist, self.default_acc * (1.0 / 3.0), bp), dim=1)
        traj12 = ego[:, 0:36].reshape(1, 3, 12)
        score = ego[:, 36:39].reshape(1, 3, 1)
        rt = self.default_route.expand(1, 3, -1)
        kin_in = torch.cat((cat7[:, None, :].expand(1, 3, -1), traj12 * 0.1, score, rt), dim=2)
        k = self.ego_kin_4(F.relu(self.ego_kin_2(F.relu(self.ego_kin_0(kin_in)))))
        tail = torch.matmul(traj12, self.path_a) + torch.matmul(k[:, :, 0:12], self.path_b)
        ego_path_6s = torch.cat((traj12.reshape(1, 3, 6, 2), tail.reshape(1, 3, 6, 2)), dim=2)

        # Occupancy head
        r0, r1 = self.occ_rows
        c0, c1 = self.occ_cols
        crop = fuse[:, :, r0:r1, c0:c1]
        o = self.occ_mid2_1(self.occ_mid2_0(self.occ_mid(F.relu(self.occ_stem(crop)))))
        occ_logit = self.occ_head(o).reshape(*self.occ_shape)
        return lane_logit, hm, reg, stationary, risk, traj, ego, ego_path_6s, tl, occ_logit


# =============================================================================
# 3. RealBevFormerSmall — Exact BEVFormer-Small (59.5M, 6x736x1280 + 150x150)
# =============================================================================


class _BevFormerDCNv2(nn.Module):
    """Modulated Deformable Conv2d matching ``tt_bevformer/reference/ops.py::mdcn``."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv_offset = nn.Conv2d(channels, 27, kernel_size=3, padding=1, bias=True)
        self.weight = nn.Parameter(torch.empty(channels, channels, 3, 3))
        self.bias = nn.Parameter(torch.empty(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        off_mask = self.conv_offset(x)
        o1, o2, m = torch.chunk(off_mask, 3, dim=1)
        offset = torch.cat((o1, o2), dim=1)
        mask = torch.sigmoid(m)
        by = (torch.arange(h, device=x.device, dtype=x.dtype) - 1.0).view(1, h, 1)
        bx = (torch.arange(w, device=x.device, dtype=x.dtype) - 1.0).view(1, 1, w)
        out: Optional[torch.Tensor] = None
        for i in range(3):
            for j in range(3):
                k = i * 3 + j
                py = by + float(i) + offset[:, 2 * k]
                px = bx + float(j) + offset[:, 2 * k + 1]
                grid = torch.stack(((2.0 * px + 1.0) / float(w) - 1.0, (2.0 * py + 1.0) / float(h) - 1.0), dim=-1)
                sampled = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
                sampled = sampled * mask[:, k : k + 1]
                contrib = F.conv2d(sampled, self.weight[:, :, i : i + 1, j : j + 1])
                out = contrib if out is None else (out + contrib)
        assert out is not None
        return out + self.bias.view(1, -1, 1, 1)


class _BevFormerBottleneck(nn.Module):
    """Caffe-style ResNet-101 bottleneck (stride on 1x1 conv1; DCNv2 on stages 3-4)."""

    def __init__(
        self,
        in_channels: int,
        width: int,
        stride: int = 1,
        use_dcn: bool = False,
        downsample: bool = False,
    ) -> None:
        super().__init__()
        out_channels = width * 4
        self.conv1 = nn.Conv2d(in_channels, width, kernel_size=1, stride=stride, bias=True)
        self.conv2: nn.Module = (
            _BevFormerDCNv2(width)
            if use_dcn
            else nn.Conv2d(width, width, kernel_size=3, stride=1, padding=1, bias=True)
        )
        self.conv3 = nn.Conv2d(width, out_channels, kernel_size=1, bias=True)
        self.downsample = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=True)
            if downsample
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = F.relu(self.conv1(x))
        t = F.relu(self.conv2(t))
        t = self.conv3(t)
        idt = self.downsample(x) if self.downsample is not None else x
        return F.relu(t + idt)


class RealBevFormerBackboneFPN(nn.Module):
    """Exact BEVFormer-Small ResNet-101+DCNv2 backbone + 1-level C5 FPN.

    Single-camera input ``[1, 3, 736, 1280]`` -> ``[1, 256, 23, 40]``
    (executed ``6x`` via ``MAP_AXIS`` for the 6 nuScenes surround cameras).
    """

    def __init__(self) -> None:
        super().__init__()
        cfg = load_bevformer_metadata()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        blocks: List[nn.Module] = []
        cin = 64
        for n_blk, width, stride, dcn in zip(
            cfg["resnet_layers"], cfg["resnet_widths"], cfg["resnet_strides"], cfg["resnet_dcn"]
        ):
            for b in range(n_blk):
                st = stride if b == 0 else 1
                blocks.append(_BevFormerBottleneck(cin, width, stride=st, use_dcn=dcn, downsample=(b == 0)))
                cin = width * 4
        self.blocks = nn.ModuleList(blocks)
        self.lateral_conv = nn.Conv2d(2048, cfg["embed"], kernel_size=1, bias=True)
        self.fpn_conv = nn.Conv2d(cfg["embed"], cfg["embed"], kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.maxpool(F.relu(self.conv1(x)))
        for blk in self.blocks:
            y = blk(y)
        return self.fpn_conv(self.lateral_conv(y))


def _msda_single_level(
    value: torch.Tensor,
    spatial_hw: Tuple[int, int],
    reference_points: torch.Tensor,
    sampling_offsets: torch.Tensor,
    attention_weights: torch.Tensor,
) -> torch.Tensor:
    """Single-level MultiScaleDeformableAttn matching ``tt_bevformer/reference/ops.py::msda``."""
    n_batch, _, n_heads, head_dim = value.shape
    q_len = reference_points.shape[1]
    pg = reference_points.shape[-1] // 2
    n_pts = attention_weights.shape[-1]
    h_lvl, w_lvl = spatial_hw
    weights = torch.softmax(attention_weights, dim=-1).view(n_batch, q_len, n_heads, n_pts)
    offsets = sampling_offsets.view(n_batch, q_len, n_heads, n_pts, 2)
    ref = reference_points.view(n_batch, q_len, 1, pg, 2)
    ref_p = ref[:, :, :, [p % pg for p in range(n_pts)], :]
    norm = torch.tensor([float(w_lvl), float(h_lvl)], device=value.device, dtype=value.dtype)
    loc = ref_p + offsets / norm
    grid = (2.0 * loc - 1.0).permute(0, 2, 1, 3, 4).reshape(n_batch * n_heads, q_len, n_pts, 2)
    v_map = value.permute(0, 2, 3, 1).reshape(n_batch * n_heads, head_dim, h_lvl, w_lvl)
    sampled = F.grid_sample(v_map, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    wl = weights.permute(0, 2, 1, 3).reshape(n_batch * n_heads, 1, q_len, n_pts)
    out = (sampled * wl).sum(-1)
    return out.view(n_batch, n_heads, head_dim, q_len).permute(0, 3, 1, 2).contiguous()


class _BevFormerEncoderLayer(nn.Module):
    """BEVFormer-Small encoder block: TSA -> LN -> SCA -> LN -> FFN -> LN."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        e = cfg["embed"]
        h = cfg["num_heads"]
        ffn = cfg["ffn_dim"]
        eps = cfg["ln_eps"]
        self.e, self.h, self.d = e, h, e // h
        self.bev_hw = (cfg["bev_h"], cfg["bev_w"])
        self.feat_hw = cfg["feat_hw"]
        self.feat_len = cfg["feat_hw"][0] * cfg["feat_hw"][1]
        self.num_cams = cfg["num_cams"]
        self.tsa_pts = cfg["tsa_points"]
        self.tsa_q = cfg["tsa_queue"]
        self.sca_pts = cfg["sca_points"]
        self.pillar_pts = cfg["pillar_points"]

        self.tsa_v = nn.Linear(e, e)
        self.tsa_off = nn.Linear(2 * e, h * self.tsa_q * self.tsa_pts * 2)
        self.tsa_aw = nn.Linear(2 * e, h * self.tsa_q * self.tsa_pts)
        self.tsa_out = nn.Linear(e, e)
        self.norm0 = nn.LayerNorm(e, eps=eps)

        self.sca_v = nn.Linear(e, e)
        self.sca_off = nn.Linear(e, h * self.sca_pts * 2)
        self.sca_aw = nn.Linear(e, h * self.sca_pts)
        self.sca_out = nn.Linear(e, e)
        self.norm1 = nn.LayerNorm(e, eps=eps)

        self.ffn1 = nn.Linear(e, ffn)
        self.ffn2 = nn.Linear(ffn, e)
        self.norm2 = nn.LayerNorm(e, eps=eps)

    def forward(
        self,
        query: torch.Tensor,
        bev_pos: torch.Tensor,
        prev_rot: torch.Tensor,
        value: torch.Tensor,
        hybrid_ref: torch.Tensor,
        ref_cam: torch.Tensor,
        mask_n: torch.Tensor,
    ) -> torch.Tensor:
        q_len = query.shape[0]
        q_pos = query + bev_pos
        value2 = torch.stack((prev_rot, query), dim=0)
        qcat = torch.cat((value2[0], q_pos), dim=-1).view(1, q_len, 2 * self.e)
        v_tsa = self.tsa_v(value2).view(self.tsa_q, q_len, self.h, self.d)
        off_tsa = (
            self.tsa_off(qcat)
            .view(1, q_len, self.h, self.tsa_q, self.tsa_pts, 2)
            .permute(0, 3, 1, 2, 4, 5)
            .reshape(self.tsa_q, q_len, self.h, self.tsa_pts * 2)
        )
        aw_tsa = (
            self.tsa_aw(qcat)
            .view(1, q_len, self.h, self.tsa_q, self.tsa_pts)
            .permute(0, 3, 1, 2, 4)
            .reshape(self.tsa_q, q_len, self.h, self.tsa_pts)
        )
        out_tsa = _msda_single_level(v_tsa, self.bev_hw, hybrid_ref, off_tsa, aw_tsa).flatten(2)
        query = self.norm0(self.tsa_out(out_tsa.mean(0)) + query)

        qr = query.unsqueeze(0).expand(self.num_cams, q_len, self.e)
        v_sca = self.sca_v(value).view(self.num_cams, self.feat_len, self.h, self.d)
        off_sca = self.sca_off(qr).view(self.num_cams, q_len, self.h, self.sca_pts * 2)
        aw_sca = self.sca_aw(qr).view(self.num_cams, q_len, self.h, self.sca_pts)
        out_sca = _msda_single_level(
            v_sca,
            self.feat_hw,
            ref_cam.reshape(self.num_cams, q_len, 1, self.pillar_pts * 2),
            off_sca,
            aw_sca,
        ).flatten(2)
        slots = (out_sca * mask_n).sum(0)
        query = self.norm1(self.sca_out(slots) + query)
        return self.norm2(query + self.ffn2(F.relu(self.ffn1(query))))


class _BevFormerDecoderLayer(nn.Module):
    """BEVFormer-Small DETR decoder layer + iterative box cls/reg branch."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        e = cfg["embed"]
        h = cfg["num_heads"]
        ffn = cfg["ffn_dim"]
        eps = cfg["ln_eps"]
        self.e, self.h, self.d = e, h, e // h
        self.bev_hw = (cfg["bev_h"], cfg["bev_w"])
        self.bev_q = cfg["bev_h"] * cfg["bev_w"]
        self.dec_pts = cfg["dec_points"]

        self.wq = nn.Linear(e, e)
        self.wk = nn.Linear(e, e)
        self.wv = nn.Linear(e, e)
        self.out_proj = nn.Linear(e, e)
        self.norm0 = nn.LayerNorm(e, eps=eps)

        self.cross_v = nn.Linear(e, e)
        self.cross_off = nn.Linear(e, h * self.dec_pts * 2)
        self.cross_aw = nn.Linear(e, h * self.dec_pts)
        self.cross_out = nn.Linear(e, e)
        self.norm1 = nn.LayerNorm(e, eps=eps)

        self.ffn1 = nn.Linear(e, ffn)
        self.ffn2 = nn.Linear(ffn, e)
        self.norm2 = nn.LayerNorm(e, eps=eps)

        self.cls0 = nn.Linear(e, e)
        self.cls_ln0 = nn.LayerNorm(e, eps=eps)
        self.cls1 = nn.Linear(e, e)
        self.cls_ln1 = nn.LayerNorm(e, eps=eps)
        self.cls2 = nn.Linear(e, cfg["num_classes"])
        self.reg0 = nn.Linear(e, e)
        self.reg1 = nn.Linear(e, e)
        self.reg2 = nn.Linear(e, cfg["code_size"])

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        bev: torch.Tensor,
        ref: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_q = x.shape[0]
        qk = x + pos
        q = self.wq(qk).view(1, n_q, self.h, self.d).transpose(1, 2)
        k = self.wk(qk).view(1, n_q, self.h, self.d).transpose(1, 2)
        v = self.wv(x).view(1, n_q, self.h, self.d).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = self.norm0(x + self.out_proj(attn.transpose(1, 2).reshape(n_q, self.e)))

        qv = (x + pos).view(1, n_q, self.e)
        vc = self.cross_v(bev.view(1, self.bev_q, self.e)).view(1, self.bev_q, self.h, self.d)
        oc = self.cross_off(qv).view(1, n_q, self.h, self.dec_pts * 2)
        ac = self.cross_aw(qv).view(1, n_q, self.h, self.dec_pts)
        co = _msda_single_level(vc, self.bev_hw, ref[:, :2].view(1, n_q, 1, 2), oc, ac).flatten(2).view(n_q, self.e)
        x = self.norm1(x + self.cross_out(co))
        x = self.norm2(x + self.ffn2(F.relu(self.ffn1(x))))

        cls = self.cls2(F.relu(self.cls_ln1(self.cls1(F.relu(self.cls_ln0(self.cls0(x)))))))
        reg = self.reg2(F.relu(self.reg1(F.relu(self.reg0(x)))))
        ref_cl = ref.clamp(1e-5, 1.0 - 1e-5)
        inv_ref = torch.log(ref_cl / (1.0 - ref_cl))
        ref_new = torch.sigmoid(torch.cat((reg[:, 0:2] + inv_ref[:, 0:2], reg[:, 4:5] + inv_ref[:, 2:3]), dim=-1))
        return x, ref_new, cls, reg


class RealBevFormerTransformer(nn.Module):
    """Exact BEVFormer-Small 3-layer ``150x150`` BEV encoder + 6-layer 900-query DETR decoder."""

    def __init__(self) -> None:
        super().__init__()
        cfg = load_bevformer_metadata()
        e = cfg["embed"]
        q_bev = cfg["bev_h"] * cfg["bev_w"]
        self.e = e
        self.bev_h = cfg["bev_h"]
        self.bev_w = cfg["bev_w"]
        self.q_bev = q_bev
        self.num_cams = cfg["num_cams"]
        self.feat_len = cfg["feat_hw"][0] * cfg["feat_hw"][1]

        self.bev_embedding = nn.Parameter(torch.empty(q_bev, e))
        self.col_embed = nn.Parameter(torch.empty(cfg["bev_w"], e // 2))
        self.row_embed = nn.Parameter(torch.empty(cfg["bev_h"], e // 2))
        self.cams_embeds = nn.Parameter(torch.empty(cfg["num_cams"], e))
        self.level_embeds = nn.Parameter(torch.empty(1, e))
        self.can_bus_0 = nn.Linear(18, 128)
        self.can_bus_1 = nn.Linear(128, e)
        self.can_bus_ln = nn.LayerNorm(e, eps=cfg["ln_eps"])
        self.enc_layers = nn.ModuleList([_BevFormerEncoderLayer(cfg) for _ in range(cfg["enc_layers"])])

        self.query_embedding = nn.Parameter(torch.empty(cfg["num_query"], 2 * e))
        self.reference_points = nn.Linear(e, 3)
        self.dec_layers = nn.ModuleList([_BevFormerDecoderLayer(cfg) for _ in range(cfg["dec_layers"])])

    def forward(
        self,
        feat: torch.Tensor,
        prev_bev: torch.Tensor,
        can_bus: torch.Tensor,
        hybrid_ref: torch.Tensor,
        ref_cam: torch.Tensor,
        mask_n: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f = feat.reshape(self.num_cams, self.e, self.feat_len).permute(0, 2, 1)
        value = f + self.cams_embeds.view(self.num_cams, 1, self.e) + self.level_embeds.view(1, 1, self.e)
        cb = self.can_bus_ln(F.relu(self.can_bus_1(F.relu(self.can_bus_0(can_bus.view(1, 18))))))
        bev_q = self.bev_embedding + cb
        pos = torch.cat(
            (
                self.col_embed.unsqueeze(0).expand(self.bev_h, self.bev_w, self.e // 2),
                self.row_embed.unsqueeze(1).expand(self.bev_h, self.bev_w, self.e // 2),
            ),
            dim=-1,
        ).reshape(self.q_bev, self.e)
        q = bev_q
        for lyr in self.enc_layers:
            q = lyr(q, pos, prev_bev, value, hybrid_ref, ref_cam, mask_n)

        dpos, dx = self.query_embedding[:, : self.e], self.query_embedding[:, self.e :]
        ref = torch.sigmoid(self.reference_points(dpos))
        cls_all: List[torch.Tensor] = []
        reg_all: List[torch.Tensor] = []
        for lyr in self.dec_layers:
            dx, ref, cls, reg = lyr(dx, dpos, q, ref)
            cls_all.append(cls)
            reg_all.append(reg)
        return q.view(self.q_bev, 1, self.e), torch.stack(cls_all).unsqueeze(1), torch.stack(reg_all).unsqueeze(1)


# =============================================================================
# 4. RealPi05 — Exact Pi-0.5 3.617B (SigLIP + PaliGemma-2B + 10-step Expert)
# =============================================================================


class _Pi05SigLIPBlock(nn.Module):
    """Exact SigLIP-So400M transformer block matching ``torch_siglip.py``."""

    def __init__(self, hidden: int, num_heads: int, mlp_dim: int, ln_eps: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden // num_heads
        self.ln1 = nn.LayerNorm(hidden, eps=ln_eps)
        self.q_proj = nn.Linear(hidden, hidden)
        self.k_proj = nn.Linear(hidden, hidden)
        self.v_proj = nn.Linear(hidden, hidden)
        self.out_proj = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden, eps=ln_eps)
        self.fc1 = nn.Linear(hidden, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self.ln1(x)
        q = self.q_proj(h).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.out_proj(a.transpose(1, 2).reshape(b, s, d))
        m = self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))
        return x + m


class RealPi05VisionTower(nn.Module):
    """Exact Pi-0.5 27-layer SigLIP Vision Tower + Multi-Modal Projector.

    Single-camera input ``[1, 3, 224, 224]`` -> ``[1, 256, 2048]``
    (executed ``2x`` via ``MAP_AXIS`` for exterior + wrist cameras).
    """

    def __init__(self) -> None:
        super().__init__()
        cfg = load_pi05_metadata()
        h = cfg["siglip_hidden"]
        self.patch_embed = nn.Conv2d(3, h, kernel_size=cfg["patch_size"], stride=cfg["patch_size"])
        self.pos_embed = nn.Parameter(torch.empty(1, cfg["patches_per_cam"], h))
        self.blocks = nn.ModuleList(
            [
                _Pi05SigLIPBlock(h, cfg["siglip_heads"], cfg["siglip_mlp"], cfg["siglip_ln_eps"])
                for _ in range(cfg["siglip_layers"])
            ]
        )
        self.post_layernorm = nn.LayerNorm(h, eps=cfg["siglip_ln_eps"])
        self.mm_projector = nn.Linear(h, cfg["vlm_width"])

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(pixel_values).flatten(2).transpose(1, 2) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.mm_projector(self.post_layernorm(x))


class _Pi05GemmaBlock(nn.Module):
    """Exact Gemma-2B (Prefix) or Gemma-300M AdaRMS (Action Expert) block."""

    def __init__(
        self,
        width: int,
        mlp_dim: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float,
        use_adarms: bool = False,
        cond_dim: int = 1024,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.eps = eps
        self.use_adarms = use_adarms
        if use_adarms:
            self.input_ln_dense = nn.Linear(cond_dim, width * 3)
            self.post_ln_dense = nn.Linear(cond_dim, width * 3)
        else:
            self.input_ln_weight = nn.Parameter(torch.empty(width))
            self.post_ln_weight = nn.Parameter(torch.empty(width))
        self.q_proj = nn.Linear(width, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(width, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(width, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, width, bias=False)
        self.gate_proj = nn.Linear(width, mlp_dim, bias=False)
        self.up_proj = nn.Linear(width, mlp_dim, bias=False)
        self.down_proj = nn.Linear(mlp_dim, width, bias=False)

    def _rms(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * (weight + 1.0)

    def _adarms(
        self, x: torch.Tensor, dense: nn.Linear, cond: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        var = x.pow(2).mean(dim=-1, keepdim=True)
        normed = x * torch.rsqrt(var + self.eps)
        scale, shift, gate = dense(cond).unsqueeze(1).chunk(3, dim=-1)
        return normed * (1.0 + scale) + shift, gate

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_k: Optional[torch.Tensor] = None,
        past_v: Optional[torch.Tensor] = None,
        adarms_cond: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, s, _ = x.shape
        if self.use_adarms:
            assert adarms_cond is not None
            n1, g1 = self._adarms(x, self.input_ln_dense, adarms_cond)
        else:
            n1, g1 = self._rms(x, self.input_ln_weight), None

        q = self.q_proj(n1).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(n1).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(n1).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        half = self.head_dim // 2
        q = torch.cat((q[..., :half] * cos - q[..., half:] * sin, q[..., :half] * sin + q[..., half:] * cos), dim=-1)
        k = torch.cat((k[..., :half] * cos - k[..., half:] * sin, k[..., :half] * sin + k[..., half:] * cos), dim=-1)
        if past_k is not None and past_v is not None:
            k_all = torch.cat((past_k, k), dim=2)
            v_all = torch.cat((past_v, v), dim=2)
        else:
            k_all, v_all = k, v
        a = F.scaled_dot_product_attention(
            q, k_all, v_all, is_causal=False, enable_gqa=(self.num_heads != self.num_kv_heads)
        )
        a = self.o_proj(a.transpose(1, 2).reshape(b, s, self.num_heads * self.head_dim))
        x = (x + a * g1) if g1 is not None else (x + a)

        if self.use_adarms:
            assert adarms_cond is not None
            n2, g2 = self._adarms(x, self.post_ln_dense, adarms_cond)
        else:
            n2, g2 = self._rms(x, self.post_ln_weight), None
        mlp_out = self.down_proj(F.gelu(self.gate_proj(n2), approximate="tanh") * self.up_proj(n2))
        x = (x + mlp_out * g2) if g2 is not None else (x + mlp_out)
        return x, k, v


class RealPi05PrefixVlm(nn.Module):
    """Exact Pi-0.5 18-layer PaliGemma-2B Prefix VLM producing persistent KV cache.

    Input: ``[1, 736, 2048]`` (``2*256`` visual + ``224`` language tokens).
    Outputs: ``(hidden [1, 736, 2048], k_cache [18, 1, 736, 256], v_cache [18, 1, 736, 256])``.
    """

    def __init__(self) -> None:
        super().__init__()
        cfg = load_pi05_metadata()
        self.eps = cfg["rms_norm_eps"]
        self.blocks = nn.ModuleList(
            [
                _Pi05GemmaBlock(
                    width=cfg["vlm_width"],
                    mlp_dim=cfg["vlm_mlp"],
                    num_heads=cfg["vlm_heads"],
                    num_kv_heads=cfg["vlm_kv_heads"],
                    head_dim=cfg["vlm_head_dim"],
                    eps=self.eps,
                    use_adarms=False,
                )
                for _ in range(cfg["vlm_depth"])
            ]
        )
        self.final_norm_weight = nn.Parameter(torch.empty(cfg["vlm_width"]))
        self.register_buffer("cos", torch.empty(1, 1, cfg["prefix_len"], cfg["vlm_head_dim"] // 2))
        self.register_buffer("sin", torch.empty(1, 1, cfg["prefix_len"], cfg["vlm_head_dim"] // 2))

    def forward(self, prefix_embs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = prefix_embs
        ks: List[torch.Tensor] = []
        vs: List[torch.Tensor] = []
        for blk in self.blocks:
            x, k, v = blk(x, self.cos, self.sin)
            ks.append(k)
            vs.append(v)
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps) * (self.final_norm_weight + 1.0)
        return x, torch.cat(ks, dim=0), torch.cat(vs, dim=0)


class RealPi05ActionExpertStep(nn.Module):
    """Exact Pi-0.5 single denoising step of the 18-layer Gemma-300M AdaRMS Action Expert.

    Executed ``10x`` via ``StaticLoopOp`` over persistent prefix KV cache ``[18, 1, 736, 256]``.
    """

    def __init__(self) -> None:
        super().__init__()
        cfg = load_pi05_metadata()
        w = cfg["expert_width"]
        self.eps = cfg["rms_norm_eps"]
        self.action_in_proj = nn.Linear(cfg["action_dim"], w)
        self.time_mlp_in = nn.Linear(w, w)
        self.time_mlp_out = nn.Linear(w, w)
        self.blocks = nn.ModuleList(
            [
                _Pi05GemmaBlock(
                    width=w,
                    mlp_dim=cfg["expert_mlp"],
                    num_heads=cfg["expert_heads"],
                    num_kv_heads=cfg["expert_kv_heads"],
                    head_dim=cfg["expert_head_dim"],
                    eps=self.eps,
                    use_adarms=True,
                    cond_dim=w,
                )
                for _ in range(cfg["expert_depth"])
            ]
        )
        self.final_norm_dense = nn.Linear(w, w * 3)
        self.action_out_proj = nn.Linear(w, cfg["action_dim"])
        self.register_buffer("cos", torch.empty(1, 1, cfg["action_horizon"], cfg["expert_head_dim"] // 2))
        self.register_buffer("sin", torch.empty(1, 1, cfg["action_horizon"], cfg["expert_head_dim"] // 2))

    def forward(
        self,
        noisy_actions: torch.Tensor,
        time_emb: torch.Tensor,
        prefix_k: torch.Tensor,
        prefix_v: torch.Tensor,
    ) -> torch.Tensor:
        cond = F.silu(self.time_mlp_out(F.silu(self.time_mlp_in(time_emb))))
        x = self.action_in_proj(noisy_actions)
        for i, blk in enumerate(self.blocks):
            x, _, _ = blk(x, self.cos, self.sin, prefix_k[i : i + 1], prefix_v[i : i + 1], cond)
        var = x.pow(2).mean(dim=-1, keepdim=True)
        normed = x * torch.rsqrt(var + self.eps)
        scale, shift, _ = self.final_norm_dense(cond).unsqueeze(1).chunk(3, dim=-1)
        x = normed * (1.0 + scale) + shift
        return self.action_out_proj(x)


# =============================================================================
# 5. RealGrootN17 — Exact GR00T-N1.7-3B (Qwen3-VL + 16L LLM + 4L VLA + 32L DiT)
# =============================================================================


class _GrootMergeMLP(nn.Module):
    """Qwen3-VL 2x2 patch merger MLP (``pre_concat`` final merger or ``post_concat`` deepstack)."""

    def __init__(self, in_dim: int, out_dim: int, pre_concat: bool = True) -> None:
        super().__init__()
        self.pre_concat = pre_concat
        self.norm = nn.LayerNorm(in_dim if pre_concat else in_dim * 4, eps=1e-6)
        self.linear_fc1 = nn.Linear(in_dim * 4, in_dim * 4)
        self.linear_fc2 = nn.Linear(in_dim * 4, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pre_concat:
            h = self.norm(x).reshape(-1, x.shape[-1] * 4)
        else:
            h = self.norm(x.reshape(-1, x.shape[-1] * 4))
        return self.linear_fc2(F.gelu(self.linear_fc1(h)))


class _GrootQwen3VLBlock(nn.Module):
    """Qwen3-VL vision encoder block with fused QKV, 2D RoPE, and GELU-tanh MLP."""

    def __init__(self, hidden: int, num_heads: int, mlp_dim: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden // num_heads
        self.norm1 = nn.LayerNorm(hidden, eps=1e-6)
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.proj = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden, eps=1e-6)
        self.fc1 = nn.Linear(hidden, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, hidden)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        p, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(p, 3, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]
        half = self.head_dim // 2
        q = q * cos + torch.cat((-q[..., half:], q[..., :half]), dim=-1) * sin
        k = k * cos + torch.cat((-k[..., half:], k[..., :half]), dim=-1) * sin
        a = F.scaled_dot_product_attention(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal=False)[0]
        x = x + self.proj(a.transpose(0, 1).reshape(p, d))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x)), approximate="tanh"))


class RealGrootN17VisionTower(nn.Module):
    """Exact GR00T-N1.7 24-layer Qwen3-VL vision tower + 3 deepstack + final mergers.

    Per-frame input ``[448, 1536]`` (``grid_thw=[1, 16, 28]``, repeated ``4x``
    via ``MAP_AXIS`` for 2 cameras x 2 frames).
    """

    def __init__(self) -> None:
        super().__init__()
        cfg = load_groot_n17_metadata()
        h = cfg["vit_hidden"]
        self.deepstack_layers = tuple(cfg["vit_deepstack_layers"])
        self.patch_embed = nn.Linear(cfg["vit_patch_in_dim"], h)
        self.pos_embed = nn.Parameter(torch.empty(cfg["vit_pos_rows"], h))
        self.blocks = nn.ModuleList(
            [_GrootQwen3VLBlock(h, cfg["vit_heads"], cfg["vit_mlp"]) for _ in range(cfg["vit_layers"])]
        )
        self.deepstack_mergers = nn.ModuleList(
            [_GrootMergeMLP(h, cfg["llm_hidden"], pre_concat=False) for _ in self.deepstack_layers]
        )
        self.merger = _GrootMergeMLP(h, cfg["llm_hidden"], pre_concat=True)
        self.register_buffer("pos_interp", torch.empty(cfg["vit_patches_per_image"], h))
        self.register_buffer("cos", torch.empty(cfg["vit_patches_per_image"], h // cfg["vit_heads"]))
        self.register_buffer("sin", torch.empty(cfg["vit_patches_per_image"], h // cfg["vit_heads"]))

    def forward(self, pixel_patches: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.patch_embed(pixel_patches) + self.pos_interp
        ds_outs: List[torch.Tensor] = []
        ds_idx = 0
        for i, blk in enumerate(self.blocks):
            x = blk(x, self.cos, self.sin)
            if i in self.deepstack_layers:
                ds_outs.append(self.deepstack_mergers[ds_idx](x))
                ds_idx += 1
        return self.merger(x), torch.stack(ds_outs, dim=0)


class _GrootQwen3DecoderLayer(nn.Module):
    """Exact Qwen3-VL-2B decoder block (GQA 16:8, per-head QKNorm, mRoPE, SwiGLU)."""

    def __init__(self, hidden: int, nq: int, nkv: int, head_dim: int, mlp_dim: int) -> None:
        super().__init__()
        self.nq, self.nkv, self.hd = nq, nkv, head_dim
        self.input_ln = nn.Parameter(torch.empty(hidden))
        self.q_proj = nn.Linear(hidden, nq * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, nkv * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, nkv * head_dim, bias=False)
        self.o_proj = nn.Linear(nq * head_dim, hidden, bias=False)
        self.q_norm = nn.Parameter(torch.empty(head_dim))
        self.k_norm = nn.Parameter(torch.empty(head_dim))
        self.post_ln = nn.Parameter(torch.empty(hidden))
        self.gate_proj = nn.Linear(hidden, mlp_dim, bias=False)
        self.up_proj = nn.Linear(hidden, mlp_dim, bias=False)
        self.down_proj = nn.Linear(mlp_dim, hidden, bias=False)

    @staticmethod
    def _rms(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return weight * (x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        h = self._rms(x, self.input_ln)
        q = self._rms(self.q_proj(h).view(b, s, self.nq, self.hd), self.q_norm).transpose(1, 2)
        k = self._rms(self.k_proj(h).view(b, s, self.nkv, self.hd), self.k_norm).transpose(1, 2)
        v = self.v_proj(h).view(b, s, self.nkv, self.hd).transpose(1, 2)
        half = self.hd // 2
        q = q * cos + torch.cat((-q[..., half:], q[..., :half]), dim=-1) * sin
        k = k * cos + torch.cat((-k[..., half:], k[..., :half]), dim=-1) * sin
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.nq != self.nkv))
        x = x + self.o_proj(a.transpose(1, 2).reshape(b, s, self.nq * self.hd))
        h2 = self._rms(x, self.post_ln)
        return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))


class RealGrootN17BackboneLLM(nn.Module):
    """Exact GR00T-N1.7 truncated 16-layer Qwen3-VL-2B language backbone + deepstack adds."""

    def __init__(self) -> None:
        super().__init__()
        cfg = load_groot_n17_metadata()
        self.img_tokens = cfg["llm_image_tokens"]
        self.layers = nn.ModuleList(
            [
                _GrootQwen3DecoderLayer(
                    cfg["llm_hidden"],
                    cfg["llm_heads"],
                    cfg["llm_kv_heads"],
                    cfg["llm_head_dim"],
                    cfg["llm_mlp"],
                )
                for _ in range(cfg["llm_layers"])
            ]
        )
        self.register_buffer("cos", torch.empty(1, 1, cfg["llm_seq_len"], cfg["llm_head_dim"]))
        self.register_buffer("sin", torch.empty(1, 1, cfg["llm_seq_len"], cfg["llm_head_dim"]))

    def forward(self, inputs_embeds: torch.Tensor, deepstack: torch.Tensor) -> torch.Tensor:
        x = inputs_embeds
        n_img = self.img_tokens
        for i, lyr in enumerate(self.layers):
            x = lyr(x, self.cos, self.sin)
            if i < 3:
                x = torch.cat((x[:, :n_img, :] + deepstack[i : i + 1], x[:, n_img:, :]), dim=1)
        return x


class RealGrootN17VLAdapter(nn.Module):
    """Exact GR00T-N1.7 ``vlln`` + 4-layer VLSelfAttention adapter (runs once per frame)."""

    def __init__(self) -> None:
        super().__init__()
        cfg = load_groot_n17_metadata()
        d = cfg["llm_hidden"]
        self.nh = cfg["vla_adapter_heads"]
        self.hd = cfg["vla_adapter_head_dim"]
        ff = cfg["vla_adapter_ff"]
        n_blk = cfg["vla_adapter_layers"]
        self.vlln = nn.LayerNorm(d, eps=1e-5)
        self.norm1 = nn.ModuleList([nn.LayerNorm(d, eps=1e-5) for _ in range(n_blk)])
        self.to_q = nn.ModuleList([nn.Linear(d, d) for _ in range(n_blk)])
        self.to_k = nn.ModuleList([nn.Linear(d, d) for _ in range(n_blk)])
        self.to_v = nn.ModuleList([nn.Linear(d, d) for _ in range(n_blk)])
        self.to_out = nn.ModuleList([nn.Linear(d, d) for _ in range(n_blk)])
        self.norm3 = nn.ModuleList([nn.LayerNorm(d, eps=1e-5) for _ in range(n_blk)])
        self.ff1 = nn.ModuleList([nn.Linear(d, ff) for _ in range(n_blk)])
        self.ff2 = nn.ModuleList([nn.Linear(ff, d) for _ in range(n_blk)])

    def forward(self, backbone_features: torch.Tensor) -> torch.Tensor:
        x = self.vlln(backbone_features)
        b, s, d = x.shape
        for i in range(len(self.norm1)):
            h = self.norm1[i](x)
            q = self.to_q[i](h).view(b, s, self.nh, self.hd).transpose(1, 2)
            k = self.to_k[i](h).view(b, s, self.nh, self.hd).transpose(1, 2)
            v = self.to_v[i](h).view(b, s, self.nh, self.hd).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            x = x + self.to_out[i](a.transpose(1, 2).reshape(b, s, d))
            x = x + self.ff2[i](F.gelu(self.ff1[i](self.norm3[i](x)), approximate="tanh"))
        return x


class _GrootDiTBlock(nn.Module):
    """Exact GR00T-N1.7 ``AlternateVLDiT`` block (AdaLN + even Cross / odd Self Attn + FF 6144)."""

    def __init__(self, idx: int, width: int, kv_dim: int, n_heads: int, head_dim: int, ff_dim: int) -> None:
        super().__init__()
        self.is_cross = (idx % 2 == 0)
        self.width = width
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.adaln_linear = nn.Linear(width, 2 * width)
        c_kv = kv_dim if self.is_cross else width
        self.to_q = nn.Linear(width, n_heads * head_dim)
        self.to_k = nn.Linear(c_kv, n_heads * head_dim)
        self.to_v = nn.Linear(c_kv, n_heads * head_dim)
        self.to_out = nn.Linear(n_heads * head_dim, width)
        self.ff1 = nn.Linear(width, ff_dim)
        self.ff2 = nn.Linear(ff_dim, width)

    def forward(self, x: torch.Tensor, temb: torch.Tensor, vl_embs: torch.Tensor) -> torch.Tensor:
        b, sq, d = x.shape
        scale, shift = self.adaln_linear(F.silu(temb)).chunk(2, dim=-1)
        h = F.layer_norm(x, (d,), eps=1e-5) * (1.0 + scale[:, None, :]) + shift[:, None, :]
        src = vl_embs if self.is_cross else h
        sk = src.shape[1]
        q = self.to_q(h).view(b, sq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.to_k(src).view(b, sk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.to_v(src).view(b, sk, self.n_heads, self.head_dim).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.to_out(a.transpose(1, 2).reshape(b, sq, d))
        h2 = F.layer_norm(x, (d,), eps=1e-5)
        return x + self.ff2(F.gelu(self.ff1(h2), approximate="tanh"))


class RealGrootN17DiTStep(nn.Module):
    """Exact GR00T-N1.7 single Euler step of the 32-layer AlternateVLDiT action head.

    Executed ``4x`` via ``StaticLoopOp`` over ``vl_embs [1, 469, 2048]``.
    """

    def __init__(self) -> None:
        super().__init__()
        cfg = load_groot_n17_metadata()
        w = cfg["dit_width"]
        self.width = w
        self.state_l1 = nn.Linear(cfg["max_state_dim"], w)
        self.state_l2 = nn.Linear(w, w)
        self.act_w1 = nn.Linear(cfg["max_action_dim"], w)
        self.act_w2 = nn.Linear(2 * w, w)
        self.act_w3 = nn.Linear(w, w)
        self.position_embedding = nn.Parameter(torch.empty(1, cfg["action_horizon"], w))
        self.timestep_l1 = nn.Linear(256, w)
        self.timestep_l2 = nn.Linear(w, w)
        self.blocks = nn.ModuleList(
            [
                _GrootDiTBlock(
                    i,
                    w,
                    cfg["llm_hidden"],
                    cfg["dit_heads"],
                    cfg["dit_head_dim"],
                    cfg["dit_ff"],
                )
                for i in range(cfg["dit_layers"])
            ]
        )
        self.proj_out_1 = nn.Linear(w, 2 * w)
        self.proj_out_2 = nn.Linear(w, cfg["dit_out_dim"])
        self.decoder_l1 = nn.Linear(cfg["dit_out_dim"], cfg["dit_out_dim"])
        self.decoder_l2 = nn.Linear(cfg["dit_out_dim"], cfg["max_action_dim"])

    def forward(
        self,
        noisy_actions: torch.Tensor,
        state: torch.Tensor,
        vl_embs: torch.Tensor,
        t_proj: torch.Tensor,
        tau_enc: torch.Tensor,
    ) -> torch.Tensor:
        st = self.state_l2(F.relu(self.state_l1(state)))
        ae = self.act_w1(noisy_actions)
        ae = self.act_w3(F.silu(self.act_w2(torch.cat((ae, tau_enc), dim=-1)))) + self.position_embedding
        x = torch.cat((st, ae), dim=1)
        temb = self.timestep_l2(F.silu(self.timestep_l1(t_proj)))
        for blk in self.blocks:
            x = blk(x, temb, vl_embs)
        shift, scale = self.proj_out_1(F.silu(temb)).chunk(2, dim=-1)
        y = self.proj_out_2(
            F.layer_norm(x, (self.width,), eps=1e-6) * (1.0 + scale[:, None, :]) + shift[:, None, :]
        )
        return self.decoder_l2(F.relu(self.decoder_l1(y[:, 1:, :])))


# =============================================================================
# Real Production Model Registry (REAL_MODELS & REAL_STAGE_MODELS)
# =============================================================================


@dataclass(frozen=True)
class RealStageSpec:
    """Specification for one traceable PyTorch stage inside a production model."""

    stage_name: str
    description: str
    builder: Callable[[], nn.Module]
    input_shapes: Tuple[Tuple[int, ...], ...]
    input_dtypes: Tuple[str, ...] = ()
    repeat_count: int = 1
    execution_kind: str = "SINGLE"  # "SINGLE" | "MAP_AXIS" | "STATIC_LOOP"
    preferred_device: str = "meta"

    def make_inputs(self, device: str = "meta") -> Tuple[torch.Tensor, ...]:
        """Allocate example input tensors on ``device`` (zero RAM on ``meta``)."""
        dtypes = self.input_dtypes or ("float32",) * len(self.input_shapes)
        tensors: List[torch.Tensor] = []
        for shape, dt_name in zip(self.input_shapes, dtypes):
            dt = getattr(torch, dt_name)
            if device == "meta":
                tensors.append(torch.empty(shape, dtype=dt, device="meta"))
            else:
                tensors.append(torch.zeros(shape, dtype=dt, device=device))
        return tuple(tensors)


@dataclass(frozen=True)
class RealModelSpec:
    """Metadata, reference loaders, and multi-stage specs for one real production model."""

    name: str
    display_name: str
    domain: str
    description: str
    input_summary: str
    published_params_m: float
    published_tflops: float
    published_baseline_ms: Optional[float]
    published_baseline_label: str
    source_paths: Tuple[str, ...]
    stages: Tuple[RealStageSpec, ...]
    extra_vocab_params: int = 0
    total_checkpoint_params: Optional[int] = None
    metadata_loader: Optional[Callable[[], Dict[str, Any]]] = None
    notes: Tuple[str, ...] = field(default_factory=tuple)

    def load_metadata(self) -> Dict[str, Any]:
        """Load live metadata from reference configs/manifests if available."""
        return self.metadata_loader() if self.metadata_loader is not None else {}


def _build_yolox_stage() -> RealStageSpec:
    return RealStageSpec(
        stage_name="yolox_s_640",
        description="Official Megvii/Autoware YOLOX-S (Focus + CSPDarknet + SPP + PAFPN + Decoupled Head)",
        builder=RealYoloxS640,
        input_shapes=((1, 3, 640, 640),),
        repeat_count=1,
        execution_kind="SINGLE",
        preferred_device="cpu",
    )


def _build_meteor2_cam_stage() -> RealStageSpec:
    return RealStageSpec(
        stage_name="meteor2_cam",
        description="METEOR 2 ResNet-18 + FPN + 2D heads (1 cam [1,3,648,1152], 8x MAP_AXIS)",
        builder=RealMeteor2BackboneFPN,
        input_shapes=((1, 3, 648, 1152),),
        repeat_count=8,
        execution_kind="MAP_AXIS",
        preferred_device="meta",
    )


def _build_meteor2_bev_stage() -> RealStageSpec:
    return RealStageSpec(
        stage_name="meteor2_bev",
        description="METEOR 2 BEV Trunk (400x250 b0/b1/fuse + det + 800x500 lane + 200x200 occ + ego)",
        builder=RealMeteor2BevTrunk,
        input_shapes=((1, 64, 400, 250), (1, 32, 400, 250)),
        repeat_count=1,
        execution_kind="SINGLE",
        preferred_device="meta",
    )


def _build_bevformer_backbone_stage() -> RealStageSpec:
    return RealStageSpec(
        stage_name="bevformer_backbone",
        description="BEVFormer-Small ResNet-101+DCNv2 + C5 FPN (1 cam [1,3,736,1280], 6x MAP_AXIS)",
        builder=RealBevFormerBackboneFPN,
        input_shapes=((1, 3, 736, 1280),),
        repeat_count=6,
        execution_kind="MAP_AXIS",
        preferred_device="meta",
    )


def _build_bevformer_transformer_stage() -> RealStageSpec:
    return RealStageSpec(
        stage_name="bevformer_transformer",
        description="BEVFormer-Small 3L 150x150 BEV Encoder (TSA+SCA MSDA) + 6L 900-Query DETR Decoder",
        builder=RealBevFormerTransformer,
        input_shapes=(
            (6, 256, 23, 40),
            (22500, 256),
            (18,),
            (2, 22500, 1, 2),
            (6, 22500, 4, 2),
            (6, 22500, 1),
        ),
        repeat_count=1,
        execution_kind="SINGLE",
        preferred_device="meta",
    )


def _build_pi05_vision_stage() -> RealStageSpec:
    return RealStageSpec(
        stage_name="pi05_vision",
        description="Pi-0.5 27L SigLIP Vision Tower + MM Projector (1 cam [1,3,224,224], 2x MAP_AXIS)",
        builder=RealPi05VisionTower,
        input_shapes=((1, 3, 224, 224),),
        repeat_count=2,
        execution_kind="MAP_AXIS",
        preferred_device="meta",
    )


def _build_pi05_prefix_stage() -> RealStageSpec:
    cfg = load_pi05_metadata()
    return RealStageSpec(
        stage_name="pi05_prefix",
        description="Pi-0.5 18L PaliGemma-2B Prefix VLM (seq=736 -> persistent KV cache)",
        builder=RealPi05PrefixVlm,
        input_shapes=((1, cfg["prefix_len"], cfg["vlm_width"]),),
        repeat_count=1,
        execution_kind="SINGLE",
        preferred_device="meta",
    )


def _build_pi05_expert_stage() -> RealStageSpec:
    cfg = load_pi05_metadata()
    return RealStageSpec(
        stage_name="pi05_expert",
        description="Pi-0.5 18L Gemma-300M AdaRMS Action Expert (H=50, 10x StaticLoopOp)",
        builder=RealPi05ActionExpertStep,
        input_shapes=(
            (1, cfg["action_horizon"], cfg["action_dim"]),
            (1, cfg["expert_width"]),
            (cfg["expert_depth"], 1, cfg["prefix_len"], cfg["expert_head_dim"]),
            (cfg["expert_depth"], 1, cfg["prefix_len"], cfg["expert_head_dim"]),
        ),
        repeat_count=cfg["num_steps"],
        execution_kind="STATIC_LOOP",
        preferred_device="meta",
    )


def _build_groot_vision_stage() -> RealStageSpec:
    cfg = load_groot_n17_metadata()
    return RealStageSpec(
        stage_name="groot_n17_vision",
        description="GR00T-N1.7 24L Qwen3-VL Vision Tower + 3 Deepstack + Final Mergers (4x MAP_AXIS)",
        builder=RealGrootN17VisionTower,
        input_shapes=((cfg["vit_patches_per_image"], cfg["vit_patch_in_dim"]),),
        repeat_count=cfg["num_images"],
        execution_kind="MAP_AXIS",
        preferred_device="meta",
    )


def _build_groot_llm_stage() -> RealStageSpec:
    cfg = load_groot_n17_metadata()
    return RealStageSpec(
        stage_name="groot_n17_llm",
        description="GR00T-N1.7 Truncated 16L Qwen3-VL-2B Backbone (GQA 16:8, QKNorm, mRoPE, seq=469)",
        builder=RealGrootN17BackboneLLM,
        input_shapes=(
            (1, cfg["llm_seq_len"], cfg["llm_hidden"]),
            (3, cfg["llm_image_tokens"], cfg["llm_hidden"]),
        ),
        repeat_count=1,
        execution_kind="SINGLE",
        preferred_device="meta",
    )


def _build_groot_vla_adapter_stage() -> RealStageSpec:
    cfg = load_groot_n17_metadata()
    return RealStageSpec(
        stage_name="groot_n17_vla_adapter",
        description="GR00T-N1.7 vlln + 4L VL Self-Attention Adapter (d=2048, 32x64, FF 8192)",
        builder=RealGrootN17VLAdapter,
        input_shapes=((1, cfg["llm_seq_len"], cfg["llm_hidden"]),),
        repeat_count=1,
        execution_kind="SINGLE",
        preferred_device="meta",
    )


def _build_groot_dit_stage() -> RealStageSpec:
    cfg = load_groot_n17_metadata()
    return RealStageSpec(
        stage_name="groot_n17_dit",
        description="GR00T-N1.7 32L AlternateVLDiT Action Head (H=40, d=1536, 32x48, 4x StaticLoopOp)",
        builder=RealGrootN17DiTStep,
        input_shapes=(
            (1, cfg["action_horizon"], cfg["max_action_dim"]),
            (1, 1, cfg["max_state_dim"]),
            (1, cfg["llm_seq_len"], cfg["llm_hidden"]),
            (1, 256),
            (1, cfg["action_horizon"], cfg["dit_width"]),
        ),
        repeat_count=cfg["num_steps"],
        execution_kind="STATIC_LOOP",
        preferred_device="meta",
    )


REAL_MODELS: Dict[str, RealModelSpec] = {
    "real_yolox_s_640": RealModelSpec(
        name="real_yolox_s_640",
        display_name="YOLOX-S (640x640)",
        domain="Autonomous Driving (2D Detection)",
        description="Official Megvii/Autoware YOLOX-S (Focus + CSPDarknet + SPP + PAFPN + Decoupled Head)",
        input_summary="[1, 3, 640, 640]",
        published_params_m=8.97,
        published_tflops=0.0268,
        published_baseline_ms=3.5,
        published_baseline_label="est ~3.5 ms (ttnn)",
        source_paths=(str(YOLOX_CONFIG_PATH),),
        stages=(_build_yolox_stage(),),
    ),
    "real_meteor2_8cam": RealModelSpec(
        name="real_meteor2_8cam",
        display_name="METEOR 2 (8x1152x648 + BEV)",
        domain="Autonomous Driving (Multi-Task E2E)",
        description="TIER IV METEOR 2 v1.0 Gather form: 8x ResNet-18+FPN + 400x250 BEV trunk & heads",
        input_summary="[8, 3, 648, 1152] + 400x250 BEV",
        published_params_m=19.4,
        published_tflops=1.50,
        published_baseline_ms=26.7,
        published_baseline_label="26.7 ms MK / 74.8 ms ttnn",
        source_paths=(
            str(METEOR2_REF_DIR / "model.py"),
            str(METEOR2_REF_DIR / "config.py"),
        ),
        stages=(_build_meteor2_cam_stage(), _build_meteor2_bev_stage()),
        metadata_loader=load_meteor2_metadata,
        notes=("Geometric lift (polar + bilinear/nearest grid_sample) connects cam FPN to BEV trunk.",),
    ),
    "real_bevformer_small": RealModelSpec(
        name="real_bevformer_small",
        display_name="BEVFormer-Small (6x1280x736)",
        domain="Autonomous Driving (3D BEV)",
        description="Autoware BEVFormer-Small: 6x ResNet-101+DCNv2 + FPN + 3L 150x150 BEV enc + 6L DETR dec",
        input_summary="[6, 3, 736, 1280] + 150x150 BEV",
        published_params_m=59.5,
        published_tflops=1.97,
        published_baseline_ms=49.3,
        published_baseline_label="49.3 ms fast / 79.6 ms acc",
        source_paths=(
            str(BEVFORMER_REF_DIR / "config.py"),
            str(BEVFORMER_REF_DIR / "model.py"),
            str(BEVFORMER_REF_DIR / "ops.py"),
        ),
        stages=(_build_bevformer_backbone_stage(), _build_bevformer_transformer_stage()),
        metadata_loader=load_bevformer_metadata,
    ),
    "real_pi05_3b": RealModelSpec(
        name="real_pi05_3b",
        display_name="Pi-0.5 (3.617B, 2cam H50 N10)",
        domain="Robotics VLA",
        description="Physical Intelligence Pi-0.5: 2x 27L SigLIP + 18L PaliGemma-2B + 10-step 18L AdaRMS Expert",
        input_summary="2x[1, 3, 224, 224] + L224 + H50 x 10",
        published_params_m=3616.8,
        published_tflops=3.32,
        published_baseline_ms=48.4,
        published_baseline_label="48.4 ms tt-lab / 55.2 ms gen_op",
        source_paths=(
            str(PI05_REF_ROOT / "models/experimental/pi0_5/reference/torch_pi0_model.py"),
            str(PI05_REF_ROOT / "models/experimental/pi0/common/configs.py"),
            str(PI05_GOLDEN_MANIFEST_PATH),
        ),
        stages=(_build_pi05_vision_stage(), _build_pi05_prefix_stage(), _build_pi05_expert_stage()),
        extra_vocab_params=257152 * 2048,
        total_checkpoint_params=3_616_757_520,
        metadata_loader=load_pi05_metadata,
        notes=("Vocab embedding table [257152, 2048] (526.6M) offloaded to HOST_PRE.",),
    ),
    "real_groot_n17_3b": RealModelSpec(
        name="real_groot_n17_3b",
        display_name="GR00T-N1.7-3B (2camx2f, 4-step H40)",
        domain="Humanoid Robotics VLA",
        description="NVIDIA GR00T-N1.7-3B: 4x 24L Qwen3-VL ViT + 16L Qwen3-2B + 4L VLAdapter + 4-step 32L DiT",
        input_summary="4x[448, 1536] + S469 + H40 x 4",
        published_params_m=3140.0,
        published_tflops=3.10,
        published_baseline_ms=52.4,
        published_baseline_label="52.4 ms trace replay",
        source_paths=(
            str(GROOT_N17_REF_ROOT / "models/experimental/gr00t/reference/model.py"),
            str(GROOT_N17_REF_ROOT / "models/experimental/gr00t/reference/qwen3vl_vision.py"),
            str(GROOT_N17_REF_ROOT / "models/experimental/gr00t/reference/qwen3.py"),
            str(GROOT_N17_REF_ROOT / "models/experimental/gr00t/reference/action_head.py"),
        ),
        stages=(
            _build_groot_vision_stage(),
            _build_groot_llm_stage(),
            _build_groot_vla_adapter_stage(),
            _build_groot_dit_stage(),
        ),
        extra_vocab_params=151936 * 2048,
        total_checkpoint_params=3_460_000_000,
        metadata_loader=load_groot_n17_metadata,
        notes=("Vocab embedding table [151936, 2048] (311.2M) offloaded to HOST_PRE.",),
    ),
}

REAL5_ORDER: List[str] = [
    "real_yolox_s_640",
    "real_meteor2_8cam",
    "real_bevformer_small",
    "real_pi05_3b",
    "real_groot_n17_3b",
]


def _make_single_stage_spec(
    name: str,
    display_name: str,
    domain: str,
    stage: RealStageSpec,
    source_paths: Tuple[str, ...],
    published_params_m: float = 0.0,
    published_tflops: float = 0.0,
    published_baseline_label: str = "-",
) -> RealModelSpec:
    """Wrap an individual stage as a standalone auditable ``RealModelSpec``."""
    in_summary = " + ".join(str(list(s)) for s in stage.input_shapes)
    return RealModelSpec(
        name=name,
        display_name=display_name,
        domain=domain,
        description=stage.description,
        input_summary=in_summary,
        published_params_m=published_params_m,
        published_tflops=published_tflops,
        published_baseline_ms=None,
        published_baseline_label=published_baseline_label,
        source_paths=source_paths,
        stages=(
            RealStageSpec(
                stage_name=stage.stage_name,
                description=stage.description,
                builder=stage.builder,
                input_shapes=stage.input_shapes,
                input_dtypes=stage.input_dtypes,
                repeat_count=1,
                execution_kind="SINGLE",
                preferred_device=stage.preferred_device,
            ),
        ),
    )


REAL_STAGE_MODELS: Dict[str, RealModelSpec] = {
    "real_meteor2_cam": _make_single_stage_spec(
        name="real_meteor2_cam",
        display_name="METEOR 2 Image Encoder (1-cam 648x1152)",
        domain="Autonomous Driving (Multi-Task E2E)",
        stage=_build_meteor2_cam_stage(),
        source_paths=(str(METEOR2_REF_DIR / "model.py"), str(METEOR2_REF_DIR / "config.py")),
        published_params_m=12.22,
        published_tflops=0.132,
        published_baseline_label="stage 1/2 of METEOR 2",
    ),
    "real_meteor2_bev": _make_single_stage_spec(
        name="real_meteor2_bev",
        display_name="METEOR 2 BEV Trunk (400x250 + 800x500)",
        domain="Autonomous Driving (Multi-Task E2E)",
        stage=_build_meteor2_bev_stage(),
        source_paths=(str(METEOR2_REF_DIR / "model.py"), str(METEOR2_REF_DIR / "config.py")),
        published_params_m=7.17,
        published_tflops=0.379,
        published_baseline_label="stage 2/2 of METEOR 2",
    ),
    "real_bevformer_backbone": _make_single_stage_spec(
        name="real_bevformer_backbone",
        display_name="BEVFormer-Small Backbone+FPN (1-cam 736x1280)",
        domain="Autonomous Driving (3D BEV)",
        stage=_build_bevformer_backbone_stage(),
        source_paths=(str(BEVFORMER_REF_DIR / "config.py"), str(BEVFORMER_REF_DIR / "model.py")),
        published_params_m=45.37,
        published_tflops=0.15,
        published_baseline_label="stage 1/2 of BEVFormer",
    ),
    "real_bevformer_transformer": _make_single_stage_spec(
        name="real_bevformer_transformer",
        display_name="BEVFormer-Small 3L Enc + 6L Dec (150x150)",
        domain="Autonomous Driving (3D BEV)",
        stage=_build_bevformer_transformer_stage(),
        source_paths=(str(BEVFORMER_REF_DIR / "config.py"), str(BEVFORMER_REF_DIR / "model.py")),
        published_params_m=14.04,
        published_tflops=0.90,
        published_baseline_label="stage 2/2 of BEVFormer",
    ),
    "real_pi05_vision": _make_single_stage_spec(
        name="real_pi05_vision",
        display_name="Pi-0.5 Vision Tower (1-cam 224x224)",
        domain="Robotics VLA",
        stage=_build_pi05_vision_stage(),
        source_paths=(str(PI05_REF_ROOT / "models/experimental/pi0_5/reference/torch_siglip.py"),),
        published_params_m=414.8,
        published_tflops=0.22,
        published_baseline_label="stage 1/3 of Pi-0.5",
    ),
    "real_pi05_prefix": _make_single_stage_spec(
        name="real_pi05_prefix",
        display_name="Pi-0.5 PaliGemma-2B Prefix VLM (S=736)",
        domain="Robotics VLA",
        stage=_build_pi05_prefix_stage(),
        source_paths=(str(PI05_REF_ROOT / "models/experimental/pi0_5/reference/torch_gemma.py"),),
        published_params_m=1981.9,
        published_tflops=2.94,
        published_baseline_label="stage 2/3 of Pi-0.5",
    ),
    "real_pi05_expert": _make_single_stage_spec(
        name="real_pi05_expert",
        display_name="Pi-0.5 Gemma-300M AdaRMS Expert (1-step H50)",
        domain="Robotics VLA",
        stage=_build_pi05_expert_stage(),
        source_paths=(str(PI05_REF_ROOT / "models/experimental/pi0_5/reference/torch_gemma.py"),),
        published_params_m=430.1,
        published_tflops=0.044,
        published_baseline_label="stage 3/3 of Pi-0.5",
    ),
    "real_groot_n17_vision": _make_single_stage_spec(
        name="real_groot_n17_vision",
        display_name="GR00T-N1.7 Qwen3-VL Vision (1-frame 448p)",
        domain="Humanoid Robotics VLA",
        stage=_build_groot_vision_stage(),
        source_paths=(str(GROOT_N17_REF_ROOT / "models/experimental/gr00t/reference/qwen3vl_vision.py"),),
        published_params_m=407.0,
        published_tflops=0.29,
        published_baseline_label="stage 1/4 of GR00T-N1.7",
    ),
    "real_groot_n17_llm": _make_single_stage_spec(
        name="real_groot_n17_llm",
        display_name="GR00T-N1.7 16L Qwen3-VL-2B Backbone (S=469)",
        domain="Humanoid Robotics VLA",
        stage=_build_groot_llm_stage(),
        source_paths=(str(GROOT_N17_REF_ROOT / "models/experimental/gr00t/reference/qwen3.py"),),
        published_params_m=805.4,
        published_tflops=0.77,
        published_baseline_label="stage 2/4 of GR00T-N1.7",
    ),
    "real_groot_n17_vla_adapter": _make_single_stage_spec(
        name="real_groot_n17_vla_adapter",
        display_name="GR00T-N1.7 4L VLAdapter (S=469)",
        domain="Humanoid Robotics VLA",
        stage=_build_groot_vla_adapter_stage(),
        source_paths=(str(GROOT_N17_REF_ROOT / "models/experimental/gr00t/reference/action_head.py"),),
        published_params_m=201.4,
        published_tflops=0.20,
        published_baseline_label="stage 3/4 of GR00T-N1.7",
    ),
    "real_groot_n17_dit": _make_single_stage_spec(
        name="real_groot_n17_dit",
        display_name="GR00T-N1.7 32L AlternateVLDiT (1-step H40)",
        domain="Humanoid Robotics VLA",
        stage=_build_groot_dit_stage(),
        source_paths=(str(GROOT_N17_REF_ROOT / "models/experimental/gr00t/reference/action_head.py"),),
        published_params_m=1102.8,
        published_tflops=0.14,
        published_baseline_label="stage 4/4 of GR00T-N1.7",
    ),
}


def resolve_real_model_spec(name: str) -> RealModelSpec:
    """Resolve a full real production model or single-stage alias by name."""
    if name in REAL_MODELS:
        return REAL_MODELS[name]
    if name in REAL_STAGE_MODELS:
        return REAL_STAGE_MODELS[name]
    available = sorted(list(REAL_MODELS.keys()) + list(REAL_STAGE_MODELS.keys()))
    raise KeyError(f"Unknown real model {name!r}; available: {available}")


def list_real_models(include_stages: bool = False) -> List[str]:
    """Return ordered names of the 5 real production models (and optional stage aliases)."""
    if include_stages:
        return list(REAL5_ORDER) + sorted(REAL_STAGE_MODELS.keys())
    return list(REAL5_ORDER)
