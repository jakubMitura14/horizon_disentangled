"""
MedVAE Backbone Integration for Stage 2

Wraps Stanford MedVAE (MIT license) as a drop-in replacement for MONAI AutoencoderKL
in the TwoScaleHierarchicalCausalVAE. Supports:
  - medvae_4_1_3d: 4× spatial downsampling, 1ch latent, ~160M params
  - medvae_8_1_3d: 8× spatial downsampling, 1ch latent, ~245M params

When the optional `medvae` pip package is not installed (e.g., offline HPC compute
nodes), falls back to the bundled pure-PyTorch `LDMAutoencoderKL3D` matching the
exact LDM state_dict keys in `models/MedVAE/model_weights/vae_{4,8}x_1c_3D.ckpt`.
"""

import logging
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class _DiagonalGaussian:
    """Minimal posterior wrapper matching `DiagonalGaussianDistribution.sample()`."""

    def __init__(self, params: torch.Tensor):
        self.mean, self.logvar = torch.chunk(params, 2, dim=1)
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        self.std = torch.exp(0.5 * self.logvar)

    def sample(self) -> torch.Tensor:
        return self.mean + self.std * torch.randn_like(self.mean)

    def mode(self) -> torch.Tensor:
        return self.mean


class _ResnetBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch, eps=1e-6, affine=True)
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(32, out_ch, eps=1e-6, affine=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1)
        if in_ch != out_ch:
            self.nin_shortcut = nn.Conv3d(in_ch, out_ch, kernel_size=1)
        else:
            self.nin_shortcut = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        if self.nin_shortcut is not None:
            x = self.nin_shortcut(x)
        return x + h


class _AttnBlock3D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.norm = nn.GroupNorm(32, ch, eps=1e-6, affine=True)
        self.q = nn.Conv3d(ch, ch, kernel_size=1)
        self.k = nn.Conv3d(ch, ch, kernel_size=1)
        self.v = nn.Conv3d(ch, ch, kernel_size=1)
        self.proj_out = nn.Conv3d(ch, ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        n = d * h * w
        h_ = self.norm(x)
        q = self.q(h_).reshape(b, c, n).transpose(1, 2)  # (b, n, c)
        k = self.k(h_).reshape(b, c, n).transpose(1, 2)
        v = self.v(h_).reshape(b, c, n).transpose(1, 2)
        if n <= 4096:
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            # Exact query-chunked attention avoids O(n^2)=43 GiB math SDPA fallback for head_dim=512
            scale = c ** -0.5
            chunk_size = 1024
            k_t = k.transpose(1, 2)
            out_chunks = []
            for start in range(0, n, chunk_size):
                q_chunk = q[:, start:start + chunk_size, :] * scale
                scores = torch.bmm(q_chunk, k_t)
                probs = F.softmax(scores.float(), dim=-1).to(v.dtype)
                out_chunks.append(torch.bmm(probs, v))
            out = torch.cat(out_chunks, dim=1)
        out = out.transpose(1, 2).reshape(b, c, d, h, w)
        return x + self.proj_out(out)


class _Downsample3D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv3d(ch, ch, kernel_size=3, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (0, 1, 0, 1, 0, 1), mode="constant", value=0.0))


class _Upsample3D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv3d(ch, ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class _LDMEncoder3D(nn.Module):
    def __init__(self, in_ch: int = 1, ch: int = 128, ch_mult: Tuple[int, ...] = (1, 2, 4), num_res: int = 2, z_ch: int = 1):
        super().__init__()
        self.conv_in = nn.Conv3d(in_ch, ch, kernel_size=3, padding=1)
        self.down = nn.ModuleList()
        block_in = ch
        for i_level, mult in enumerate(ch_mult):
            level_mod = nn.Module()
            blocks = nn.ModuleList()
            block_out = ch * mult
            for _ in range(num_res):
                blocks.append(_ResnetBlock3D(block_in, block_out))
                block_in = block_out
            level_mod.block = blocks
            if i_level != len(ch_mult) - 1:
                ds = nn.Module()
                ds.conv = nn.Conv3d(block_in, block_in, kernel_size=3, stride=2, padding=0)
                level_mod.downsample = ds
            self.down.append(level_mod)

        self.mid = nn.Module()
        self.mid.block_1 = _ResnetBlock3D(block_in, block_in)
        self.mid.attn_1 = _AttnBlock3D(block_in)
        self.mid.block_2 = _ResnetBlock3D(block_in, block_in)
        self.norm_out = nn.GroupNorm(32, block_in, eps=1e-6, affine=True)
        self.conv_out = nn.Conv3d(block_in, 2 * z_ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(x)
        for level in self.down:
            for blk in level.block:
                h = blk(h)
            if hasattr(level, "downsample"):
                h = level.downsample.conv(F.pad(h, (0, 1, 0, 1, 0, 1), mode="constant", value=0.0))
        h = self.mid.block_1(h)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h)
        return self.conv_out(F.silu(self.norm_out(h)))


class _LDMDecoder3D(nn.Module):
    def __init__(self, out_ch: int = 1, ch: int = 128, ch_mult: Tuple[int, ...] = (1, 2, 4), num_res: int = 2, z_ch: int = 1):
        super().__init__()
        block_in = ch * ch_mult[-1]
        self.conv_in = nn.Conv3d(z_ch, block_in, kernel_size=3, padding=1)
        self.mid = nn.Module()
        self.mid.block_1 = _ResnetBlock3D(block_in, block_in)
        self.mid.attn_1 = _AttnBlock3D(block_in)
        self.mid.block_2 = _ResnetBlock3D(block_in, block_in)

        self.up = nn.ModuleList([nn.Module() for _ in range(len(ch_mult))])
        for i_level in reversed(range(len(ch_mult))):
            blocks = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            for _ in range(num_res + 1):
                blocks.append(_ResnetBlock3D(block_in, block_out))
                block_in = block_out
            self.up[i_level].block = blocks
            if i_level != 0:
                self.up[i_level].upsample = _Upsample3D(block_in)

        self.norm_out = nn.GroupNorm(32, block_in, eps=1e-6, affine=True)
        self.conv_out = nn.Conv3d(block_in, out_ch, kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(z)
        h = self.mid.block_1(h)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h)
        for i_level in reversed(range(len(self.up))):
            for blk in self.up[i_level].block:
                h = blk(h)
            if hasattr(self.up[i_level], "upsample"):
                h = self.up[i_level].upsample(h)
        return self.conv_out(F.silu(self.norm_out(h)))


class LDMAutoencoderKL3D(nn.Module):
    """Offline pure-PyTorch 3D AutoencoderKL matching MedVAE `vae_{4,8}x_1c_3D.ckpt`."""

    def __init__(self, ch_mult: Tuple[int, ...] = (1, 2, 4), embed_dim: int = 1):
        super().__init__()
        self.embed_dim = embed_dim
        self.encoder = _LDMEncoder3D(ch_mult=ch_mult, z_ch=embed_dim)
        self.decoder = _LDMDecoder3D(ch_mult=ch_mult, z_ch=embed_dim)
        self.quant_conv = nn.Conv3d(2 * embed_dim, 2 * embed_dim, kernel_size=1)
        self.post_quant_conv = nn.Conv3d(embed_dim, embed_dim, kernel_size=1)

    def encode(self, x: torch.Tensor) -> _DiagonalGaussian:
        moments = self.quant_conv(self.encoder(x))
        return _DiagonalGaussian(moments)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.post_quant_conv(z))


def _resolve_medvae_ckpt(model_name: str, local_ckpt_path: Optional[str]) -> Optional[str]:
    if local_ckpt_path and os.path.exists(local_ckpt_path):
        return local_ckpt_path
    filename = "vae_8x_1c_3D.ckpt" if "8" in model_name else "vae_4x_1c_3D.ckpt"
    for base in (
        "models/MedVAE/model_weights",
        "/e/project1/numedai-scale/mitura1/horizon_data/models/MedVAE/model_weights",
        "/e/project1/numedai-scale/mitura1/horizon_disentangled/models/MedVAE/model_weights",
    ):
        cand = os.path.join(base, filename)
        if os.path.exists(cand):
            return cand
    return local_ckpt_path


class MedVAEBackbone(nn.Module):
    """Wraps MedVAE AutoencoderKL_3D with offline XNAT checkpoint support."""

    def __init__(
        self,
        model_name: str = "medvae_4_1_3d",
        target_latent_channels: int = 4,
        freeze_backbone: bool = True,
        local_ckpt_path: Optional[str] = None,
    ):
        super().__init__()
        self.model_name = model_name
        self.target_latent_channels = target_latent_channels
        self.freeze_backbone = freeze_backbone
        self.spatial_downsample = 8 if "8" in model_name else 4
        ckpt_path = _resolve_medvae_ckpt(model_name, local_ckpt_path)

        try:
            from medvae.utils.factory import (
                FILE_DICT_ASSOCIATIONS,
                build_model,
                create_model,
                download_model_weights,
            )

            if model_name not in FILE_DICT_ASSOCIATIONS:
                raise ValueError(f"Model '{model_name}' not in {list(FILE_DICT_ASSOCIATIONS.keys())}")
            if ckpt_path is not None:
                config_fpath = download_model_weights(FILE_DICT_ASSOCIATIONS[model_name]["config"])
                self.vae = build_model(model_name, config_fpath, ckpt_path)
            else:
                self.vae = create_model(model_name, training=False, state_dict=True)
            self._native_latent_channels = self.vae.embed_dim
            self.load_info = {"backend": "medvae", "ckpt": ckpt_path}
        except ImportError:
            ch_mult = (1, 2, 4, 4) if self.spatial_downsample == 8 else (1, 2, 4)
            self.vae = LDMAutoencoderKL3D(ch_mult=ch_mult, embed_dim=1)
            self._native_latent_channels = 1
            if ckpt_path and os.path.exists(ckpt_path):
                raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                sd = raw.get("state_dict", raw)
                vae_sd = {k: v for k, v in sd.items() if not k.startswith(("channel_ds.", "channel_proj."))}
                missing, unexpected = self.vae.load_state_dict(vae_sd, strict=False)
                if missing or unexpected:
                    raise RuntimeError(f"MedVAE state_dict mismatch: missing={missing}, unexpected={unexpected}")
                self.load_info = {
                    "backend": "offline_ldm",
                    "ckpt": ckpt_path,
                    "loaded": len(vae_sd),
                    "ignored_aux_proj": len(sd) - len(vae_sd),
                    "missing": len(missing),
                    "unexpected": len(unexpected),
                }
                logger.info(
                    f"Loaded offline MedVAE ({model_name}) from {ckpt_path}: "
                    f"{len(sd)} tensors, missing={len(missing)}, unexpected={len(unexpected)}"
                )
            else:
                self.load_info = {"backend": "offline_ldm", "ckpt": None}
                logger.warning(f"MedVAE checkpoint not found at {ckpt_path}; using random init")

        if self._native_latent_channels != target_latent_channels:
            self.latent_proj = nn.Sequential(
                nn.Conv3d(self._native_latent_channels, target_latent_channels * 2, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(min(16, target_latent_channels * 2), target_latent_channels * 2),
                nn.GELU(),
                nn.Conv3d(target_latent_channels * 2, target_latent_channels, kernel_size=1, bias=True),
            )
            self.decode_proj = nn.Sequential(
                nn.Conv3d(target_latent_channels, self._native_latent_channels * 2, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(min(16, self._native_latent_channels * 2), self._native_latent_channels * 2),
                nn.GELU(),
                nn.Conv3d(self._native_latent_channels * 2, self._native_latent_channels, kernel_size=1, bias=True),
            )
        else:
            self.latent_proj = nn.Identity()
            self.decode_proj = nn.Identity()

        if freeze_backbone:
            self._freeze_backbone()

    def _freeze_backbone(self):
        for param in self.vae.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        for param in self.vae.parameters():
            param.requires_grad = True

    def encode_stage_2_inputs(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 5 and x.is_cuda:
            x = x.to(memory_format=torch.channels_last_3d)
        if self.freeze_backbone:
            with torch.no_grad():
                z = self.vae.encode(x).sample()
        else:
            z = self.vae.encode(x).sample()
        return self.latent_proj(z).contiguous()

    def decode_stage_2_outputs(self, z: torch.Tensor) -> torch.Tensor:
        z_native = self.decode_proj(z)
        if self.freeze_backbone:
            with torch.no_grad():
                return self.vae.decode(z_native)
        return self.vae.decode(z_native)

    def forward(self, x: torch.Tensor, decode: bool = False):
        z = self.encode_stage_2_inputs(x)
        return self.decode_stage_2_outputs(z) if decode else z

    def get_param_groups(self) -> dict:
        backbone_params = list(self.vae.parameters())
        proj_params = []
        if isinstance(self.latent_proj, nn.Sequential):
            proj_params += list(self.latent_proj.parameters())
            proj_params += list(self.decode_proj.parameters())
        return {"backbone": backbone_params, "projection": proj_params}
