"""MiniAudioFM model: a small time-conditioned 2D U-Net for rectified flow matching.

The model predicts the velocity field v(x_t, t) along the straight-line path

    x_t = (1 - t) * noise + t * data,      t in [0, 1]
    target velocity = data - noise

Data are normalised log-mel spectrograms shaped [B, 1, n_mels, frames].
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    """Architecture description saved inside every checkpoint."""

    preset: str = "Tiny"
    n_mels: int = 80
    base_channels: int = 32
    channel_mult: Tuple[int, ...] = (1, 2, 4, 8)
    blocks_per_level: int = 1
    time_dim: int = 128
    attn_heads: int = 4
    dropout: float = 0.0

    @property
    def channels(self) -> Tuple[int, ...]:
        return tuple(self.base_channels * m for m in self.channel_mult)

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["channel_mult"] = list(self.channel_mult)
        return d

    @classmethod
    def from_dict(cls, data: Dict) -> "ModelConfig":
        allowed = {f for f in cls.__dataclass_fields__}
        clean = {k: v for k, v in data.items() if k in allowed}
        if "channel_mult" in clean:
            clean["channel_mult"] = tuple(int(x) for x in clean["channel_mult"])
        clean.setdefault("preset", "Custom")
        return cls(**clean)


PRESETS: Dict[str, Dict] = {
    "Tiny": dict(base_channels=32, channel_mult=(1, 2, 4, 8), blocks_per_level=1,
                 time_dim=128, attn_heads=4),
    "Small": dict(base_channels=48, channel_mult=(1, 2, 4, 8), blocks_per_level=2,
                  time_dim=192, attn_heads=6),
    "Medium": dict(base_channels=64, channel_mult=(1, 2, 4, 8), blocks_per_level=2,
                   time_dim=256, attn_heads=8),
}
PRESET_NAMES = tuple(PRESETS.keys())


def make_model_config(preset: str = "Tiny", n_mels: int = 80) -> ModelConfig:
    key = next((k for k in PRESETS if k.lower() == str(preset).lower()), None)
    if key is None:
        raise ValueError(f"Unknown model preset '{preset}'. Choose one of: {', '.join(PRESETS)}.")
    return ModelConfig(preset=key, n_mels=int(n_mels), **PRESETS[key])


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def _groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


def sinusoidal_embedding(values: torch.Tensor, dim: int) -> torch.Tensor:
    """Classic sinusoidal embedding for scalar values in [0, 1]."""
    half = dim // 2
    if half == 0:
        return values.unsqueeze(-1)
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=values.device, dtype=torch.float32) / max(half - 1, 1)
    )
    args = values.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if emb.shape[-1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[-1]))
    return emb


def _spatial_positional_embedding(h: int, w: int, dim: int, device, dtype) -> torch.Tensor:
    """2D sinusoidal positions for bottleneck self-attention, shape [h*w, dim]."""
    half = dim // 2
    y_dim = half
    x_dim = dim - half

    def axis_pos(length: int, d: int) -> torch.Tensor:
        pos = torch.arange(length, device=device, dtype=torch.float32)
        if d <= 0:
            return torch.empty(length, 0, device=device)
        half_d = max(d // 2, 1)
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half_d, device=device, dtype=torch.float32) / max(half_d, 1)
        ) * 1000.0
        ang = pos[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return emb[:, :d]

    py = axis_pos(h, y_dim)[:, None, :].expand(h, w, y_dim)
    px = axis_pos(w, x_dim)[None, :, :].expand(h, w, x_dim)
    return torch.cat([py, px], dim=-1).reshape(h * w, dim).to(dtype=dtype)


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(sinusoidal_embedding(t, self.dim))


class ResBlock(nn.Module):
    """Residual conv block with FiLM-style time conditioning."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, in_ch * 2)
        self.norm2 = nn.GroupNorm(_groups(out_ch), out_ch)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.time_proj(F.silu(temb)).chunk(2, dim=1)
        h = self.norm1(x)
        h = h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = F.silu(h)
        h = self.conv1(h)
        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)
        return h + self.skip(x)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        pad_h, pad_w = h % 2, w % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
        return self.conv(x)


class BottleneckAttention(nn.Module):
    """Lightweight 2D self-attention at the smallest resolution."""

    def __init__(self, channels: int, heads: int = 4, dropout: float = 0.0):
        super().__init__()
        while heads > 1 and channels % heads != 0:
            heads -= 1
        self.channels = channels
        self.norm = nn.GroupNorm(_groups(channels), channels)
        self.attn = nn.MultiheadAttention(channels, heads, dropout=dropout, batch_first=True)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        residual = x
        z = self.norm(x)
        tokens = z.flatten(2).transpose(1, 2)  # [B, HW, C]
        pos = _spatial_positional_embedding(h, w, c, x.device, tokens.dtype)
        tokens = tokens + pos.unsqueeze(0)
        attended, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        attended = attended.transpose(1, 2).reshape(b, c, h, w)
        attended = self.proj(attended)
        return residual + attended


# ---------------------------------------------------------------------------
# U-Net velocity model
# ---------------------------------------------------------------------------

class RectifiedFlowUNet(nn.Module):
    """Small 2D U-Net predicting the rectified-flow velocity of a log-mel clip."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        channels = config.channels
        time_dim = config.time_dim
        self.time_embed = TimeEmbedding(time_dim)
        self.in_conv = nn.Conv2d(1, channels[0], kernel_size=3, padding=1)

        # Encoder
        self.enc_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        in_ch = channels[0]
        for level, ch in enumerate(channels):
            blocks = nn.ModuleList()
            for _ in range(config.blocks_per_level):
                blocks.append(ResBlock(in_ch, ch, time_dim, config.dropout))
                in_ch = ch
            self.enc_blocks.append(blocks)
            if level < len(channels) - 1:
                self.downsamples.append(Downsample(ch))

        # Bottleneck
        self.mid_block1 = ResBlock(in_ch, in_ch, time_dim, config.dropout)
        self.mid_attn = BottleneckAttention(in_ch, config.attn_heads, config.dropout)
        self.mid_block2 = ResBlock(in_ch, in_ch, time_dim, config.dropout)

        # Decoder (populated in reverse channel order, mirrored at forward time)
        rev = list(reversed(channels))
        self.up_blocks = nn.ModuleList()   # one per skip connection (len-1)
        self.up_convs = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        in_ch = rev[0]
        for i in range(1, len(rev)):
            out_ch = rev[i]
            self.up_blocks.append(Upsample(in_ch))
            self.up_convs.append(nn.Conv2d(in_ch + out_ch, out_ch, kernel_size=1))
            blocks = nn.ModuleList()
            cur = out_ch
            for _ in range(config.blocks_per_level):
                blocks.append(ResBlock(cur, out_ch, time_dim, config.dropout))
                cur = out_ch
            self.dec_blocks.append(blocks)
            in_ch = out_ch

        self.out_norm = nn.GroupNorm(_groups(channels[0]), channels[0])
        self.out_conv = nn.Conv2d(channels[0], 1, kernel_size=3, padding=1)
        # Start near the identity/no-op velocity so early training is stable.
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    @property
    def downsample_factor(self) -> int:
        return 2 ** (len(self.config.channels) - 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"Expected input [B, 1, n_mels, frames], got {tuple(x.shape)}")
        if x.shape[2] != self.config.n_mels:
            raise ValueError(
                f"Model expects {self.config.n_mels} mel bins but received {x.shape[2]}. "
                "Fix: load a checkpoint/model that matches the dataset mel-bin setting."
            )
        if t.ndim == 0:
            t = t.expand(x.shape[0])
        elif t.ndim == 1 and t.shape[0] == 1 and x.shape[0] > 1:
            t = t.expand(x.shape[0])
        t = t.to(device=x.device)

        orig_h, orig_w = x.shape[-2:]
        mult = self.downsample_factor
        pad_h = (mult - orig_h % mult) % mult
        pad_w = (mult - orig_w % mult) % mult
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        temb = self.time_embed(t)
        h = self.in_conv(x)

        skips = []
        for level, blocks in enumerate(self.enc_blocks):
            for block in blocks:
                h = block(h, temb)
            skips.append(h)
            if level < len(self.downsamples):
                h = self.downsamples[level](h)

        h = self.mid_block1(h, temb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, temb)

        # skips: [enc0, enc1, enc2, enc3]; decoder consumes enc2, enc1, enc0
        for idx in range(len(self.up_blocks)):
            skip = skips[-2 - idx]
            h = self.up_blocks[idx](h, skip.shape[-2:])
            h = torch.cat([h, skip], dim=1)
            h = self.up_convs[idx](h)
            for block in self.dec_blocks[idx]:
                h = block(h, temb)

        h = self.out_norm(h)
        h = F.silu(h)
        out = self.out_conv(h)
        return out[..., :orig_h, :orig_w]

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Rectified flow loss and Euler ODE sampler
# ---------------------------------------------------------------------------

def rectified_flow_loss(
    model: nn.Module,
    x1: torch.Tensor,
    t: Optional[torch.Tensor] = None,
    noise: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """MSE between predicted and target velocity along straight-line paths.

    x1: clean normalised log-mel data [B, 1, F, T]
    """
    b = x1.shape[0]
    x0 = torch.randn_like(x1) if noise is None else noise
    if t is None:
        t = torch.rand(b, device=x1.device, dtype=torch.float32)
    t = t.to(device=x1.device, dtype=torch.float32)
    tv = t.view(b, 1, 1, 1)
    x_t = (1.0 - tv) * x0 + tv * x1
    target = x1 - x0
    pred = model(x_t, t)
    return F.mse_loss(pred.float(), target.float())


@torch.no_grad()
def sample_rectified_flow(
    model: nn.Module,
    shape: Tuple[int, ...],
    steps: int = 16,
    device: Optional[torch.device] = None,
    generator: Optional[torch.Generator] = None,
    noise: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Euler ODE integration from t=0 noise to t=1 data in `steps` steps."""
    if steps < 1:
        raise ValueError("Sampling steps must be at least 1.")
    model.eval()
    device = device or next(model.parameters()).device
    if noise is None:
        x = torch.randn(shape, device=device, generator=generator)
    else:
        x = noise.to(device)
    b = x.shape[0]
    dt = 1.0 / float(steps)
    for i in range(steps):
        t = torch.full((b,), i * dt, device=device, dtype=torch.float32)
        v = model(x, t)
        x = x + dt * v.float()
    return x


def load_model_from_checkpoint_dict(ckpt: Dict) -> RectifiedFlowUNet:
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = RectifiedFlowUNet(cfg)
    model.load_state_dict(ckpt["model_state"], strict=True)
    return model


if __name__ == "__main__":
    # Tiny smoke test / parameter report: python model.py
    for name in PRESET_NAMES:
        cfg = make_model_config(name, 80)
        m = RectifiedFlowUNet(cfg)
        print(f"{name:7s} params={m.parameter_count():,} channels={cfg.channels}")
    cfg = make_model_config("Tiny", 80)
    m = RectifiedFlowUNet(cfg)
    x = torch.randn(2, 1, 80, 126)
    t = torch.rand(2)
    print("forward:", tuple(m(x, t).shape), "loss:", float(rectified_flow_loss(m, x)))
