"""MAIOA 1: MNAI All In One AI.

A from-scratch any-to-any model. One decoder-only text transformer at the
center, with a small encoder per extra modality. Every encoder projects its
output into the text embedding space, so text, image, audio, and video all
arrive as tokens the same transformer can read.

Sizes come from a config dict, never from hard-coded numbers. The default
config is the 0.9B one in configs/maioa-1-0.9b.yaml.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# small building blocks, shared by text and encoders

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


def _rope_freqs(dim, seq_len, theta, device, dtype):
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    ang = torch.outer(t, inv)
    return torch.cos(ang).to(dtype), torch.sin(ang).to(dtype)


def _apply_rope(x, cos, sin):
    # x is (batch, heads, seq, head_dim), head_dim even
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    cos = cos[: x.shape[2]].unsqueeze(0).unsqueeze(0)
    sin = sin[: x.shape[2]].unsqueeze(0).unsqueeze(0)
    out_a = a * cos - b * sin
    out_b = b * cos + a * sin
    return torch.cat([out_a, out_b], dim=-1)


class CausalAttention(nn.Module):
    """Grouped-query attention with RoPE and a causal mask."""

    def __init__(self, hidden, heads, kv_heads, dropout=0.0):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = hidden // heads
        self.q = nn.Linear(hidden, heads * self.head_dim, bias=False)
        self.k = nn.Linear(hidden, kv_heads * self.head_dim, bias=False)
        self.v = nn.Linear(hidden, kv_heads * self.head_dim, bias=False)
        self.o = nn.Linear(hidden, hidden, bias=False)
        self.dropout = dropout

    def forward(self, x, cos, sin, mask=None):
        b, t, _ = x.shape
        q = self.q(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        if self.kv_heads != self.heads:
            reps = self.heads // self.kv_heads
            k = k.repeat_interleave(reps, dim=1)
            v = v.repeat_interleave(reps, dim=1)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0,
            is_causal=(mask is None),
        )
        return self.o(y.transpose(1, 2).contiguous().view(b, t, -1))


class SwiGLU(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate = nn.Linear(hidden, intermediate, bias=False)
        self.up = nn.Linear(hidden, intermediate, bias=False)
        self.down = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    """One pre-norm transformer block: attention, then SwiGLU."""

    def __init__(self, hidden, heads, kv_heads, intermediate, dropout=0.0):
        super().__init__()
        self.norm1 = RMSNorm(hidden)
        self.attn = CausalAttention(hidden, heads, kv_heads, dropout)
        self.norm2 = RMSNorm(hidden)
        self.mlp = SwiGLU(hidden, intermediate)

    def forward(self, x, cos, sin, mask=None):
        x = x + self.attn(self.norm1(x), cos, sin, mask)
        x = x + self.mlp(self.norm2(x))
        return x


# the text backbone

class TextBackbone(nn.Module):
    """Llama-style decoder. Tied embeddings, so llama.cpp reads it as-is."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        h = cfg["hidden_size"]
        self.embed = nn.Embedding(cfg["vocab_size"], h)
        self.blocks = nn.ModuleList([
            Block(h, cfg["num_heads"], cfg["num_kv_heads"],
                  cfg["intermediate_size"], cfg.get("dropout", 0.0))
            for _ in range(cfg["num_layers"])
        ])
        self.norm = RMSNorm(h)
        self.lm_head = nn.Linear(h, cfg["vocab_size"], bias=False)
        if cfg.get("tie_embeddings", True):
            self.lm_head.weight = self.embed.weight

    def forward(self, x, mask=None):
        t = x.shape[1]
        cos, sin = _rope_freqs(
            self.cfg["hidden_size"] // self.cfg["num_heads"], t,
            self.cfg.get("rope_theta", 500000.0), x.device, x.dtype)
        for block in self.blocks:
            x = block(x, cos, sin, mask)
        return self.norm(x)

    def logits(self, x, mask=None):
        return self.lm_head(self.forward(x, mask))


# small encoders, one per extra modality

class EncoderBlock(nn.Module):
    """Plain pre-norm block without a causal mask, for encoders."""

    def __init__(self, hidden, heads, mlp_size, dropout=0.0):
        super().__init__()
        self.norm1 = RMSNorm(hidden)
        self.attn = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.norm2 = RMSNorm(hidden)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, mlp_size),
            nn.GELU(),
            nn.Linear(mlp_size, hidden),
        )

    def forward(self, x):
        y, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x), need_weights=False)
        x = x + y
        return x + self.mlp(self.norm2(x))


class VisionEncoder(nn.Module):
    """Small ViT. Reads an image, returns one token per patch plus a CLS token."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        h = cfg["hidden_size"]
        self.patch = nn.Conv2d(3, h, kernel_size=cfg["patch_size"], stride=cfg["patch_size"])
        n = (cfg["image_size"] // cfg["patch_size"]) ** 2 + 1
        self.cls = nn.Parameter(torch.zeros(1, 1, h))
        self.pos = nn.Parameter(torch.zeros(1, n, h))
        self.blocks = nn.ModuleList([
            EncoderBlock(h, cfg["num_heads"], cfg["mlp_size"])
            for _ in range(cfg["num_layers"])
        ])
        self.norm = RMSNorm(h)

    def forward(self, images):
        x = self.patch(images).flatten(2).transpose(1, 2)
        cls = self.cls.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class AudioEncoder(nn.Module):
    """Mel spectrogram in, tokens out. Two conv layers shrink time first."""

    def __init__(self, cfg):
        super().__init__()
        h = cfg["hidden_size"]
        self.conv = nn.Sequential(
            nn.Conv1d(cfg["mel_bins"], h, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(h, h, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.pos = nn.Parameter(torch.zeros(1, 4096, h))
        self.blocks = nn.ModuleList([
            EncoderBlock(h, cfg["num_heads"], cfg["mlp_size"])
            for _ in range(cfg["num_layers"])
        ])
        self.norm = RMSNorm(h)

    def forward(self, mel):
        x = self.conv(mel).transpose(1, 2)
        x = x + self.pos[:, : x.shape[1]]
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class VideoEncoder(nn.Module):
    """Reuses the vision encoder frame by frame, then pools over time.

    Takes the shared vision encoder, so images and video frames use the
    same weights and the video path only adds its temporal layers.
    """

    def __init__(self, vision_encoder, cfg):
        super().__init__()
        self.frames = vision_encoder
        h = cfg["hidden_size"]
        self.temporal = nn.ModuleList([
            EncoderBlock(h, cfg["num_heads"], h * 4)
            for _ in range(cfg["temporal_layers"])
        ])
        self.norm = RMSNorm(h)

    def forward(self, video):
        b, t, c, hh, w = video.shape
        flat = video.reshape(b * t, c, hh, w)
        feats = self.frames(flat)[:, 0]
        feats = feats.view(b, t, -1)
        for block in self.temporal:
            feats = block(feats)
        return self.norm(feats)


class Projector(nn.Module):
    """One linear layer that moves encoder features into text space."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.proj(x)


# the whole model

class MAIOA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.text = TextBackbone(cfg["model"])
        h = cfg["model"]["hidden_size"]
        self.vision = VisionEncoder(cfg["vision"])
        self.audio = AudioEncoder(cfg["audio"])
        # video shares the vision encoder, it only adds temporal layers
        self.video = VideoEncoder(self.vision, cfg["video"])
        self.vision_proj = Projector(cfg["vision"]["hidden_size"], h)
        self.audio_proj = Projector(cfg["audio"]["hidden_size"], h)
        self.video_proj = Projector(cfg["video"]["hidden_size"], h)
        self._init_weights()
        # init touched the tied weight twice, once per side; tie once more
        if cfg["model"].get("tie_embeddings", True):
            self.text.lm_head.weight = self.text.embed.weight

    def _init_weights(self):
        # small init, like Llama: every weight starts near zero so the first
        # loss is near ln(vocab) and training is stable from step one
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.Conv1d, nn.Conv2d)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.MultiheadAttention):
                nn.init.normal_(m.in_proj_weight, mean=0.0, std=0.02)
                nn.init.normal_(m.out_proj.weight, mean=0.0, std=0.02)

    def _apply(self, fn, recurse=True):
        # .to() and friends rebuild each parameter, which un-ties the
        # embeddings, so tie them again after every move
        out = super()._apply(fn, recurse)
        if self.text.cfg.get("tie_embeddings", True):
            self.text.lm_head.weight = self.text.embed.weight
        return out

    def embed_inputs(self, input_ids, pixel_values=None, audio_values=None, video_values=None):
        x = self.text.embed(input_ids)
        prefix = []
        if pixel_values is not None:
            prefix.append(self.vision_proj(self.vision(pixel_values)))
        if audio_values is not None:
            prefix.append(self.audio_proj(self.audio(audio_values)))
        if video_values is not None:
            prefix.append(self.video_proj(self.video(video_values)))
        if prefix:
            x = torch.cat(prefix + [x], dim=1)
        return x

    def forward(self, input_ids, labels=None, pixel_values=None,
                audio_values=None, video_values=None):
        x = self.embed_inputs(input_ids, pixel_values, audio_values, video_values)
        # prefix tokens shift the labels, so only the text part carries a loss
        shift = x.shape[1] - input_ids.shape[1]
        hidden = self.text(x)
        logits = self.text.lm_head(hidden)
        out = {"logits": logits}
        if labels is not None:
            full = torch.full((labels.shape[0], shift), -100,
                              dtype=labels.dtype, device=labels.device)
            full = torch.cat([full, labels], dim=1)
            out["loss"] = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                full[:, 1:].reshape(-1), ignore_index=-100)
        return out

    @torch.no_grad()
    def generate(self, input_ids, max_new=64, temperature=0.0, **kw):
        ids = input_ids
        for _ in range(max_new):
            logits = self.text.logits(self.text.embed(ids))[:, -1]
            nxt = logits.argmax(-1, keepdim=True) if temperature == 0 else \
                torch.multinomial(F.softmax(logits / temperature, dim=-1), 1)
            ids = torch.cat([ids, nxt], dim=1)
            if (nxt == 2).all():
                break
        return ids


def count_params(model):
    # one pass over named_parameters, so shared weights count once
    parts = {}
    for name, p in model.named_parameters():
        if name.startswith("video.frames"):
            key = "vision"
        elif name.split(".")[0].endswith("_proj"):
            key = "projectors"
        else:
            key = name.split(".")[0]
        parts[key] = parts.get(key, 0) + p.numel()
    return sum(parts.values()), parts


def default_config():
    return {
        "model": {
            "vocab_size": 32768, "hidden_size": 2048, "num_layers": 24,
            "num_heads": 16, "num_kv_heads": 4, "intermediate_size": 4096,
            "max_seq_len": 4096, "rope_theta": 500000.0, "tie_embeddings": True,
        },
        "vision": {
            "image_size": 224, "patch_size": 14, "hidden_size": 512,
            "num_layers": 8, "num_heads": 8, "mlp_size": 2048,
        },
        "audio": {
            "mel_bins": 80, "hidden_size": 512, "num_layers": 6,
            "num_heads": 8, "mlp_size": 2048,
        },
        "video": {
            "frames": 8, "temporal_layers": 2, "hidden_size": 512, "num_heads": 8,
        },
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None, help="yaml config, default is the 0.9B one")
    args = p.parse_args()
    if args.config:
        import yaml
        with open(args.config) as f:
            raw = yaml.safe_load(f)
        cfg = {
            "model": raw["model"],
            "vision": raw["vision"],
            "audio": raw["audio"],
            "video": raw["video"],
        }
    else:
        cfg = default_config()
    m = MAIOA(cfg)
    total, parts = count_params(m)
    print(f"total params: {total:,}")
    for k, v in parts.items():
        print(f"  {k}: {v:,}")
