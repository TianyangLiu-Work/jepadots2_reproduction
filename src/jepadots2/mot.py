"""Two-expert MoT with Dots 2 Table 1 masking at EVERY layer.

Expert routing and action AdaLN follow the architecture of the cited LeWAM
(https://github.com/MinghaoFu/lewam); implementation below is independent.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig


class Layout:
    def __init__(self, cfg):
        i = 0
        for group, size in [("H", cfg.history_frames * cfg.views), ("S", cfg.views),
                            ("G", 3), ("C", cfg.prediction_horizon), ("U", cfg.action_horizon)]:
            setattr(self, group, slice(i, i + size))
            i += size
        self.size = i


def attention_mask(cfg, history_valid):
    """Return SDPA bool mask [B,1,N,N], True means visible."""
    layout = Layout(cfg)
    b = history_valid.shape[0]
    if history_valid.shape != (b, cfg.history_frames * cfg.views):
        raise ValueError("Bad history validity mask shape")
    if not history_valid.any(-1).all():
        raise ValueError("Each example needs at least one valid history token")
    mask = torch.zeros(layout.size, layout.size, dtype=torch.bool, device=history_valid.device)
    for group, visible in {"H": ["H"], "S": ["H", "S", "C"], "G": ["H", "G"],
                            "C": ["H"], "U": ["H", "G"]}.items():
        for source in visible:
            mask[getattr(layout, group), getattr(layout, source)] = True
    for group in ["C", "U"]:
        span = getattr(layout, group)
        size = span.stop - span.start
        mask[span, span] = torch.ones(size, size, dtype=torch.bool, device=mask.device).tril()
    mask = mask[None].expand(b, -1, -1).clone()
    mask[:, :, layout.H] &= history_valid[:, None]
    return mask[:, None]


class ExpertBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.latent_dim
        self.heads = cfg.heads
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.qkv = nn.ModuleList([nn.Linear(d, 3 * d) for _ in range(2)])
        self.output = nn.ModuleList([nn.Linear(d, d) for _ in range(2)])
        self.ffn = nn.ModuleList([nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))
                                  for _ in range(2)])
        self.time_modulation = nn.Sequential(nn.SiLU(), nn.Linear(d, 6*d))
        nn.init.zeros_(self.time_modulation[-1].weight)
        nn.init.zeros_(self.time_modulation[-1].bias)

    @staticmethod
    def route(modules, x, boundary):
        return torch.cat([modules[0](x[:, :boundary]), modules[1](x[:, boundary:])], dim=1)

    def forward(self, x, mask, layout, time):
        # Modulate only U. H/S/G/C never receive flow time, preventing leakage.
        mods = self.time_modulation(time).unsqueeze(1).chunk(6, -1)
        a_shift, a_scale, a_gate, f_shift, f_scale, f_gate = mods
        u = layout.U.start
        h = self.norm1(x)
        h = torch.cat([h[:, :u], h[:, u:] * (1 + a_scale) + a_shift], 1)
        b, n, d = x.shape
        qkv = self.route(self.qkv, h, layout.C.start)
        q, k, v = qkv.reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = self.route(self.output, out.transpose(1, 2).reshape(b, n, d), layout.C.start)
        x = x + torch.cat([out[:, :u], out[:, u:] * a_gate], 1)
        h = self.norm2(x)
        h = torch.cat([h[:, :u], h[:, u:] * (1 + f_scale) + f_shift], 1)
        out = self.route(self.ffn, h, layout.C.start)
        return x + torch.cat([out[:, :u], out[:, u:] * f_gate], 1)


class JointWorldAction(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg, self.layout = cfg, Layout(cfg)
        d = cfg.latent_dim
        self.state_queries = nn.Parameter(torch.randn(cfg.views, d) * 0.02)
        self.position = nn.Parameter(torch.randn(self.layout.size, d) * 0.02)
        self.clean_action = nn.Linear(cfg.action_dim, d)
        self.noisy_action = nn.Linear(cfg.action_dim, d)
        self.time = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.layers = nn.ModuleList([ExpertBlock(cfg) for _ in range(cfg.depth)])
        self.state_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.action_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.action_dim))

    def forward(self, history, task, clean_actions, noisy_actions, flow_time, history_valid=None):
        b = history.shape[0]
        if history_valid is None:
            history_valid = torch.ones(b, history.shape[1], dtype=torch.bool, device=history.device)
        mask = attention_mask(self.cfg, history_valid)
        tokens = torch.cat([history, self.state_queries[None].expand(b, -1, -1), task,
                            self.clean_action(clean_actions), self.noisy_action(noisy_actions)], dim=1)
        tokens = tokens + self.position
        half = self.cfg.latent_dim // 2
        freq = torch.exp(-math.log(10000) * torch.arange(half, device=tokens.device) / half)
        phase = flow_time.float().reshape(b, 1) * freq[None]
        time = self.time(torch.cat([phase.sin(), phase.cos()], -1).to(tokens.dtype))
        for layer in self.layers:
            tokens = layer(tokens, mask, self.layout, time)
        return self.state_head(tokens[:, self.layout.S]), self.action_head(tokens[:, self.layout.U])

    def sample(self, history, task, history_valid=None, noise=None, generator=None):
        b = history.shape[0]
        if noise is None:
            noise = torch.randn(b, self.cfg.action_horizon, self.cfg.action_dim,
                                device=history.device, dtype=history.dtype, generator=generator)
        actions = noise.clone()
        clean = history.new_zeros(b, self.cfg.prediction_horizon, self.cfg.action_dim)
        for step in range(self.cfg.euler_steps):
            time = history.new_full((b,), step / self.cfg.euler_steps)
            _, velocity = self(history, task, clean, actions, time, history_valid)
            actions = actions + velocity / self.cfg.euler_steps
        return actions
