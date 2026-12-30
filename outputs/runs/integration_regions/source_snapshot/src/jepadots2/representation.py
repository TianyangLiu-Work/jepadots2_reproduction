"""Dense visual features, instruction-free history, and cross-view role queries."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig


class DenseAdapter(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d, n = cfg.adapter_dim, cfg.grid_size ** 2
        self.projection = nn.Linear(cfg.backbone_dim * 2, d)
        self.position = nn.Parameter(torch.randn(1, n, d) * 0.02)
        self.camera = nn.Parameter(torch.randn(cfg.views, 1, d) * 0.02)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d, cfg.adapter_heads, d * 4,
                                       dropout=0, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(cfg.adapter_depth)
        ])

    def forward(self, features):
        # [B,T,V,P,2*D]; each image has its own attention, with no temporal mixing.
        b, t, v, n, _ = features.shape
        if (v, n) != (self.cfg.views, self.cfg.grid_size ** 2):
            raise ValueError("Unexpected camera count or patch grid")
        x = self.projection(features) + self.camera + self.position
        x = x.reshape(b * t * v, n, -1)
        for layer in self.layers:
            x = layer(x)
        return x.reshape(b, t, v, n, -1)


class PhysicalHistory(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        # Hidden sizes are reproduction choices; the paper does not give them.
        self.visual = nn.Sequential(nn.Linear(2 * cfg.adapter_dim, 2 * cfg.latent_dim),
                                    nn.GELU(), nn.Linear(2 * cfg.latent_dim, cfg.latent_dim))
        self.robot = nn.Sequential(nn.Linear(cfg.proprio_dim, cfg.latent_dim), nn.GELU(),
                                   nn.Linear(cfg.latent_dim, cfg.latent_dim))
        y, x = torch.meshgrid(torch.linspace(-1, 1, cfg.grid_size),
                              torch.linspace(-1, 1, cfg.grid_size), indexing="ij")
        self.register_buffer("coordinates", torch.stack([x.flatten(), y.flatten()], dim=-1))

    def visual_latents(self, grid):
        weights = grid.float().softmax(dim=-2)
        locations = torch.einsum("...pc,px->...cx", weights, self.coordinates.float())
        return self.visual(locations.flatten(-2).to(grid.dtype))

    def forward(self, grid, proprio):
        visual = self.visual_latents(grid)
        # proprio: [B,T,15], added only AFTER the visual regularization target.
        history = visual + self.robot(proprio).unsqueeze(2)
        return history.flatten(1, 2), visual


class CrossViewReadout(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.adapter_dim
        self.language = nn.Linear(cfg.language_dim, d)
        self.queries = nn.Parameter(torch.randn(2, d) * 0.02)
        self.instruction_attention = nn.MultiheadAttention(d, cfg.adapter_heads,
                                                          batch_first=True, dropout=0)
        self.key = nn.Linear(d, d)
        self.output = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.task_projection = nn.Linear(d, cfg.latent_dim)

    def forward(self, current_grid, instruction_states, instruction_valid):
        b, v, n, d = current_grid.shape
        if instruction_valid.dtype != torch.bool or not instruction_valid.any(-1).all():
            raise ValueError("Each instruction must contain at least one valid word")
        words = self.language(instruction_states)
        q, _ = self.instruction_attention(self.queries[None].expand(b, -1, -1), words, words,
                                           key_padding_mask=~instruction_valid, need_weights=False)
        x = current_grid.reshape(b, v * n, d)
        scores = torch.einsum("brd,bnd->brn", q, self.key(x)) / math.sqrt(d)
        attention = scores.float().softmax(-1).to(x.dtype)
        # count_include_pad=False avoids reducing the local mean at image borders.
        image = current_grid.permute(0, 1, 3, 2).reshape(b * v, d, self.cfg.grid_size, self.cfg.grid_size)
        local = F.avg_pool2d(image, 3, stride=1, padding=1, count_include_pad=False)
        local = local.flatten(2).transpose(1, 2).reshape(b, v * n, d)
        values = x + local
        roles = self.norm(q + self.output(attention @ values))
        valid = instruction_valid.unsqueeze(-1)
        mean = (words * valid).sum(1) / valid.sum(1)
        tokens = self.task_projection(torch.cat([roles, mean[:, None]], dim=1))
        return tokens, attention.reshape(b, 2, v, n)
