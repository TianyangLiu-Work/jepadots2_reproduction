"""Grouped subspace SIGReg and region-mass supervision.

SIGReg numerical convention follows intcomp/Sub-JEPA (17 knots in [0,3],
Gaussian window, Epps-Pulley statistic multiplied by group sample count).
"""
import torch
from torch import nn
from torch.nn import functional as F


class SubspaceSIGReg(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.num_proj = cfg.sigreg_projections
        gen = torch.Generator().manual_seed(cfg.subspace_seed)
        # Independent orthonormal bases within each subspace, not a partition.
        q, _ = torch.linalg.qr(torch.randn(cfg.subspaces, cfg.latent_dim, cfg.subspace_dim,
                                          generator=gen), mode="reduced")
        self.register_buffer("bases", q)
        t = torch.linspace(0, 3, cfg.sigreg_knots)
        w = torch.full_like(t, 6 / (len(t) - 1))
        w[[0, -1]] *= 0.5
        self.register_buffer("knots", t)
        self.register_buffer("phi", (-t.square() / 2).exp())
        self.register_buffer("weights", w * (-t.square() / 2).exp())

    def forward(self, z, valid=None, generator=None):
        # z [B,T,V,D]. Never pool examples from distinct cameras or times.
        if z.ndim != 4:
            raise ValueError("Expected [batch,time,camera,visual_dim]")
        if valid is None:
            valid = torch.ones(z.shape[:-1], dtype=torch.bool, device=z.device)
        groups = z.flatten(1, 2).transpose(0, 1).float()
        masks = valid.flatten(1, 2).T
        k, _, p = self.bases.shape
        directions = torch.randn(k, p, self.num_proj, device=z.device, generator=generator)
        directions = F.normalize(directions, dim=1)
        total = z.float().sum() * 0
        count = 0
        with torch.autocast(device_type=z.device.type, enabled=False):
            for group, mask in zip(groups, masks):
                x = group[mask]
                if x.shape[0] < 2:
                    continue
                projected = torch.einsum("bd,kdp,kpr->kbr", x, self.bases.float(), directions)
                phase = projected[..., None] * self.knots
                error = (phase.cos().mean(1) - self.phi).square() + phase.sin().mean(1).square()
                total = total + (error @ self.weights).mean() * len(x)
                count += 1
        return total / max(count, 1)


def region_loss(attention, target_regions=None, verified_views=None):
    """Masks [B,role,V,P], verification [B,role,V]; unlabeled roles are omitted."""
    if target_regions is None:
        return attention.float().sum() * 0, 0
    if target_regions.shape != attention.shape or verified_views is None:
        raise ValueError("Region annotations and verified-view masks are required together")
    alpha = attention.float()
    verified = verified_views.bool().unsqueeze(-1)
    target = target_regions.bool() & verified
    visible = target.any(dim=(-1, -2))
    if not visible.any():
        return alpha.sum() * 0, 0
    mass = (alpha * target).sum((-1, -2))
    denominator = (alpha * verified).sum((-1, -2))
    loss = -(mass[visible].clamp_min(1e-12).log() - denominator[visible].clamp_min(1e-12).log())
    return loss.mean(), int(visible.sum())


def masked_mse(prediction, target, valid):
    if valid.shape != prediction.shape[:-1]:
        raise ValueError("Validity mask must match non-feature dimensions")
    loss = (prediction.float() - target.float()).square().mean(-1)
    return (loss * valid).sum() / valid.sum().clamp_min(1)
