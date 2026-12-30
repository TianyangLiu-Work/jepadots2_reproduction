from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    backbone_dim: int = 1024
    language_dim: int = 896
    grid_size: int = 24
    views: int = 2
    history_frames: int = 2
    adapter_dim: int = 256
    adapter_depth: int = 2
    adapter_heads: int = 4
    latent_dim: int = 192
    proprio_dim: int = 15
    depth: int = 4
    heads: int = 4
    action_dim: int = 7
    action_horizon: int = 8
    prediction_horizon: int = 2
    euler_steps: int = 8
    execute_steps: int = 2
    subspaces: int = 8
    subspace_dim: int = 24
    sigreg_projections: int = 1024
    sigreg_knots: int = 17
    subspace_seed: int = 3072
    subspace_weight: float = 0.04
    region_weight: float = 0.10

    def __post_init__(self):
        if self.latent_dim % self.heads or self.adapter_dim % self.adapter_heads:
            raise ValueError("Attention widths must be divisible by head counts")
        if not 0 < self.subspace_dim <= self.latent_dim:
            raise ValueError("Invalid subspace dimension")
        if not 0 < self.execute_steps <= self.action_horizon:
            raise ValueError("Invalid execution horizon")


def tiny_config():
    return ModelConfig(backbone_dim=16, language_dim=24, grid_size=3,
                       adapter_dim=32, latent_dim=24, adapter_depth=1, depth=2,
                       subspaces=3, subspace_dim=8, sigreg_projections=32)
