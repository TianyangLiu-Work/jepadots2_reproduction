import torch
from torch import nn

from .config import ModelConfig
from .losses import SubspaceSIGReg, masked_mse, region_loss
from .mot import JointWorldAction
from .representation import CrossViewReadout, DenseAdapter, PhysicalHistory


class Dots2Controller(nn.Module):
    """Downstream controller. Inputs are frozen V-JEPA features and Qwen word states."""
    def __init__(self, cfg=ModelConfig()):
        super().__init__()
        self.cfg = cfg
        self.adapter = DenseAdapter(cfg)
        self.physical = PhysicalHistory(cfg)
        self.readout = CrossViewReadout(cfg)
        self.joint = JointWorldAction(cfg)
        self.regularizer = SubspaceSIGReg(cfg)

    def encode_context(self, features, proprio, words, word_valid):
        grid = self.adapter(features)
        history, visual = self.physical(grid[:, :self.cfg.history_frames], proprio)
        task, attention = self.readout(grid[:, self.cfg.history_frames - 1], words, word_valid)
        return history, task, attention, visual, grid

    def training_loss(self, batch, generator=None):
        h, g, attention, visual, grid = self.encode_context(
            batch["features"], batch["proprio"], batch["words"], batch["word_valid"])
        if grid.shape[1] != self.cfg.history_frames + 1:
            raise ValueError("Training requires history and one future frame per camera")
        # Targets must retain gradients through the shared adapter and visual projection.
        target = self.physical.visual_latents(grid[:, -1])
        actions = batch["actions"]
        noise = torch.randn(actions.shape, dtype=actions.dtype, device=actions.device, generator=generator)
        time = torch.rand(actions.shape[0], dtype=actions.dtype, device=actions.device, generator=generator)
        noisy = (1 - time[:, None, None]) * noise + time[:, None, None] * actions
        hist_valid = batch["history_valid"].flatten(1, 2)
        state, velocity = self.joint(h, g, actions[:, :self.cfg.prediction_horizon], noisy, time, hist_valid)
        pred = masked_mse(state, target, batch["future_valid"])
        flow = masked_mse(velocity, actions - noise, batch["action_valid"])
        all_visual = torch.cat([visual, target[:, None]], 1)
        all_valid = torch.cat([batch["history_valid"], batch["future_valid"][:, None]], 1)
        sub = self.regularizer(all_visual, all_valid, generator=generator)
        region, count = region_loss(attention, batch.get("regions"), batch.get("verified_views"))
        total = pred + flow + self.cfg.subspace_weight * sub + self.cfg.region_weight * region
        return total, {"prediction": pred, "flow": flow, "subspace": sub, "region": region,
                       "region_roles": count}, {"history": h, "task": g, "target": target,
                                                "prediction": state, "attention": attention}

    @torch.no_grad()
    def act(self, features, proprio, words, word_valid, history_valid=None, noise=None, generator=None):
        h, g, attention, _, _ = self.encode_context(features, proprio, words, word_valid)
        if history_valid is not None:
            history_valid = history_valid.flatten(1, 2)
        actions = self.joint.sample(h, g, history_valid, noise=noise, generator=generator)
        return actions, attention

    def parameter_counts(self):
        return {name: sum(p.numel() for p in module.parameters())
                for name, module in self.named_children()}
