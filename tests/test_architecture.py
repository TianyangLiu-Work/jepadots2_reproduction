import copy

import pytest
import torch

from jepadots2.config import ModelConfig, tiny_config
from jepadots2.losses import SubspaceSIGReg, region_loss
from jepadots2.model import Dots2Controller
from jepadots2.mot import JointWorldAction, Layout, attention_mask
from jepadots2.representation import CrossViewReadout, PhysicalHistory

torch.set_num_threads(2)


def make_batch(cfg, batch=4):
    torch.manual_seed(42)
    return dict(features=torch.randn(batch, 3, cfg.views, cfg.grid_size**2, cfg.backbone_dim*2),
                proprio=torch.randn(batch, 2, cfg.proprio_dim),
                words=torch.randn(batch, 5, cfg.language_dim),
                word_valid=torch.ones(batch, 5, dtype=torch.bool),
                actions=torch.randn(batch, cfg.action_horizon, cfg.action_dim),
                history_valid=torch.ones(batch, 2, cfg.views, dtype=torch.bool),
                future_valid=torch.ones(batch, cfg.views, dtype=torch.bool),
                action_valid=torch.ones(batch, cfg.action_horizon, dtype=torch.bool))


def active_joint():
    cfg = tiny_config()
    model = JointWorldAction(cfg).eval()
    # Exercise every path, including AdaLN gates that start at zero during training.
    for layer in model.layers:
        torch.nn.init.normal_(layer.time_modulation[-1].weight, std=0.1)
        torch.nn.init.normal_(layer.time_modulation[-1].bias, std=0.1)
    args = [torch.randn(2, 4, cfg.latent_dim), torch.randn(2, 3, cfg.latent_dim),
            torch.randn(2, 2, 7), torch.randn(2, 8, 7), torch.rand(2)]
    return cfg, model, args


@pytest.mark.parametrize("input_index", [1, 3, 4])
def test_world_is_invariant_to_language_noisy_action_and_flow_time(input_index):
    _, model, args = active_joint()
    before, _ = model(*args)
    changed = list(args)
    changed[input_index] = torch.randn_like(changed[input_index]) * 3
    after, _ = model(*changed)
    torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_policy_cannot_read_demonstrated_actions_or_world_queries():
    _, model, args = active_joint()
    _, before = model(*args)
    args[2] = torch.randn_like(args[2]) * 20
    with torch.no_grad():
        model.state_queries.add_(10 * torch.randn_like(model.state_queries))
    _, after = model(*args)
    torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_no_indirect_gradient_leak_and_allowed_paths_remain_active():
    _, model, args = active_joint()
    args = [x.requires_grad_() for x in args]
    world, policy = model(*args)
    gw = torch.autograd.grad(world.square().sum(), args, retain_graph=True, allow_unused=True)
    gp = torch.autograd.grad(policy.square().sum(), args, allow_unused=True)
    for index in [1, 3, 4]:
        assert gw[index] is None or gw[index].abs().max() == 0
    assert gw[0].abs().sum() > 0 and gw[2].abs().sum() > 0
    assert gp[2] is None or gp[2].abs().max() == 0
    assert gp[0].abs().sum() > 0 and gp[1].abs().sum() > 0


def test_causal_action_mask_and_padded_history():
    cfg, model, args = active_joint()
    valid = torch.tensor([[False, True, False, True]]).expand(2, -1)
    _, before = model(*args, history_valid=valid)
    args[3][:, 4:] += 50
    args[0] = args[0].clone()
    args[0][:, ~valid[0]] += 50
    _, after = model(*args, history_valid=valid)
    torch.testing.assert_close(before[:, :4], after[:, :4], rtol=0, atol=0)
    mask = attention_mask(cfg, valid)
    layout = Layout(cfg)
    assert not mask[:, :, :, layout.H][:, :, :, ~valid[0]].any()


def test_cross_view_softmax_and_instruction_padding():
    cfg = tiny_config()
    layer = CrossViewReadout(cfg).eval()
    grid = torch.randn(2, 2, 9, 32)
    words = torch.randn(2, 5, 24)
    valid = torch.tensor([[True, True, False, False, False]]).expand(2, -1)
    g, attention = layer(grid, words, valid)
    torch.testing.assert_close(attention.sum((-1, -2)), torch.ones(2, 2))
    words[:, 2:] += 1000
    g2, a2 = layer(grid, words, valid)
    torch.testing.assert_close(g, g2)
    torch.testing.assert_close(attention, a2)
    assert g.shape == (2, 3, cfg.latent_dim)
    with pytest.raises(ValueError):
        layer(grid, words, torch.zeros_like(valid))


def test_region_supervision_renormalizes_only_verified_views():
    alpha = torch.tensor([[[[0.1, 0.3], [0.2, 0.4]], [[0.1, 0.3], [0.2, 0.4]]]], requires_grad=True)
    region = torch.zeros_like(alpha, dtype=torch.bool)
    region[0, 0, 0, 0] = True
    verified = torch.tensor([[[True, False], [False, False]]])
    loss, count = region_loss(alpha, region, verified)
    torch.testing.assert_close(loss, -torch.tensor(0.25).log())
    assert count == 1
    loss.backward()
    assert alpha.grad[0, 1].abs().sum() == 0
    assert alpha.grad[0, 0, 1].abs().sum() == 0


def test_regularizer_detects_within_group_collapse():
    cfg = tiny_config()
    reg = SubspaceSIGReg(cfg)
    normal = torch.randn(256, 3, 2, cfg.latent_dim)
    # Strong variation between cameras/times must not count as minibatch variation.
    collapsed = torch.randn(1, 3, 2, cfg.latent_dim).expand(256, -1, -1, -1).clone()
    ln = reg(normal, generator=torch.Generator().manual_seed(9))
    lc = reg(collapsed, generator=torch.Generator().manual_seed(9))
    assert lc > ln * 10
    torch.testing.assert_close(reg.bases.transpose(-1, -2) @ reg.bases,
                               torch.eye(cfg.subspace_dim).expand(cfg.subspaces, -1, -1))


def test_target_gradients_are_not_stopped_and_robot_state_cannot_mask_visual_collapse():
    cfg = tiny_config()
    model = Dots2Controller(cfg)
    batch = make_batch(cfg)
    batch["features"].requires_grad_()
    loss, terms, out = model.training_loss(batch)
    out["target"].retain_grad()
    terms["prediction"].backward()
    assert out["target"].grad.abs().sum() > 0
    assert batch["features"].grad[:, -1].abs().sum() > 0
    history = PhysicalHistory(cfg)
    grid = torch.randn(3, 2, 2, 9, 32)
    z1 = history(grid, torch.zeros(3, 2, 15))[1]
    z2 = history(grid, torch.randn(3, 2, 15) * 100)[1]
    torch.testing.assert_close(z1, z2, rtol=0, atol=0)


def test_training_step_and_seeded_sampling():
    cfg = tiny_config()
    model = Dots2Controller(cfg)
    batch = make_batch(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(2):
        optimizer.zero_grad()
        loss, _, _ = model.training_loss(batch)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
    model.eval()
    args = (batch["features"][:, :2], batch["proprio"], batch["words"], batch["word_valid"])
    a, _ = model.act(*args, generator=torch.Generator().manual_seed(1))
    b, _ = model.act(*args, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert a.shape == (4, 8, 7)
