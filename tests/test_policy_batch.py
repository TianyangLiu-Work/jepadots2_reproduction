from collections import deque

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from jepadots2.config import tiny_config
from jepadots2.model import Dots2Controller
from jepadots2.policy import Policy


class SmallVision(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.projection = nn.Linear(3, cfg.backbone_dim * 2)

    def forward(self, images):
        b, t, v, c, h, w = images.shape
        pooled = F.adaptive_avg_pool2d(images.reshape(-1, c, h, w).float() / 255,
                                      self.cfg.grid_size).flatten(2).transpose(1, 2)
        return self.projection(pooled).reshape(b, t, v, self.cfg.grid_size**2, -1)


class SmallLanguage(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def forward(self, features, instructions):
        words = torch.zeros(len(instructions), max(map(len, instructions)), self.cfg.language_dim)
        valid = torch.zeros(words.shape[:2], dtype=torch.bool)
        for i, text in enumerate(instructions):
            for j, char in enumerate(text):
                words[i, j] = torch.sin(torch.arange(self.cfg.language_dim) + ord(char)) + features[i].mean()
                valid[i, j] = True
        return words, valid


def small_policy():
    torch.manual_seed(7)
    policy = Policy.__new__(Policy)
    policy.cfg, policy.device = tiny_config(), torch.device("cpu")
    policy.stats = dict(proprio_mean=[0]*15, proprio_std=[1]*15, action_mean=[0]*7, action_std=[1]*7)
    policy.model = Dots2Controller(policy.cfg).eval()
    policy.vision, policy.language = SmallVision(policy.cfg).eval(), SmallLanguage(policy.cfg)
    policy.reset()
    return policy


def test_batched_trials_match_individual_histories_and_random_streams():
    policy = small_policy()
    rng = np.random.default_rng(11)
    histories = [deque([(rng.integers(256, size=(2, 3, 6, 6), dtype=np.uint8),
                         rng.normal(size=15).astype(np.float32)) for _ in range(length)], maxlen=2)
                 for length in [1, 2, 2]]
    instructions = ["a", "long", "bc"]
    seeds = [21, 22, 23]
    _, batch, _ = policy.predict_batch(histories, instructions,
                                      generators=[torch.Generator().manual_seed(seed) for seed in seeds])
    for i, (history, text, seed) in enumerate(zip(histories, instructions, seeds)):
        policy.history = history
        _, single, _ = policy.predict(text, generator=torch.Generator().manual_seed(seed))
        np.testing.assert_allclose(batch[i], single, atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError, match="Observe"):
        policy.predict_batch([[]], ["a"])
