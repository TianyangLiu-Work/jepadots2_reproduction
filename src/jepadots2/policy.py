from collections import deque

import numpy as np
import torch

from .config import ModelConfig
from .model import Dots2Controller
from .perception import FrozenVision, VisualLanguage
from .runtime import load_language_state


def observation_arrays(obs):
    from robosuite.utils.transform_utils import quat2axisangle
    images = np.stack([obs["agentview_image"], obs["robot0_eye_in_hand_image"]])
    proprio = np.concatenate([obs["robot0_joint_pos"], obs["robot0_gripper_qpos"],
                              obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"])])
    return images.transpose(0, 3, 1, 2).copy(), proprio.astype(np.float32)


class Policy:
    def __init__(self, checkpoint, device="cuda"):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.config, self.stats = state["config"], state["statistics"]
        self.cfg = ModelConfig(**state["model_config"])
        self.device = torch.device(device)
        self.vision = FrozenVision(self.config["vision_checkpoint"], self.config["vision_source"],
                                   self.config["vision_chunk_size"]).to(self.device)
        self.language = VisualLanguage(self.config["base_vlm"], self.config["qwen"],
                                       gradient_checkpointing=False).to(self.device)
        load_language_state(self.language, state["language"])
        self.model = Dots2Controller(self.cfg).to(self.device)
        self.model.load_state_dict(state["controller"], strict=True)
        self.language.eval()
        self.model.eval()
        self.checkpoint_step = state["step"]
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.cfg.history_frames)

    def observe(self, obs):
        self.history.append(observation_arrays(obs))

    @torch.no_grad()
    def predict(self, instruction, generator=None, noise=None):
        actions, normalized, attention = self.predict_batch(
            [self.history], [instruction], generators=[generator], noise=noise)
        return actions[0], normalized[0], attention[0]

    @torch.no_grad()
    def predict_batch(self, histories, instructions, generators=None, noise=None):
        """Batch independent rollout histories; each trial owns its random stream."""
        if len(histories) != len(instructions) or not histories:
            raise ValueError("One nonempty history is required per instruction")
        padded, counts = [], []
        for source in histories:
            history = list(source)[-self.cfg.history_frames:]
            if not history:
                raise ValueError("Observe the current state before asking for actions")
            counts.append(len(history))
            while len(history) < self.cfg.history_frames:
                history.insert(0, history[0])
            padded.append(history)
        images = torch.from_numpy(np.stack([[h[0] for h in row] for row in padded])).to(self.device)
        proprio = np.stack([[h[1] for h in row] for row in padded])
        proprio = (proprio - np.array(self.stats["proprio_mean"])) / np.array(self.stats["proprio_std"])
        proprio = torch.tensor(proprio, dtype=torch.float32, device=self.device)
        valid = torch.zeros(len(histories), self.cfg.history_frames, self.cfg.views,
                            dtype=torch.bool, device=self.device)
        for i, count in enumerate(counts):
            valid[i, -count:] = True
        features = self.vision(images)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            words, word_valid = self.language(features[:, -1], instructions)
            history, task, attention, _, _ = self.model.encode_context(features, proprio, words, word_valid)
            if noise is None and generators is not None:
                if len(generators) != len(histories):
                    raise ValueError("One random generator is required per trial")
                noise = torch.stack([torch.randn(self.cfg.action_horizon, self.cfg.action_dim,
                                                device=self.device, dtype=history.dtype, generator=g)
                                     for g in generators])
            normalized = self.model.joint.sample(history, task, valid.flatten(1, 2), noise=noise)
        normalized = normalized.float().cpu().numpy()
        actions = normalized * np.array(self.stats["action_std"]) + np.array(self.stats["action_mean"])
        return np.clip(actions, -1, 1), normalized, attention.float().cpu().numpy()
