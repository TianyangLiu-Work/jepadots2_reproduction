import json
import os
from pathlib import Path
import random

import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_libero(root=None):
    root = Path(root or Path(__file__).resolve().parents[2]).resolve()
    config_dir = root / ".libero"
    config_dir.mkdir(exist_ok=True)
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    source = root / "references/LIBERO"
    if str(source) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(source))
    benchmark = source / "libero/libero"
    import yaml
    config = {"benchmark_root": str(benchmark), "bddl_files": str(benchmark / "bddl_files"),
              "init_states": str(benchmark / "init_files"), "assets": str(benchmark / "assets"),
              "datasets": str(root / "data/libero")}
    (config_dir / "config.yaml").write_text(yaml.safe_dump(config))
    return benchmark


def atomic_torch_save(state, destination):
    destination = Path(destination)
    partial = destination.with_name(destination.name + ".partial")
    torch.save(state, partial)
    partial.replace(destination)


def trainable_language_state(module):
    names = {name for name, param in module.named_parameters() if param.requires_grad}
    return {name: value.detach().cpu() for name, value in module.state_dict().items() if name in names}


def load_language_state(module, state):
    expected = {name for name, param in module.named_parameters() if param.requires_grad}
    if expected != set(state):
        raise ValueError("LoRA checkpoint does not match the configured adapter parameters")
    incompatible = module.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(incompatible.unexpected_keys)


def move_batch(batch, device):
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


def json_write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def restore_demo_xml(env, xml, libero_root):
    """Relocate recorded assets while preserving original camera/fixture transforms."""
    import xml.etree.ElementTree as ET
    from libero.libero.utils.utils import postprocess_model_xml
    tree = ET.fromstring(postprocess_model_xml(xml))
    for node in tree.iter():
        filename = node.get("file")
        if filename and "/assets/" in filename and not Path(filename).is_file():
            suffix = filename.split("/assets/", 1)[1]
            candidate = Path(libero_root) / "assets" / suffix
            if not candidate.is_file():
                raise FileNotFoundError(f"Recorded asset cannot be relocated: {filename}")
            node.set("file", str(candidate))
    env.reset_from_xml_string(ET.tostring(tree, encoding="unicode"))


def replay_dataset_observation(env, demo, time_index):
    """Align original LIBERO RGB with its saved pre-action states.

    create_dataset.py stores obs AFTER action[t], but states BEFORE action[t].
    mj_step's Cartesian sensor poses precede the last Euler integration while
    joint positions follow it. Reverse only that position integration for RGB.
    This helper is for annotations, never for closed-loop environment stepping.
    """
    import mujoco
    t = int(time_index)
    if t + 1 >= len(demo["states"]):
        raise ValueError("The final observation has no saved post-action state")
    env.set_state(demo["states"][t + 1])
    if env.sim.model.opt.integrator != mujoco.mjtIntegrator.mjINT_EULER:
        raise ValueError("Dataset replay alignment requires the original Euler integrator")
    indices = env.env.robots[0]._ref_joint_pos_indexes
    joint_error = float(np.max(np.abs(env.sim.data.qpos[indices] - demo["obs/joint_states"][t])))
    mujoco.mj_integratePos(env.sim.model._model, env.sim.data.qpos, env.sim.data.qvel,
                         -env.sim.model.opt.timestep)
    obs = env.regenerate_obs_from_state(env.sim.get_state().flatten())
    ee_error = float(np.max(np.abs(obs["robot0_eef_pos"] - demo["obs/ee_pos"][t])))
    geometry = {"post_action_joint_error": joint_error, "render_ee_position_error": ee_error}
    return obs, geometry
