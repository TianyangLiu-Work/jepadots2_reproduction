"""Verify reset, recorded-state replay, camera alignment, segmentation, and stepping."""
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from jepadots2.runtime import configure_libero, json_write, restore_demo_xml


def main():
    base = configure_libero()
    import robosuite.macros as macros
    macros.IMAGE_CONVENTION = "opengl"
    from libero.libero import benchmark
    from libero.libero.envs import SegmentationRenderEnv
    suite = benchmark.get_benchmark_dict()["libero_spatial"](task_order_index=0)
    task = suite.get_task(0)
    path = Path("data/libero/libero_spatial") / (task.name + "_demo.hdf5")
    env = SegmentationRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(0), camera_heights=128, camera_widths=128)
    try:
        env.seed(0)
        env.reset()
        with h5py.File(path) as f:
            demo = f["data/demo_0"]
            restore_demo_xml(env, demo.attrs["model_file"], base)
            time = min(50, len(demo["states"]) - 1)
            obs = env.regenerate_obs_from_state(demo["states"][time])
            images = {}
            for source, destination in [("agentview_rgb", "agentview_image"), ("eye_in_hand_rgb", "robot0_eye_in_hand_image")]:
                recorded, rendered = demo["obs"][source][time], obs[destination]
                images[source] = {"mae": float(np.abs(recorded.astype(float) - rendered).mean()),
                                  "vertical_flip_mae": float(np.abs(recorded.astype(float) - rendered[::-1]).mean())}
            action = demo["actions"][time]
        after, reward, done, _ = env.step(action.tolist())
        result = dict(task=task.name, image_convention="opengl", camera_errors=images,
                      observations={k: list(v.shape) for k, v in obs.items() if isinstance(v, np.ndarray)},
                      instances=env.instance_to_id, step_completed=True, reward=float(reward), done=bool(done))
        json_write("outputs/simulator_smoke.json", result)
        print(json.dumps(result), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
