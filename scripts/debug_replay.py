import json
from pathlib import Path

import h5py
import numpy as np
import mujoco

from jepadots2.runtime import configure_libero, restore_demo_xml


base = configure_libero()
import robosuite.macros as macros
macros.IMAGE_CONVENTION = "opengl"
from libero.libero import benchmark
from libero.libero.envs import SegmentationRenderEnv

suite = benchmark.get_benchmark_dict()["libero_spatial"](task_order_index=0)
task = suite.get_task(0)
env = SegmentationRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(0), camera_heights=128, camera_widths=128)
env.reset()
with h5py.File(Path("data/libero/libero_spatial") / (task.name + "_demo.hdf5")) as f:
    demo = f["data/demo_49"]
    restore_demo_xml(env, demo.attrs["model_file"], base)
    t = min(50, len(demo["states"]) - 10)
    target = [demo["obs"][key][t].astype(float) for key in ["agentview_rgb", "eye_in_hand_rgb"]]
    for offset in range(-4, 5):
        obs = env.regenerate_obs_from_state(demo["states"][t + offset])
        errors = [float(np.abs(image - obs[key]).mean()) for image,key in zip(target,["agentview_image","robot0_eye_in_hand_image"])]
        joint_error = float(np.max(np.abs(obs["robot0_joint_pos"] - demo["obs/joint_states"][t])))
        ee_error = float(np.max(np.abs(obs["robot0_eef_pos"] - demo["obs/ee_pos"][t])))
        print(json.dumps(dict(offset=offset, rgb_mae=errors, joint_error=joint_error, ee_error=ee_error)), flush=True)
    env.regenerate_obs_from_state(demo["states"][t])
    obs, _, _, _ = env.step(demo["actions"][t].tolist())
    errors = [float(np.abs(image - obs[key]).mean()) for image,key in zip(target,["agentview_image","robot0_eye_in_hand_image"])]
    print(json.dumps(dict(mode="replay_action_from_previous_state",rgb_mae=errors,
                         joint_error=float(np.max(np.abs(obs["robot0_joint_pos"]-demo["obs/joint_states"][t]))))),flush=True)
    # mj_step leaves Cartesian positions at the pre-integration state. Test
    # rendering one integrator step before the saved post-action qpos.
    for fraction in [0.5, 1.0, 1.5, 2.0]:
        env.set_state(demo["states"][t + 1])
        mujoco.mj_integratePos(env.sim.model._model, env.sim.data.qpos,
                             env.sim.data.qvel, -fraction * env.sim.model.opt.timestep)
        obs = env.regenerate_obs_from_state(env.sim.get_state().flatten())
        errors = [float(np.abs(image - obs[key]).mean()) for image,key in zip(target,["agentview_image","robot0_eye_in_hand_image"])]
        ee_error = float(np.max(np.abs(obs["robot0_eef_pos"] - demo["obs/ee_pos"][t])))
        print(json.dumps(dict(mode="pre_integration_render", fraction=fraction,
                              rgb_mae=errors, ee_error=ee_error)), flush=True)
    print('camera_parameters',[(name,env.sim.model.cam_pos[env.sim.model.camera_name2id(name)].tolist(),env.sim.model.cam_quat[env.sim.model.camera_name2id(name)].tolist()) for name in ['agentview','robot0_eye_in_hand']],flush=True)
env.close()
