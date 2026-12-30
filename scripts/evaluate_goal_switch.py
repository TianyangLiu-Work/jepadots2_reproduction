"""Paired plate/stove instructions from identical official plate-task starts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from annotate_regions import patch_region
from jepadots2.data import manifest_digest
from jepadots2.policy import Policy
from jepadots2.runtime import configure_libero, json_write, seed_everything


def array_hash(arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--starts", type=int, default=5)
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if not 1 <= args.starts <= 5 or args.max_steps < 1:
        raise ValueError("Use one to five paired official starts and a positive rollout limit")
    base = configure_libero()
    import robosuite.macros as macros
    macros.IMAGE_CONVENTION = "opengl"
    from libero.libero import benchmark
    from libero.libero.envs import SegmentationRenderEnv
    from libero.libero.envs.bddl_utils import robosuite_parse_problem
    torch.set_num_threads(4)
    policy = Policy(args.checkpoint)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    suite = benchmark.get_benchmark_dict()["libero_goal"](task_order_index=0)
    task_ids = {destination: next(i for i in range(suite.n_tasks)
                                if suite.get_task(i).name == f"put_the_bowl_on_the_{destination}")
                for destination in ["plate", "stove"]}
    goals = {name: robosuite_parse_problem(suite.get_task_bddl_file_path(i))["goal_state"]
             for name, i in task_ids.items()}
    plate_task = suite.get_task(task_ids["plate"])
    starts = torch.load(base / "init_files" / plate_task.problem_folder / plate_task.init_states_file,
                        map_location="cpu", weights_only=False)
    protocol = {**vars(args), "checkpoint_sha256": manifest_digest(args.checkpoint),
                "checkpoint_step": policy.checkpoint_step,
                "initial_scene_task": plate_task.name, "goals": goals,
                "region_rule": "visible instance segmentation, >=5% patch coverage; stove uses entire stove instance",
                "excluded_from_main_4000_trials": True,
                "implementation": {str(path): manifest_digest(path) for path in
                                   [Path("scripts/evaluate_goal_switch.py"), Path("scripts/annotate_regions.py"),
                                    *sorted(Path("src/jepadots2").glob("*.py"))]}}
    if (out / "protocol.json").exists() and json.loads((out / "protocol.json").read_text()) != protocol:
        raise ValueError("Paired evaluation directory contains a different protocol")
    json_write(out / "protocol.json", protocol)
    log_path = out / "trials.jsonl"
    results = [json.loads(row) for row in log_path.read_text().splitlines() if row.strip()] if log_path.exists() else []
    completed = {(row["start_id"], row["destination"]) for row in results}
    env = SegmentationRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(task_ids["plate"]),
                                camera_heights=128, camera_widths=128)
    try:
        with log_path.open("a") as log:
            for start_id in range(args.starts):
                for destination in ["plate", "stove"]:
                    if (start_id, destination) in completed:
                        continue
                    seed = args.seed + start_id
                    seed_everything(seed)
                    env.seed(seed)
                    env.reset()
                    obs = env.set_init_state(starts[start_id])
                    for goal in goals.values():
                        env.env.parsed_problem["goal_state"] = goal
                        if env.check_success():
                            raise ValueError("A requested destination is already satisfied at reset")
                    env.env.parsed_problem["goal_state"] = goals[destination]
                    policy.reset()
                    policy.observe(obs)
                    for _ in range(args.warmup_steps):
                        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                        policy.observe(obs)
                    initial_hash = array_hash([item for row in policy.history for item in row])
                    initial_images = np.stack([obs["agentview_image"], obs["robot0_eye_in_hand_image"]])
                    instance = "plate_1" if destination == "plate" else "flat_stove_1"
                    masks = np.stack([patch_region(obs[camera + "_segmentation_instance"].squeeze(-1)
                                                  == env.instance_to_id[instance])
                                      for camera in ["agentview", "robot0_eye_in_hand"]])
                    captured = {}

                    def save_history(module, inputs, outputs):
                        captured["history"] = outputs[0].detach().clone()

                    def save_task(module, inputs, outputs):
                        captured["task"] = outputs[0].detach().clone()

                    handles = [policy.model.physical.register_forward_hook(save_history),
                               policy.model.readout.register_forward_hook(save_task)]
                    gen = torch.Generator(device=policy.device).manual_seed(seed)
                    first, first_attention, steps, success = None, None, 0, False
                    instruction = suite.get_task(task_ids[destination]).language
                    while steps < args.max_steps:
                        actions, normalized, attention = policy.predict(instruction, generator=gen)
                        if first is None:
                            first, first_attention = normalized.copy(), attention.copy()
                            for handle in handles:
                                handle.remove()
                            h, g = captured["history"], captured["task"]
                            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                                world, _ = policy.model.joint(
                                    h, g, h.new_zeros(1, 2, 7), h.new_zeros(1, 8, 7), h.new_zeros(1))
                            np.savez_compressed(out / f"start_{start_id}_{destination}.npz",
                                                images=initial_images, attention=first_attention,
                                                requested_region=masks, first_normalized_actions=first,
                                                physical_history=h.float().cpu().numpy(),
                                                task_tokens=g.float().cpu().numpy(),
                                                world_prediction=world.float().cpu().numpy())
                        for action in actions[:policy.cfg.execute_steps]:
                            obs, _, _, _ = env.step(action.tolist())
                            policy.observe(obs)
                            steps += 1
                            success = bool(env.check_success())
                            if success or steps >= args.max_steps:
                                break
                        if success:
                            break
                    row = dict(start_id=start_id, destination=destination, instruction=instruction,
                               seed=seed, initial_observation_sha256=initial_hash,
                               success=success, steps=steps,
                               initial_goal_attention_mass=float((first_attention[1] * masks).sum()),
                               requested_region_patches=int(masks.sum()))
                    results.append(row)
                    log.write(json.dumps(row) + "\n")
                    log.flush()
                    print(json.dumps(row), flush=True)
    finally:
        env.close()
    pairs = []
    for start_id in range(args.starts):
        rows = [row for row in results if row["start_id"] == start_id]
        if len(rows) != 2 or len({r["initial_observation_sha256"] for r in rows}) != 1:
            raise AssertionError("Paired instructions did not receive identical physical histories")
        with np.load(out / f"start_{start_id}_plate.npz") as plate, np.load(out / f"start_{start_id}_stove.npz") as stove:
            pairs.append(dict(start_id=start_id,
                              action_sequence_l2=float(np.linalg.norm(plate["first_normalized_actions"] - stove["first_normalized_actions"])),
                              physical_max_abs=float(np.max(np.abs(plate["physical_history"] - stove["physical_history"]))),
                              world_prediction_max_abs=float(np.max(np.abs(plate["world_prediction"] - stove["world_prediction"])))))
    if any(row["physical_max_abs"] != 0 or row["world_prediction_max_abs"] != 0 for row in pairs):
        raise AssertionError("Instruction leaked into the physical/world branch")
    summary = dict(trials=len(results), successes=sum(r["success"] for r in results),
                   full_paired_protocol=args.starts == 5 and args.max_steps == 500,
                   mean_action_sequence_l2=float(np.mean([row["action_sequence_l2"] for row in pairs])),
                   mean_goal_attention_mass={d: float(np.mean([r["initial_goal_attention_mass"] for r in results
                                                              if r["destination"] == d])) for d in ["plate", "stove"]},
                   pairs=pairs, excluded_from_main_4000_trials=True)
    json_write(out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
