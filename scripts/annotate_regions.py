"""Independent sparse labels from training-only simulator replay.

These are NOT the authors' unreleased 24-demonstration annotations. Every view
must match the recorded RGB before its segmentation can supervise attention.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from jepadots2.data import IMAGE_KEYS, manifest_digest
from jepadots2.runtime import configure_libero, json_write, restore_demo_xml, replay_dataset_observation


def patch_region(mask):
    x = torch.from_numpy(mask.copy()).float()[None, None]
    x = F.interpolate(x, (384, 384), mode="nearest")[0, 0]
    coverage = x.reshape(24, 16, 24, 16).mean((1, 3))
    return (coverage >= 0.05).flatten().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="data/protocol/split.json")
    p.add_argument("--out", default="data/regions_independent.hdf5")
    p.add_argument("--frames-per-demo", type=int, default=60)
    p.add_argument("--max-view-mae", type=float, default=3.0)
    p.add_argument("--max-pose-error", type=float, default=1e-5)
    args = p.parse_args()
    base = configure_libero()
    import robosuite.macros as macros
    macros.IMAGE_CONVENTION = "opengl"
    from libero.libero import benchmark
    from libero.libero.envs import SegmentationRenderEnv
    manifest = json.loads(Path(args.split).read_text())
    selected = [t for t in manifest["tasks"] if t["suite"] == "libero_spatial"]
    selected += [t for t in manifest["tasks"] if t["suite"] == "libero_object"][:2]
    destination = Path(args.out)
    if destination.exists():
        raise FileExistsError("Annotation file already exists; use a new output to avoid replacing evidence")
    temp = destination.with_name(destination.name + ".partial")
    records = []
    count, roles, verified_count = 0, 0, 0
    torch.set_num_threads(2)
    with h5py.File(temp, "w") as output:
        output.attrs["provenance"] = "independent simulator labels; not original Dots 2 annotations"
        output.attrs["split_sha256"] = manifest_digest(args.split)
        output.attrs["max_view_mae"] = args.max_view_mae
        output.attrs["max_pose_error"] = args.max_pose_error
        output.attrs["replay_alignment"] = "states[t+1], reverse last Euler position integration for RGB"
        for task in selected:
            suite = benchmark.get_benchmark_dict()[task["suite"]](task_order_index=0)
            task_name = Path(task["file"]).stem.removesuffix("_demo")
            task_id = next(i for i in range(suite.n_tasks) if suite.get_task(i).name == task_name)
            env = SegmentationRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(task_id),
                                        camera_heights=128, camera_widths=128)
            try:
                with h5py.File(Path(manifest["data_root"]) / task["file"]) as source:
                    for demo_name in task["train"][:2]:
                        demo = source["data"][demo_name]
                        env.seed(manifest["seed"])
                        env.reset()
                        restore_demo_xml(env, demo.attrs["model_file"], base)
                        goal = env.env.parsed_problem["goal_state"]
                        if len(goal) != 1 or len(goal[0]) != 3:
                            raise ValueError(f"No unambiguous object/goal roles: {task_name} {goal}")
                        names = goal[0][1:]
                        role_ids = []
                        for name in names:
                            candidates = [key for key in env.instance_to_id if name == key or name.startswith(key + "_")]
                            if len(candidates) != 1:
                                raise ValueError(f"Ambiguous segmentation role: {name}")
                            role_ids.append(env.instance_to_id[candidates[0]])
                        # Exclude unavailable t+2 targets while preserving original timestep indices.
                        times = np.unique(np.linspace(1, len(demo["actions"]) - 3,
                                                      args.frames_per_demo, dtype=int))
                        for t in times:
                            obs, geometry = replay_dataset_observation(env, demo, t)
                            geometry_valid = max(geometry.values()) <= args.max_pose_error
                            regions = np.zeros((2, 2, 576), dtype=bool)
                            verified = np.zeros((2, 2), dtype=bool)
                            errors = []
                            for view, (image_key, camera) in enumerate(zip(IMAGE_KEYS, ["agentview", "robot0_eye_in_hand"])):
                                recorded = demo["obs"][image_key][int(t)].astype(np.float32)
                                rendered = obs[camera + "_image"].astype(np.float32)
                                error = float(np.abs(recorded - rendered).mean())
                                errors.append(error)
                                if not geometry_valid or error > args.max_view_mae:
                                    continue
                                segmentation = obs[camera + "_segmentation_instance"].squeeze(-1)
                                for role, instance_id in enumerate(role_ids):
                                    verified[role, view] = True
                                    regions[role, view] = patch_region(segmentation == instance_id)
                            key = f"{task['file']}/{demo_name}/{int(t)}"
                            group = output.create_group(key)
                            group.create_dataset("regions", data=regions, compression="gzip")
                            group.create_dataset("verified_views", data=verified)
                            group.attrs["rgb_mae"] = errors
                            for name, value in geometry.items():
                                group.attrs[name] = value
                            group.attrs["role_objects"] = json.dumps(names)
                            count += 1
                            roles += int(regions.any((1, 2)).sum())
                            verified_count += int(verified[0].sum())
                            records.append(dict(window=key, rgb_mae=errors,
                                                **geometry,
                                                supervised_roles=int(regions.any((1, 2)).sum())))
                        output.flush()
                        print(json.dumps({"task": task_name, "demo": demo_name,
                                          "instants": count, "supervised_roles": roles,
                                          "verified_views": verified_count}), flush=True)
            finally:
                env.close()
        output.attrs["instants"] = count
        output.attrs["supervised_roles"] = roles
    if roles == 0:
        raise ValueError("No replay-verified visible targets; annotation file is not usable")
    temp.replace(destination)
    summary = dict(provenance="independently_generated_not_author_annotations", tasks=len(selected),
                   demonstrations=2 * len(selected), instants=count, supervised_roles=roles,
                   verified_views=verified_count, total_views=count * 2,
                   max_view_mae=args.max_view_mae, max_pose_error=args.max_pose_error,
                   replay_alignment="states[t+1], reverse last Euler position integration for RGB",
                   split_sha256=manifest_digest(args.split), records=records)
    json_write(destination.with_suffix(".json"), summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}), flush=True)


if __name__ == "__main__":
    main()
