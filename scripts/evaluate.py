"""Official LIBERO closed-loop trials; partial runs stay explicitly partial."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from jepadots2.data import SUITES
from jepadots2.policy import Policy
from jepadots2.runtime import configure_libero, json_write, seed_everything


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    p.add_argument("--task-ids", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--starts", type=int, default=50)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 100000])
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--save-video", action="store_true")
    args = p.parse_args()
    if not 1 <= args.starts <= 50 or any(i not in range(10) for i in args.task_ids):
        raise ValueError("Invalid official start/task selection")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = configure_libero()
    import robosuite.macros as macros
    macros.IMAGE_CONVENTION = "opengl"  # Verified against original HDF5 metadata.
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    torch.set_num_threads(4)
    policy = Policy(args.checkpoint)
    checkpoint_hash = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    protocol = {**vars(args), "checkpoint_sha256": checkpoint_hash, "checkpoint_step": policy.checkpoint_step,
                "seed_rule": "base_seed + task_id * 1000 + start_id", "image_convention": "opengl"}
    if (out / "protocol.json").exists():
        if json.loads((out / "protocol.json").read_text()) != protocol:
            raise ValueError("Evaluation output contains a different checkpoint/protocol")
    json_write(out / "protocol.json", protocol)
    results = []
    log_path = out / "trials.jsonl"
    if log_path.exists():
        results = [json.loads(s) for s in log_path.read_text().splitlines() if s.strip()]
    completed = {r["id"] for r in results}
    with log_path.open("a") as log:
        for suite_name in args.suites:
            suite = benchmark.get_benchmark_dict()[suite_name](task_order_index=0)
            for task_id in args.task_ids:
                task = suite.get_task(task_id)
                # Trusted official LIBERO init files contain numpy arrays, not just tensors.
                starts = torch.load(base / "init_files" / task.problem_folder / task.init_states_file,
                                    map_location="cpu", weights_only=False)
                env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(task_id),
                                         camera_heights=128, camera_widths=128)
                try:
                    for seed in args.seeds:
                        for start_id in range(args.starts):
                            trial_id = f"{suite_name}/{task_id}/{seed}/{start_id}"
                            if trial_id in completed:
                                continue
                            trial_seed = seed + task_id * 1000 + start_id
                            seed_everything(trial_seed)
                            env.seed(trial_seed)
                            env.reset()
                            obs = env.set_init_state(starts[start_id])
                            policy.reset()
                            policy.observe(obs)
                            for _ in range(args.warmup_steps):
                                obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                                policy.observe(obs)
                            gen = torch.Generator(device=policy.device).manual_seed(trial_seed)
                            success, steps, frames = False, 0, []
                            tick = time.monotonic()
                            while steps < args.max_steps:
                                actions, _, _ = policy.predict(task.language, generator=gen)
                                for action in actions[:policy.cfg.execute_steps]:
                                    obs, _, _, _ = env.step(action.tolist())
                                    policy.observe(obs)  # Adjacent raw control frames, including intermediate observations.
                                    steps += 1
                                    if args.save_video:
                                        frames.append(obs["agentview_image"][::-1].copy())
                                    success = bool(env.check_success())
                                    if success or steps == args.max_steps:
                                        break
                                if success:
                                    break
                            row = dict(id=trial_id, suite=suite_name, task_id=task_id, task=task.name,
                                       base_seed=seed, start_id=start_id, success=success,
                                       steps=steps, seconds=time.monotonic() - tick)
                            results.append(row)
                            log.write(json.dumps(row) + "\n")
                            log.flush()
                            print(json.dumps(row), flush=True)
                            if frames:
                                import imageio.v3 as iio
                                iio.imwrite(out / (trial_id.replace("/", "_") + ".mp4"), np.stack(frames), fps=20)
                finally:
                    env.close()
    expected = len(args.suites) * len(args.task_ids) * len(args.seeds) * args.starts
    summary = dict(trials=len(results), successes=sum(r["success"] for r in results),
                   success_rate=sum(r["success"] for r in results) / max(len(results), 1),
                   requested_trials=expected, requested_protocol_complete=len(results) == expected,
                   paper_protocol_complete=len(results) == 4000 and args.max_steps == 600
                   and args.warmup_steps == 10 and args.seeds == [0, 100000]
                   and set(args.suites) == set(SUITES) and set(args.task_ids) == set(range(10)),
                   suites={s: {"trials": sum(r["suite"] == s for r in results),
                               "successes": sum(r["success"] for r in results if r["suite"] == s)} for s in args.suites})
    json_write(out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
