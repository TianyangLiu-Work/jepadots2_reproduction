"""Batched inference over independent LIBERO trials, with resumable trial logs."""
import argparse
from collections import deque
from contextlib import ExitStack
import json
from pathlib import Path
import signal
import time

import numpy as np
import torch

from jepadots2.data import SUITES, manifest_digest
from jepadots2.policy import Policy, observation_arrays
from jepadots2.runtime import configure_libero, json_write, seed_everything


def summarize(results, args, expected_ids):
    finished = {row["id"] for row in results}
    complete = finished == expected_ids
    return dict(trials=len(results), successes=sum(r["success"] for r in results),
                success_rate=sum(r["success"] for r in results) / max(len(results), 1),
                requested_trials=len(expected_ids), requested_protocol_complete=complete,
                paper_protocol_complete=complete and len(expected_ids) == 4000
                and args.max_steps == 600 and args.warmup_steps == 10
                and args.seeds == [0, 100000] and set(args.suites) == set(SUITES),
                suites={s: {"trials": sum(r["suite"] == s for r in results),
                            "successes": sum(r["success"] for r in results if r["suite"] == s)}
                        for s in args.suites})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--parallel-envs", type=int, default=8)
    p.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    p.add_argument("--task-ids", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--starts", type=int, default=50)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 100000])
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--warmup-steps", type=int, default=10)
    args = p.parse_args()
    if not 1 <= args.starts <= 50 or any(i not in range(10) for i in args.task_ids):
        raise ValueError("Invalid official start/task selection")
    if args.parallel_envs < 1 or args.max_steps < 1 or args.warmup_steps < 0:
        raise ValueError("Invalid rollout length or parallelism")
    if any(len(x) != len(set(x)) for x in [args.suites, args.task_ids, args.seeds]):
        raise ValueError("Repeated trial selections are not allowed")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = configure_libero()
    import robosuite.macros as macros
    macros.IMAGE_CONVENTION = "opengl"
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    torch.set_num_threads(4)
    policy = Policy(args.checkpoint)
    protocol = {**vars(args), "checkpoint_sha256": manifest_digest(args.checkpoint),
                "checkpoint_step": policy.checkpoint_step,
                "seed_rule": "base_seed + task_id * 1000 + start_id",
                "image_convention": "opengl",
                "implementation": {str(path): manifest_digest(path) for path in
                                   [Path("scripts/evaluate_parallel.py"), *sorted(Path("src/jepadots2").glob("*.py"))]}}
    if (out / "protocol.json").exists() and json.loads((out / "protocol.json").read_text()) != protocol:
        raise ValueError("Evaluation output contains a different checkpoint, code, or protocol")
    json_write(out / "protocol.json", protocol)
    log_path = out / "trials.jsonl"
    results = [json.loads(s) for s in log_path.read_text().splitlines() if s.strip()] if log_path.exists() else []
    completed = {r["id"] for r in results}
    expected_ids = {f"{suite}/{task}/{seed}/{start}" for suite in args.suites for task in args.task_ids
                    for seed in args.seeds for start in range(args.starts)}
    if len(completed) != len(results) or not completed <= expected_ids:
        raise ValueError("Trial log contains duplicate or unexpected IDs")
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, stop)
    with log_path.open("a") as log:
        for suite_name in args.suites:
            suite = benchmark.get_benchmark_dict()[suite_name](task_order_index=0)
            for task_id in args.task_ids:
                if stopping:
                    break
                task = suite.get_task(task_id)
                pending = [(seed, i) for seed in args.seeds for i in range(args.starts)
                           if f"{suite_name}/{task_id}/{seed}/{i}" not in completed]
                if not pending:
                    continue
                starts = torch.load(base / "init_files" / task.problem_folder / task.init_states_file,
                                    map_location="cpu", weights_only=False)
                with ExitStack() as stack:
                    envs = []
                    for _ in range(min(args.parallel_envs, len(pending))):
                        env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(task_id),
                                                 camera_heights=128, camera_widths=128)
                        stack.callback(env.close)
                        envs.append(env)
                    for begin in range(0, len(pending), len(envs)):
                        if stopping:
                            break
                        active = []
                        for env, (seed, start_id) in zip(envs, pending[begin:begin + len(envs)]):
                            trial_seed = seed + task_id * 1000 + start_id
                            seed_everything(trial_seed)
                            env.seed(trial_seed)
                            env.reset()
                            obs = env.set_init_state(starts[start_id])
                            history = deque([observation_arrays(obs)], maxlen=policy.cfg.history_frames)
                            for _ in range(args.warmup_steps):
                                obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                                history.append(observation_arrays(obs))
                            active.append(dict(env=env, history=history, seed=seed, start_id=start_id,
                                               generator=torch.Generator(device=policy.device).manual_seed(trial_seed),
                                               steps=0, started=time.monotonic()))
                        while active and not stopping:
                            actions, _, _ = policy.predict_batch(
                                [row["history"] for row in active], [task.language] * len(active),
                                generators=[row["generator"] for row in active])
                            remaining = []
                            for row, chunk in zip(active, actions):
                                success = False
                                for action in chunk[:policy.cfg.execute_steps]:
                                    obs, _, _, _ = row["env"].step(action.tolist())
                                    row["history"].append(observation_arrays(obs))
                                    row["steps"] += 1
                                    success = bool(row["env"].check_success())
                                    if success or row["steps"] >= args.max_steps:
                                        break
                                if not success and row["steps"] < args.max_steps:
                                    remaining.append(row)
                                    continue
                                trial_id = f"{suite_name}/{task_id}/{row['seed']}/{row['start_id']}"
                                result = dict(id=trial_id, suite=suite_name, task_id=task_id, task=task.name,
                                              base_seed=row["seed"], start_id=row["start_id"], success=success,
                                              steps=row["steps"], seconds=time.monotonic() - row["started"])
                                results.append(result)
                                completed.add(trial_id)
                                log.write(json.dumps(result) + "\n")
                                log.flush()
                                print(json.dumps(result), flush=True)
                                json_write(out / "summary.json", summarize(results, args, expected_ids))
                            active = remaining
    summary = summarize(results, args, expected_ids)
    json_write(out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
