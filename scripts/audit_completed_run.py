"""Independently reconcile a completed run with its raw logs and saved arrays."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml

from jepadots2.data import SUITES, manifest_digest
from jepadots2.runtime import json_write


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, message, atol=1e-7):
    require(math.isfinite(actual) and math.isfinite(expected)
            and math.isclose(actual, expected, rel_tol=1e-6, abs_tol=atol), message)


def check_trials(rows, expected_ids, max_steps, identify):
    """Reject duplicates, missing trials, and premature unsuccessful termination."""
    identities = [identify(row) for row in rows]
    require(len(identities) == len(set(identities)), "Duplicate trial identity")
    require(set(identities) == expected_ids, "Missing or unexpected trial identities")
    for row in rows:
        require(type(row["success"]) is bool, "Success must be a boolean")
        require(type(row["steps"]) is int and 1 <= row["steps"] <= max_steps,
                "Invalid rollout length")
        require(row["success"] or row["steps"] == max_steps,
                "An unsuccessful trial terminated before the protocol limit")
    return sum(row["success"] for row in rows)


def finite_tensors(value):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite_tensors(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_tensors(item) for item in value)
    return not isinstance(value, float) or math.isfinite(value)


class Audit:
    def __init__(self):
        self.files = {}

    def record(self, path):
        path = Path(path)
        self.files[str(path)] = manifest_digest(path)
        return path

    def read(self, path, lines=False):
        path = self.record(path)
        text = path.read_text()
        return [json.loads(row) for row in text.splitlines() if row.strip()] if lines else json.loads(text)

    def fingerprints(self, fingerprints):
        for name, expected in fingerprints.items():
            self.record(name)
            require(self.files[name] == expected, f"Fingerprint changed: {name}")

    def implementation(self, protocol, script, extra=()):
        expected = {script, *extra, *map(str, Path("src/jepadots2").glob("*.py"))}
        require(set(protocol["implementation"]) == expected, "Incomplete implementation fingerprint list")
        self.fingerprints(protocol["implementation"])

    def training(self, run, config_path):
        metadata = self.read(run / "run.json")
        completion = self.read(run / "completion.json")
        require(completion["step"] == completion["scheduled_steps"] == 15000
                and completion["complete_training_schedule"], "Full training is not complete")
        config = yaml.safe_load(self.record(config_path).read_text())
        require(config == metadata["config"], "Current training configuration changed")
        require(config["epochs"] == 60 and config["updates_per_epoch"] == 250
                and config["batch_size"] == 64 and config["seed"] == 3072,
                "Unexpected main training schedule")
        snapshot = yaml.safe_load(self.record(run / "source_snapshot/config.yaml").read_text())
        require(snapshot == config, "Initial training configuration differs")
        fingerprints = dict(metadata["input_fingerprints"])
        validation_digest = fingerprints.pop("selected_validation_windows")
        self.fingerprints(fingerprints)
        protocol = Path(config["protocol"])
        windows = self.read(protocol / "validation_windows.json")
        require(len(windows) == 160 and windows == metadata["validation_windows"],
                "Fixed validation windows changed")
        require(hashlib.sha256(json.dumps(windows, sort_keys=True).encode()).hexdigest()
                == validation_digest, "Validation-window fingerprint changed")
        require(self.read(protocol / "statistics.json") == metadata["statistics"],
                "Normalization statistics changed")
        require(metadata["split_sha256"] == fingerprints[str(protocol / "split.json")],
                "Split identity mismatch")
        for source, expected in fingerprints.items():
            path = Path(source)
            if path.suffix in {".py", ".txt"} or path.name == "sources.lock.json":
                saved = self.record(run / "source_snapshot" / path)
                require(self.files[str(saved)] == expected, f"Source snapshot changed: {source}")
        metrics = self.read(run / "metrics.jsonl", lines=True)
        updates = [row for row in metrics if "loss" in row]
        validation = [row for row in metrics if row.get("event") == "validation"]
        require([row["step"] for row in updates] == list(range(1, 15001)),
                "Training updates are not exactly 1 through 15000")
        require([row["step"] for row in validation] == list(range(250, 15001, 250)),
                "Epoch validation sequence is incomplete or duplicated")
        require(all(row["epoch"] == (row["step"]-1)//250+1 for row in updates),
                "Logged epoch does not match the update number")
        require(all(math.isfinite(row[key]) for row in updates for key in
                    ["loss", "prediction", "flow", "subspace", "region", "grad_norm", "lr"]),
                "A logged training value is nonfinite")
        require(all(row["windows"] == 160 and math.isfinite(row["flow"]) for row in validation),
                "Invalid fixed validation result")
        best = min(validation, key=lambda row: row["flow"])
        checkpoint_rows = {}
        for name, step in [("last", 15000), ("best", best["step"])]:
            path = self.record(run / f"{name}.pt")
            state = torch.load(path, map_location="cpu", weights_only=True)
            require(state["step"] == step, f"{name} checkpoint step differs from logs")
            for key in ["config", "model_config", "statistics", "input_fingerprints", "split_sha256"]:
                require(state[key] == metadata[key], f"{name} checkpoint {key} differs")
            close(state["best_validation_flow"], best["flow"], f"{name} checkpoint selection differs")
            require(finite_tensors(state), f"Nonfinite {name} checkpoint tensors or optimizer state")
            checkpoint_rows[name] = dict(step=step, sha256=self.files[str(path)])
            del state
        return dict(updates=len(updates), validation_epochs=len(validation),
                    validation_windows=160, best_validation=best, checkpoints=checkpoint_rows,
                    split_sha256=metadata["split_sha256"], all_checks_passed=True)

    def main_evaluation(self, directory, training):
        protocol = self.read(directory / "protocol.json")
        summary = self.read(directory / "summary.json")
        rows = self.read(directory / "trials.jsonl", lines=True)
        selected = training["checkpoints"]["best"]
        require(protocol["checkpoint_sha256"] == selected["sha256"]
                and protocol["checkpoint_step"] == selected["step"], "Main evaluation used a different checkpoint")
        require(sorted(protocol["suites"]) == sorted(SUITES)
                and sorted(protocol["task_ids"]) == list(range(10))
                and protocol["seeds"] == [0, 100000] and protocol["starts"] == 50
                and protocol["max_steps"] == 600 and protocol["warmup_steps"] == 10
                and protocol["parallel_envs"] == 8 and protocol["image_convention"] == "opengl"
                and protocol["seed_rule"] == "base_seed + task_id * 1000 + start_id",
                "Main evaluation protocol differs")
        self.implementation(protocol, "scripts/evaluate_parallel.py")
        expected = {f"{suite}/{task}/{seed}/{start}" for suite in SUITES for task in range(10)
                    for seed in [0, 100000] for start in range(50)}
        successes = check_trials(rows, expected, 600, lambda row: row["id"])
        for row in rows:
            require(row["id"] == f"{row['suite']}/{row['task_id']}/{row['base_seed']}/{row['start_id']}",
                    "Trial identity does not match its fields")
            require(math.isfinite(row["seconds"]) and row["seconds"] > 0, "Invalid trial duration")
        require(summary["trials"] == summary["requested_trials"] == 4000
                and summary["successes"] == successes and summary["paper_protocol_complete"]
                and summary["requested_protocol_complete"], "Main summary differs from raw trials")
        close(summary["success_rate"], successes/4000, "Main success rate differs")
        suites = {suite: dict(trials=sum(row["suite"] == suite for row in rows),
                              successes=sum(row["success"] for row in rows if row["suite"] == suite))
                  for suite in SUITES}
        require(summary["suites"] == suites, "Suite summaries differ from raw trials")
        return dict(trials=4000, successes=successes, success_rate=successes/4000,
                    suites=suites, all_checks_passed=True)

    def paired_evaluation(self, directory, training):
        protocol = self.read(directory / "protocol.json")
        summary = self.read(directory / "summary.json")
        rows = self.read(directory / "trials.jsonl", lines=True)
        selected = training["checkpoints"]["best"]
        require(protocol["checkpoint_sha256"] == selected["sha256"]
                and protocol["checkpoint_step"] == selected["step"], "Paired evaluation used a different checkpoint")
        require(protocol["starts"] == 5 and protocol["max_steps"] == 500
                and protocol["warmup_steps"] == 10 and protocol["seed"] == 0
                and protocol["excluded_from_main_4000_trials"], "Paired protocol differs")
        self.implementation(protocol, "scripts/evaluate_goal_switch.py", ["scripts/annotate_regions.py"])
        expected = {(start, goal) for start in range(5) for goal in ["plate", "stove"]}
        successes = check_trials(rows, expected, 500, lambda row: (row["start_id"], row["destination"]))
        action_distances = []
        require(len(summary["pairs"]) == 5 and {row["start_id"] for row in summary["pairs"]} == set(range(5)),
                "Invalid pair summary identities")
        for start in range(5):
            pair = [next(row for row in rows if (row["start_id"], row["destination"]) == (start, goal))
                    for goal in ["plate", "stove"]]
            require(pair[0]["initial_observation_sha256"] == pair[1]["initial_observation_sha256"]
                    and all(row["seed"] == start for row in pair), "Unmatched paired history or noise seed")
            arrays = []
            for row in pair:
                path = self.record(directory / f"start_{start}_{row['destination']}.npz")
                with np.load(path, allow_pickle=False) as saved:
                    data = {key: saved[key] for key in saved.files}
                require(all(np.isfinite(value).all() for value in data.values()), "Nonfinite paired arrays")
                attention, mask = data["attention"], data["requested_region"]
                require(attention.shape == (2, 2, 576) and mask.shape == (2, 576), "Invalid paired attention shape")
                require((attention >= 0).all() and np.allclose(attention.sum((1, 2)), 1, atol=.01),
                        "Invalid cross-view attention distribution")
                close(row["initial_goal_attention_mass"], float((attention[1]*mask).sum()),
                      "Saved goal attention mass differs")
                require(row["requested_region_patches"] == int(mask.sum()), "Saved region size differs")
                arrays.append(data)
            left, right = arrays
            for key in ["images", "physical_history", "world_prediction"]:
                require(np.array_equal(left[key], right[key]), f"Paired {key} differs")
            distance = float(np.linalg.norm(left["first_normalized_actions"]-right["first_normalized_actions"]))
            action_distances.append(distance)
            pair_summary = next(row for row in summary["pairs"] if row["start_id"] == start)
            close(pair_summary["action_sequence_l2"], distance, "Pair action difference disagrees")
            require(pair_summary["physical_max_abs"] == pair_summary["world_prediction_max_abs"] == 0,
                    "Paired invariance summary differs")
        require(summary["trials"] == 10 and summary["successes"] == successes
                and summary["full_paired_protocol"] and summary["excluded_from_main_4000_trials"],
                "Paired summary differs from raw trials")
        close(summary["mean_action_sequence_l2"], float(np.mean(action_distances)), "Mean action difference disagrees")
        for goal in ["plate", "stove"]:
            close(summary["mean_goal_attention_mass"][goal],
                  float(np.mean([row["initial_goal_attention_mass"] for row in rows if row["destination"] == goal])),
                  "Mean attention mass disagrees")
        return dict(trials=10, successes=successes, all_checks_passed=True)

    def representation(self, directory, training):
        summary = self.read(directory / "summary.json")
        require(finite_tensors(summary), "Nonfinite representation summary")
        selected = training["checkpoints"]["best"]
        require(summary["checkpoint_sha256"] == selected["sha256"]
                and summary["checkpoint_step"] == selected["step"]
                and summary["split_sha256"] == training["split_sha256"], "Representation diagnostic identity differs")
        require(summary["validation_windows"] == 160 and summary["visual_before_proprioception"]
                and summary["task_noise_time_invariance_max_abs"] == 0, "Representation diagnostic is incomplete")
        with np.load(self.record(directory / "latents.npz"), allow_pickle=False) as saved:
            visual, valid = saved["visual"], saved["valid"]
            prediction, shuffled = saved["prediction"], saved["shuffled_controls_prediction"]
        require(visual.shape == (160, 3, 2, 192) and valid.shape == (160, 3, 2)
                and prediction.shape == shuffled.shape == (160, 2, 192), "Invalid representation array shape")
        require(valid.dtype == np.bool_ and all(np.isfinite(x).all() for x in [visual, prediction, shuffled]),
                "Invalid representation array values")
        for time, time_name in enumerate(["previous", "current", "future"]):
            for camera, name in enumerate(["external", "wrist"]):
                values = visual[:, time, camera][valid[:, time, camera]].astype(np.float64)
                group = summary["groups"][f"{time_name}/{name}"]
                require(group["samples"] == len(values) and group["dimensions"] == 192,
                        "Representation group sample count differs")
                require(len(group["subspaces"]) == 8, "Missing representation subspaces")
                for item, dimensions in [(group, 192), *[(part, 24) for part in group["subspaces"]]]:
                    rank_limit = min(len(values)-1, dimensions)
                    require(item["samples"] == len(values) and item["dimensions"] == dimensions
                            and item["sample_rank_limit"] == rank_limit
                            and 0 <= item["effective_rank"] <= rank_limit+1e-6
                            and 0 <= item["participation_rank"] <= rank_limit+1e-6,
                            "Invalid representation rank or subspace sample count")
                close(group["mean_dimension_std"], float(values.std(0, ddof=1).mean()),
                      "Representation variance disagrees")
        for camera, name in enumerate(["external", "wrist"]):
            mask = valid[:, -1, camera]
            target = visual[:, -1, camera][mask]
            errors = summary["prediction_errors"][name]
            require(errors["samples"] == int(mask.sum()), "Prediction diagnostic sample count differs")
            for key, reference in [("model_mse", prediction[:, camera][mask]),
                                   ("shuffled_controls_mse", shuffled[:, camera][mask]),
                                   ("persistence_mse", visual[:, 1, camera][mask]),
                                   ("validation_mean_constant_mse", target.mean(0))]:
                close(errors[key], float(np.mean((reference-target)**2)), f"Prediction error {key} disagrees")
        require(all(math.isfinite(value) and value >= 0 for value in summary["grouped_sigreg"].values()),
                "Invalid diagnostic SIGReg values")
        return dict(validation_windows=160, all_checks_passed=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="outputs/runs/libero_independent_v1")
    parser.add_argument("--eval", default="outputs/eval/libero_independent_v1")
    parser.add_argument("--config", default="configs/libero_independent_regions.yaml")
    parser.add_argument("--stage", choices=["training", "all"], default="all")
    parser.add_argument("--out", default="outputs/artifacts/completion_audit.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    audit = Audit()
    audit.record(Path(__file__))
    result = dict(checked_utc=datetime.now(timezone.utc).isoformat(), scope=args.stage, passed=False)
    try:
        result["training"] = audit.training(Path(args.run), Path(args.config))
        if args.stage == "all":
            directory = Path(args.eval)
            result["main_evaluation"] = audit.main_evaluation(directory, result["training"])
            result["paired_evaluation"] = audit.paired_evaluation(directory.with_name(directory.name + "_goal_switch"), result["training"])
            result["representation"] = audit.representation(directory.with_name(directory.name + "_representation"), result["training"])
        result["passed"] = True
    except (ValueError, KeyError, OSError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["files_sha256"] = audit.files
    json_write(Path(args.out), result)
    print(json.dumps({key: value for key, value in result.items() if key != "files_sha256"}))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
