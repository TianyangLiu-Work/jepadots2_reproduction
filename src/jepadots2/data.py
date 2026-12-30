"""Original LIBERO HDF5 windows with trajectory-level splits and train-only statistics."""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
PROPRIO_KEYS = ("joint_states", "gripper_states", "ee_pos", "ee_ori")
IMAGE_KEYS = ("agentview_rgb", "eye_in_hand_rgb")


def make_manifest(root, destination, seed=3072, suites=SUITES):
    root = Path(root).resolve()
    rng = np.random.default_rng(seed)
    tasks = []
    for suite in suites:
        files = sorted((root / suite).glob("*.hdf5"))
        if len(files) != 10:
            raise ValueError(f"{suite}: expected 10 complete task files, found {len(files)}")
        for path in files:
            with h5py.File(path, "r") as f:
                demos = sorted(f["data"], key=lambda x: int(x.split("_")[-1]))
                if len(demos) != 50:
                    raise ValueError(f"{path}: expected 50 demonstrations")
                order = rng.permutation(50)
                info = json.loads(f["data"].attrs["problem_info"])
                tasks.append(dict(suite=suite, file=str(path.relative_to(root)),
                                  instruction=info["language_instruction"],
                                  train=[demos[i] for i in order[:45]], val=[demos[i] for i in order[45:]],
                                  lengths={d: len(f["data"][d]["actions"]) for d in demos},
                                  image_convention=str(f["data"].attrs.get("macros_image_convention", "unspecified"))))
    manifest = dict(seed=seed, data_root=str(root), tasks=tasks,
                    split_rule="seeded per-task permutation, 45 train / 5 val; independently chosen")
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    Path(destination).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def compute_statistics(manifest, destination):
    action_chunks, states = [], []
    for task in manifest["tasks"]:
        with h5py.File(Path(manifest["data_root"]) / task["file"], "r") as f:
            for demo in task["train"]:
                group = f["data"][demo]
                action_chunks.append(group["actions"][:].astype(np.float64))
                states.append(np.concatenate([group["obs"][key][:] for key in PROPRIO_KEYS], -1).astype(np.float64))
    actions, proprio = np.concatenate(action_chunks), np.concatenate(states)
    result = dict(action_mean=actions.mean(0).tolist(), action_std=actions.std(0).clip(1e-6).tolist(),
                  proprio_mean=proprio.mean(0).tolist(), proprio_std=proprio.std(0).clip(1e-6).tolist(),
                  fit_split="train", fit_timesteps=len(actions),
                  rule="z-score per dimension over training timesteps; raw temporal spacing preserved")
    Path(destination).write_text(json.dumps(result, indent=2) + "\n")
    return result


class LiberoWindows(Dataset):
    def __init__(self, manifest, statistics, split="train", samples=16000, seed=3072,
                 fixed=None, region_file=None):
        self.manifest, self.statistics, self.split = manifest, statistics, split
        self.samples, self.seed, self.epoch = samples, seed, 0
        self.fixed = fixed
        self.handles = OrderedDict()
        self.region_file = region_file
        self.region_handle = None
        for task in manifest["tasks"]:
            if set(task["train"]) & set(task["val"]):
                raise ValueError("Training and validation demonstrations overlap")
        for window in fixed or []:
            task = manifest["tasks"][window["task"]]
            if window["demo"] not in task[split]:
                raise ValueError(f"Fixed {split} window belongs to another demonstration split")
            if not 0 <= window["time"] < task["lengths"][window["demo"]]:
                raise ValueError("Fixed window lies outside its demonstration")

    def __len__(self):
        return len(self.fixed) if self.fixed is not None else self.samples

    def set_epoch(self, epoch):
        self.epoch = epoch

    def window_id(self, index):
        if self.fixed is not None:
            return self.fixed[index]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        # Cycle tasks evenly, independently sample demonstration and time within each.
        task_id = index % len(self.manifest["tasks"])
        task = self.manifest["tasks"][task_id]
        demo = task[self.split][int(rng.integers(len(task[self.split])))]
        time = int(rng.integers(task["lengths"][demo]))
        return dict(task=task_id, demo=demo, time=time)

    def _file(self, relative_path):
        if relative_path not in self.handles:
            self.handles[relative_path] = h5py.File(Path(self.manifest["data_root"]) / relative_path, "r")
        self.handles.move_to_end(relative_path)
        while len(self.handles) > 8:
            self.handles.popitem(last=False)[1].close()
        return self.handles[relative_path]

    def __getitem__(self, index):
        window = self.window_id(index)
        task = self.manifest["tasks"][window["task"]]
        group = self._file(task["file"])["data"][window["demo"]]
        t, length = window["time"], len(group["actions"])
        times = [max(t - 1, 0), t, min(t + 2, length - 1)]
        images = np.stack([np.stack([group["obs"][key][i] for key in IMAGE_KEYS]) for i in times])
        proprio = np.stack([np.concatenate([group["obs"][key][i] for key in PROPRIO_KEYS]) for i in times[:2]])
        action_ids = np.minimum(np.arange(t, t + 8), length - 1)
        # h5py fancy indexing disallows repeated padded indices.
        actions = np.stack([group["actions"][int(i)] for i in action_ids])
        stats = self.statistics
        actions = (actions - np.asarray(stats["action_mean"])) / np.asarray(stats["action_std"])
        proprio = (proprio - np.asarray(stats["proprio_mean"])) / np.asarray(stats["proprio_std"])
        regions = np.zeros((2, 2, 576), dtype=bool)
        verified = np.zeros((2, 2), dtype=bool)
        if self.region_file:
            if self.region_handle is None:
                self.region_handle = h5py.File(self.region_file, "r")
            key = f"{task['file']}/{window['demo']}/{t}"
            if key in self.region_handle:
                annotation = self.region_handle[key]
                regions = annotation["regions"][:].astype(bool)
                verified = annotation["verified_views"][:].astype(bool)
        return dict(images=torch.from_numpy(images.transpose(0, 1, 4, 2, 3).copy()),
                    proprio=torch.tensor(proprio, dtype=torch.float32),
                    actions=torch.tensor(actions, dtype=torch.float32),
                    history_valid=torch.tensor([[t > 0] * 2, [True] * 2]),
                    future_valid=torch.tensor([t + 2 < length] * 2),
                    action_valid=torch.from_numpy(np.arange(t, t + 8) < length),
                    instruction=task["instruction"], regions=torch.from_numpy(regions),
                    verified_views=torch.from_numpy(verified),
                    window=f"{task['file']}:{window['demo']}:{t}")

    def close(self):
        for handle in self.handles.values():
            handle.close()
        self.handles.clear()
        if self.region_handle is not None:
            self.region_handle.close()
            self.region_handle = None


def manifest_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
