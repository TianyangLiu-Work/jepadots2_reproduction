import json

import h5py
import numpy as np
import pytest
import torch

from jepadots2.data import LiberoWindows, compute_statistics


def fixture_manifest(tmp_path):
    path = tmp_path / "task.hdf5"
    with h5py.File(path, "w") as f:
        for i in range(2):
            demo = f.create_group(f"data/demo_{i}")
            demo.create_dataset("actions", data=np.full((10, 7), 100*i, dtype=np.float32))
            for key, width in [("joint_states",7),("gripper_states",2),("ee_pos",3),("ee_ori",3)]:
                demo.create_dataset("obs/"+key, data=np.full((10,width),100*i,dtype=np.float32))
            for key in ["agentview_rgb","eye_in_hand_rgb"]:
                demo.create_dataset("obs/"+key, data=np.broadcast_to(np.arange(10)[:,None,None,None],(10,4,4,3)).astype(np.uint8))
    return {"data_root":str(tmp_path), "tasks":[{"file":"task.hdf5","instruction":"move bowl",
             "train":["demo_0"],"val":["demo_1"],"lengths":{"demo_0":10,"demo_1":10}}]}


def test_statistics_only_fit_training_trajectories(tmp_path):
    manifest = fixture_manifest(tmp_path)
    stats = compute_statistics(manifest,tmp_path / "stats.json")
    assert stats["action_mean"] == [0]*7
    assert stats["proprio_mean"] == [0]*15
    assert stats["fit_timesteps"] == 10


def test_no_future_or_action_padding_counts_as_valid(tmp_path):
    manifest = fixture_manifest(tmp_path)
    stats = compute_statistics(manifest,tmp_path / "stats.json")
    data = LiberoWindows(manifest,stats,fixed=[dict(task=0,demo="demo_0",time=9),
                                            dict(task=0,demo="demo_0",time=0)])
    tail, first = data[0],data[1]
    assert not tail["future_valid"].any()
    assert tail["action_valid"].sum() == 1
    assert not first["history_valid"][0].any()
    assert first["history_valid"][1].all()
    assert torch.all(first["images"][2] == 2)
    data.close()


def test_resume_window_draws_are_independent_of_worker_order(tmp_path):
    manifest = fixture_manifest(tmp_path)
    stats = compute_statistics(manifest,tmp_path / "stats.json")
    data = LiberoWindows(manifest,stats,seed=3072)
    data.set_epoch(7)
    expected = [data.window_id(i) for i in range(20)]
    resumed = LiberoWindows(manifest,stats,seed=3072)
    resumed.set_epoch(7)
    assert [resumed.window_id(i) for i in [9,1,17]] == [expected[i] for i in [9,1,17]]
    manifest["tasks"][0]["val"] = ["demo_0"]
    with pytest.raises(ValueError,match="overlap"):
        LiberoWindows(manifest,stats)


def test_fixed_validation_windows_cannot_use_training_demonstrations(tmp_path):
    manifest = fixture_manifest(tmp_path)
    stats = compute_statistics(manifest, tmp_path / "stats.json")
    with pytest.raises(ValueError, match="another demonstration split"):
        LiberoWindows(manifest, stats, split="val",
                      fixed=[dict(task=0, demo="demo_0", time=3)])
