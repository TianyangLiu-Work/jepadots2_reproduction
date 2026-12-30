"""Audit annotation membership, verification gates, and visible examples."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from jepadots2.data import IMAGE_KEYS, manifest_digest
from jepadots2.runtime import json_write


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--regions", default="data/regions_independent.hdf5")
    p.add_argument("--split", default="data/protocol/split.json")
    p.add_argument("--out", default="outputs/artifacts/region_audit")
    args = p.parse_args()
    split = json.loads(Path(args.split).read_text())
    records = json.loads(Path(args.regions).with_suffix(".json").read_text())["records"]
    tasks = {task["file"]: task for task in split["tasks"]}
    counts, examples = {}, []
    roles, verified_count = 0, 0
    selected_files = [t["file"] for t in split["tasks"] if t["suite"] == "libero_spatial"][:1]
    selected_files += [t["file"] for t in split["tasks"] if t["suite"] == "libero_object"][:2]
    with h5py.File(args.regions, "r") as labels:
        assert labels.attrs["split_sha256"] == manifest_digest(args.split)
        assert len({r["window"] for r in records}) == len(records)
        for row in records:
            file, demo, time = row["window"].rsplit("/", 2)
            task = tasks[file]
            assert demo in task["train"] and demo not in task["val"]
            assert 0 <= int(time) < task["lengths"][demo] - 2
            group = labels[row["window"]]
            masks, verified = group["regions"][:].astype(bool), group["verified_views"][:].astype(bool)
            assert masks.shape == (2, 2, 576) and verified.shape == (2, 2)
            geometry_ok = max(group.attrs["post_action_joint_error"], group.attrs["render_ee_position_error"]) <= labels.attrs["max_pose_error"]
            expected_views = (np.array(group.attrs["rgb_mae"]) <= labels.attrs["max_view_mae"]) & geometry_ok
            assert np.array_equal(verified, np.broadcast_to(expected_views, (2, 2)))
            assert not (masks & ~verified[..., None]).any()
            count = int(masks.any((1, 2)).sum())
            assert count == row["supervised_roles"]
            roles += count
            verified_count += int(verified[0].sum())
            item = counts.setdefault(file, dict(instants=0, supervised_roles=0, verified_views=0, demonstrations=set()))
            item["instants"] += 1
            item["supervised_roles"] += count
            item["verified_views"] += int(verified[0].sum())
            item["demonstrations"].add(demo)
        assert roles == labels.attrs["supervised_roles"] and len(records) == labels.attrs["instants"]
        for file in selected_files:
            candidates = [r for r in records if r["window"].startswith(file + "/" + tasks[file]["train"][0] + "/")]
            row = candidates[len(candidates)//2]
            _, demo, time = row["window"].rsplit("/", 2)
            with h5py.File(Path(split["data_root"]) / file, "r") as source:
                images = np.stack([source[f"data/{demo}/obs/{key}"][int(time)] for key in IMAGE_KEYS])
            examples.append(dict(window=row["window"], images=images,
                                 masks=labels[row["window"]]["regions"][:],
                                 role_objects=json.loads(labels[row["window"]].attrs["role_objects"])))
    for item in counts.values():
        item["demonstrations"] = sorted(item["demonstrations"])
    summary = dict(checked_instants=len(records), supervised_roles=roles, verified_views=verified_count,
                   training_only=True, verification_gates_consistent=True,
                   labels_sha256=manifest_digest(args.regions), split_sha256=manifest_digest(args.split),
                   tasks=counts, plotted_windows=[item["window"] for item in examples])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json_write(out.with_suffix(".json"), summary)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(len(examples), 2, figsize=(9, 4.5*len(examples)), constrained_layout=True)
    centers = np.arange(24) + .5
    for row, item in enumerate(examples):
        for view, camera in enumerate(["External camera", "Wrist camera"]):
            ax = axes[row, view]
            ax.imshow(item["images"][view][::-1], extent=(0, 24, 24, 0))
            for role, color in enumerate(["#ff4747", "#38baff"]):
                mask = item["masks"][role, view].reshape(24, 24)[::-1].astype(float)
                if mask.any() and not mask.all():
                    ax.contour(centers, centers, mask, levels=[.5], colors=[color], linewidths=1.5)
            ax.set_title(camera + "\n" + " / ".join(item["role_objects"]), fontsize=10)
            ax.set(xticks=[], yticks=[], xlim=(0, 24), ylim=(24, 0))
    fig.legend([Line2D([0], [0], color="#ff4747"), Line2D([0], [0], color="#38baff")],
               ["Object patches", "Destination patches"], loc="outside lower center", ncols=2)
    fig.suptitle("Independent training-region labels on recorded LIBERO images", fontsize=13)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k not in {"tasks", "plotted_windows"}}))


if __name__ == "__main__":
    main()
