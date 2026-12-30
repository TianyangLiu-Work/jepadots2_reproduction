"""Measure learned visual variation and two-step prediction on fixed held-out windows."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from jepadots2.data import LiberoWindows, manifest_digest
from jepadots2.policy import Policy
from jepadots2.runtime import json_write, move_batch


def distribution_statistics(vectors):
    x = vectors.double()
    centered = x - x.mean(0)
    covariance = centered.T @ centered / max(len(x)-1, 1)
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
    trace = eigenvalues.sum()
    if float(trace) <= 1e-20:
        effective_rank = participation_rank = 0.0
    else:
        probabilities = eigenvalues / trace
        effective_rank = float(torch.exp(-(probabilities * probabilities.clamp_min(1e-30).log()).sum()))
        participation_rank = float(trace.square() / eigenvalues.square().sum())
    return dict(samples=len(x), dimensions=x.shape[-1], mean_norm=float(x.mean(0).norm()),
                mean_dimension_std=float(centered.square().sum(0).div(max(len(x)-1, 1)).sqrt().mean()),
                covariance_trace=float(trace), effective_rank=effective_rank,
                participation_rank=participation_rank,
                sample_rank_limit=min(len(x)-1, x.shape[-1]))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--protocol", default="data/protocol")
    p.add_argument("--out", default="outputs/eval/libero_independent_v1_representation")
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    torch.set_num_threads(4)
    policy = Policy(args.checkpoint)
    protocol = Path(args.protocol)
    manifest = json.loads((protocol / "split.json").read_text())
    windows = json.loads((protocol / "validation_windows.json").read_text())
    data = LiberoWindows(manifest, policy.stats, split="val", fixed=windows)
    loader = DataLoader(data, batch_size=args.batch_size, num_workers=0, shuffle=False)
    visual_rows, valid_rows, predictions, shuffled_predictions = [], [], [], []
    invariance_max = 0.0
    generator = torch.Generator(device=policy.device).manual_seed(3072 + 71)
    for batch in loader:
        batch = move_batch(batch, policy.device)
        features = policy.vision(batch["images"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            words, word_valid = policy.language(features[:, 1], batch["instruction"])
            history, task, _, visual, grid = policy.model.encode_context(features, batch["proprio"], words, word_valid)
            target = policy.model.physical.visual_latents(grid[:, -1])
            controls = batch["actions"][:, :2]
            noisy = controls.new_zeros(len(controls), 8, 7)
            flow_time = controls.new_zeros(len(controls))
            history_valid = batch["history_valid"].flatten(1, 2)
            prediction, _ = policy.model.joint(history, task, controls, noisy, flow_time, history_valid)
            order = torch.randperm(len(controls), device=policy.device, generator=generator)
            shuffled, _ = policy.model.joint(history, task, controls[order], noisy, flow_time, history_valid)
            changed_task, _ = policy.model.joint(history, task.flip(0), controls,
                                                 noisy + 3, flow_time + .75, history_valid)
        invariance_max = max(invariance_max, float((prediction - changed_task).abs().max()))
        visual_rows.append(torch.cat([visual, target[:, None]], 1).float().cpu())
        valid_rows.append(torch.cat([batch["history_valid"], batch["future_valid"][:, None]], 1).cpu())
        predictions.append(prediction.float().cpu())
        shuffled_predictions.append(shuffled.float().cpu())
    data.close()
    visual, valid = torch.cat(visual_rows), torch.cat(valid_rows)
    prediction, shuffled = torch.cat(predictions), torch.cat(shuffled_predictions)
    groups = {}
    for time_index, time_name in enumerate(["previous", "current", "future"]):
        for camera, camera_name in enumerate(["external", "wrist"]):
            vectors = visual[:, time_index, camera][valid[:, time_index, camera]]
            row = distribution_statistics(vectors)
            row["subspaces"] = [distribution_statistics(vectors @ basis.float().cpu())
                                for basis in policy.model.regularizer.bases]
            groups[f"{time_name}/{camera_name}"] = row
    prediction_errors = {}
    for camera, camera_name in enumerate(["external", "wrist"]):
        mask = valid[:, -1, camera]
        target = visual[:, -1, camera][mask]
        pred = prediction[:, camera][mask]
        persist = visual[:, 1, camera][mask]
        constant_error = float((target - target.mean(0)).square().mean())
        error = float((pred - target).square().mean())
        prediction_errors[camera_name] = dict(samples=int(mask.sum()), model_mse=error,
                                             persistence_mse=float((persist-target).square().mean()),
                                             shuffled_controls_mse=float((shuffled[:, camera][mask]-target).square().mean()),
                                             validation_mean_constant_mse=constant_error,
                                             mse_over_constant=error / constant_error if constant_error > 1e-20 else None)
    # N=160 diagnostic statistics are not directly compared to N=64 training losses.
    z, mask = visual.to(policy.device), valid.to(policy.device)
    normal = torch.randn(z.shape, device=policy.device, generator=generator)
    sigreg = {}
    for name, values in [("observed", z), ("standard_gaussian_reference", normal),
                         ("constant_zero_reference", torch.zeros_like(z))]:
        common = torch.Generator(device=policy.device).manual_seed(3072 + 73)
        sigreg[name] = float(policy.model.regularizer(values, mask, generator=common))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(checkpoint_sha256=manifest_digest(args.checkpoint), checkpoint_step=policy.checkpoint_step,
                   validation_windows=len(windows), split_sha256=manifest_digest(protocol / "split.json"),
                   visual_before_proprioception=True, groups=groups, prediction_errors=prediction_errors,
                   task_noise_time_invariance_max_abs=invariance_max, grouped_sigreg=sigreg,
                   notes=["Same held-out windows used for checkpoint selection; diagnostic only.",
                          "SIGReg uses all valid held-out examples per camera/time, not training minibatches.",
                          "The constant reference is the validation-set mean, an optimistic diagnostic reference.",
                          "Shuffled controls can include unchanged entries; this is not an independent causal intervention."])
    json_write(out / "summary.json", summary)
    np.savez_compressed(out / "latents.npz", visual=visual.numpy(), valid=valid.numpy(),
                        prediction=prediction.numpy(), shuffled_controls_prediction=shuffled.numpy())
    print(json.dumps({k:v for k,v in summary.items() if k not in {"groups", "notes"}}), flush=True)
    if invariance_max != 0:
        raise AssertionError("Task, noisy action, or flow time changed the world prediction")


if __name__ == "__main__":
    main()
