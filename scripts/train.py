"""Train the independent Dots 2 implementation with auditable splits and checkpoints."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import signal
import shutil
import time

import torch
import h5py
from torch.utils.data import DataLoader, Subset
import yaml

from jepadots2.config import ModelConfig
from jepadots2.data import LiberoWindows, manifest_digest
from jepadots2.model import Dots2Controller
from jepadots2.perception import FrozenVision, VisualLanguage
from jepadots2.runtime import atomic_torch_save, json_write, load_language_state, move_batch, seed_everything, trainable_language_state


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/libero.yaml")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--resume")
    p.add_argument("--allow-missing-regions", action="store_true")
    p.add_argument("--validation-windows", type=int, default=160)
    p.add_argument("--device", default="cuda")
    return p


def main():
    args = parser().parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    if args.batch_size:
        config["batch_size"] = args.batch_size
    if not config.get("regions") and not args.allow_missing_regions:
        raise ValueError("Original region labels are unavailable. Use --allow-missing-regions for an explicitly labeled ablation.")
    out = Path(args.out)
    if (out / "metrics.jsonl").exists() and not args.resume:
        raise ValueError("Output already contains a run; choose a new directory or --resume")
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(config["seed"])
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: submit through the Slurm launcher")
    protocol = Path(config["protocol"])
    manifest = json.loads((protocol / "split.json").read_text())
    stats = json.loads((protocol / "statistics.json").read_text())
    fixed_val = json.loads((protocol / "validation_windows.json").read_text())[:args.validation_windows]
    if args.validation_windows <= 0 or not fixed_val:
        raise ValueError("Checkpoint selection requires nonempty fixed validation windows")
    fingerprints = {str(path): manifest_digest(path) for path in [
        protocol / "split.json", protocol / "statistics.json",
        Path("references/sources.lock.json"), Path("requirements.lock.txt"),
        Path("scripts/train.py"), *sorted(Path("src/jepadots2").glob("*.py"))]
        if Path(path).name != "policy.py"}
    fingerprints["selected_validation_windows"] = hashlib.sha256(
        json.dumps(fixed_val, sort_keys=True).encode()).hexdigest()
    if config.get("regions"):
        with h5py.File(config["regions"], "r") as labels:
            if labels.attrs["split_sha256"] != manifest_digest(protocol / "split.json"):
                raise ValueError("Region annotations were generated for a different split")
            if labels.attrs["supervised_roles"] <= 0:
                raise ValueError("Region annotations contain no verified visible roles")
        fingerprints[config["regions"]] = manifest_digest(config["regions"])
    cfg = ModelConfig(**config.get("model", {}))
    data = LiberoWindows(manifest, stats, samples=config["updates_per_epoch"] * config["batch_size"],
                          seed=config["seed"], region_file=config.get("regions"))
    validation = LiberoWindows(manifest, stats, split="val", fixed=fixed_val,
                                region_file=config.get("regions"))
    vision = FrozenVision(config["vision_checkpoint"], config["vision_source"],
                          config["vision_chunk_size"]).to(device)
    language = VisualLanguage(config["base_vlm"], config["qwen"],
                              gradient_checkpointing=config["gradient_checkpointing"]).to(device)
    model = Dots2Controller(cfg).to(device)
    params = list(model.parameters()) + [p for p in language.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": model.parameters(), "lr": config["learning_rate"], "base_lr": config["learning_rate"]},
        {"params": [p for p in language.parameters() if p.requires_grad],
         "lr": config["lora_learning_rate"], "base_lr": config["lora_learning_rate"]}],
        weight_decay=config["weight_decay"])
    train_gen = torch.Generator(device=device).manual_seed(config["seed"] + 11)
    step, best = 0, float("inf")
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["split_sha256"] != manifest_digest(protocol / "split.json"):
            raise ValueError("Dataset split changed since checkpoint")
        if state["model_config"] != asdict(cfg) or state["config"] != config:
            raise ValueError("Training configuration changed since checkpoint")
        if state.get("input_fingerprints") != fingerprints:
            raise ValueError("Training code, labels, statistics, or validation windows changed since checkpoint")
        model.load_state_dict(state["controller"], strict=True)
        load_language_state(language, state["language"])
        optimizer.load_state_dict(state["optimizer"])
        train_gen.set_state(state["train_generator"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        step, best = state["step"], state["best_validation_flow"]
    counts = model.parameter_counts()
    counts["qwen_lora"] = sum(p.numel() for p in language.parameters() if p.requires_grad)
    counts["trainable_total"] = sum(p.numel() for p in params)
    metadata = dict(config=config, model_config=asdict(cfg), parameter_counts=counts,
                    split_sha256=manifest_digest(protocol / "split.json"),
                    input_fingerprints=fingerprints,
                    statistics=stats, validation_windows=fixed_val,
                    gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                    vision_checkpoint_key=vision.loaded_checkpoint_key,
                    region_status="independent_annotations" if config.get("regions") else "missing_region_supervision_ablation",
                    reproduction_status="independent_implementation_not_exact_author_code")
    json_write(out / "run.json", metadata)
    if not args.resume:
        for source in fingerprints:
            path = Path(source)
            if path.suffix in {".py", ".txt"} or path.name == "sources.lock.json":
                target = out / "source_snapshot" / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        shutil.copy2(args.config, out / "source_snapshot/config.yaml")
    print(json.dumps({"event": "ready", **counts, "gpu": metadata["gpu"]}), flush=True)
    stopped = False

    def stop(signum, frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, stop)
    total_steps = config["epochs"] * config["updates_per_epoch"]
    stop_step = min(args.steps or total_steps, total_steps)
    warmup_steps = config["warmup_epochs"] * config["updates_per_epoch"]

    def save(path):
        atomic_torch_save(dict(controller=model.state_dict(), language=trainable_language_state(language),
                              optimizer=optimizer.state_dict(), model_config=asdict(cfg), config=config,
                              statistics=stats, split_sha256=metadata["split_sha256"], step=step,
                              input_fingerprints=fingerprints,
                              best_validation_flow=best, train_generator=train_gen.get_state(),
                              torch_rng=torch.get_rng_state(),
                              cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None), path)

    def forward(batch, generator):
        batch = move_batch(batch, device)
        batch["features"] = vision(batch.pop("images"))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            batch["words"], batch["word_valid"] = language(batch["features"][:, 1], batch["instruction"])
            return model.training_loss(batch, generator)

    def validate():
        model.eval()
        language.eval()
        generator = torch.Generator(device=device).manual_seed(config["seed"] + 23)
        val_loader = DataLoader(validation, batch_size=config["batch_size"], shuffle=False, num_workers=0)
        total, count = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                _, terms, _ = forward(batch, generator)
                total += float(terms["flow"]) * len(batch["instruction"])
                count += len(batch["instruction"])
        return total / count

    started = time.monotonic()
    with (out / "metrics.jsonl").open("a") as log:
        while step < stop_step and not stopped:
            epoch, within = divmod(step, config["updates_per_epoch"])
            data.set_epoch(epoch)
            selected = Subset(data, range(within * config["batch_size"], len(data)))
            loader = DataLoader(selected, batch_size=config["batch_size"], shuffle=False,
                                num_workers=config["workers"], pin_memory=device.type == "cuda")
            model.train()
            language.train()
            for batch in loader:
                tick = time.monotonic()
                if step < warmup_steps:
                    scale = (step + 1) / warmup_steps
                else:
                    scale = 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / (total_steps - warmup_steps)))
                for group in optimizer.param_groups:
                    group["lr"] = group["base_lr"] * scale
                optimizer.zero_grad(set_to_none=True)
                loss, terms, _ = forward(batch, train_gen)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at update {step}")
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(params, config["gradient_clip"], error_if_nonfinite=True)
                optimizer.step()
                step += 1
                metrics = {"step": step, "epoch": epoch + 1, "loss": float(loss.detach()),
                           **{k: float(v.detach()) if isinstance(v, torch.Tensor) else v for k, v in terms.items()},
                           "grad_norm": float(grad), "seconds": time.monotonic() - tick,
                           "elapsed_seconds": time.monotonic() - started,
                           "gpu_peak_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0,
                           "lr": optimizer.param_groups[0]["lr"]}
                log.write(json.dumps(metrics) + "\n")
                log.flush()
                if step <= 5 or step % 10 == 0:
                    print(json.dumps(metrics), flush=True)
                if step % config["updates_per_epoch"] == 0:
                    value = validate()
                    event = {"event": "validation", "step": step, "flow": value, "windows": len(fixed_val)}
                    print(json.dumps(event), flush=True)
                    log.write(json.dumps(event) + "\n")
                    log.flush()
                    if value < best:
                        best = value
                        save(out / "best.pt")
                    save(out / "last.pt")
                    model.train()
                    language.train()
                if step >= stop_step or stopped:
                    break
        save(out / "last.pt")
    data.close()
    validation.close()
    completion = {"event": "finished", "step": step, "scheduled_steps": total_steps,
                  "complete_training_schedule": step == total_steps, "signal_received": stopped}
    json_write(out / "completion.json", completion)
    print(json.dumps(completion), flush=True)


if __name__ == "__main__":
    main()
