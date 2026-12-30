import argparse
import json
from pathlib import Path

from jepadots2.data import SUITES, LiberoWindows, compute_statistics, make_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/libero")
    parser.add_argument("--out", default="data/protocol")
    parser.add_argument("--seed", type=int, default=3072)
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = make_manifest(args.root, out / "split.json", args.seed, args.suites)
    stats = compute_statistics(manifest, out / "statistics.json")
    val = LiberoWindows(manifest, stats, split="val", samples=160, seed=args.seed + 1)
    windows = [val.window_id(i) for i in range(160)]
    (out / "validation_windows.json").write_text(json.dumps(windows, indent=2) + "\n")
    print(json.dumps({"tasks": len(manifest["tasks"]), "train_demos": 45*len(manifest["tasks"]),
                      "val_demos": 5*len(manifest["tasks"]), "validation_windows": len(windows),
                      "statistics_fit_timesteps": stats["fit_timesteps"]}))


if __name__ == "__main__":
    main()
