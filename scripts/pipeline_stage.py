"""Gate closed-loop evaluation on completion of the full training schedule."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["evaluate", "goal-switch"])
    p.add_argument("--run", default="outputs/runs/libero_independent_v1")
    p.add_argument("--eval", default="outputs/eval/libero_independent_v1")
    args = p.parse_args()
    run = Path(args.run)
    completion = json.loads((run / "completion.json").read_text())
    if completion["step"] != 15000 or not completion["complete_training_schedule"]:
        raise RuntimeError("Main evaluation requires all 15,000 training updates")
    checkpoint = run / "best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError("No validation-selected checkpoint")
    if args.stage == "evaluate":
        script, out = "scripts/evaluate_parallel.py", Path(args.eval)
        summary_path = out / "summary.json"
        if summary_path.exists() and json.loads(summary_path.read_text())["paper_protocol_complete"]:
            print("All 4,000 main trials are already complete.", flush=True)
            return
    else:
        script, out = "scripts/evaluate_goal_switch.py", Path(args.eval).with_name(Path(args.eval).name + "_goal_switch")
    os.execv(sys.executable, [sys.executable, script, "--checkpoint", str(checkpoint), "--out", str(out)])


if __name__ == "__main__":
    main()
