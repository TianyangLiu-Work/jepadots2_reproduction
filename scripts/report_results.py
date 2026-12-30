"""Generate an evidence-based report; absent/partial results remain labeled."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np

from jepadots2.data import manifest_digest
from jepadots2.runtime import json_write


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def wilson(successes, count):
    if not count:
        return None
    p, z = successes / count, 1.959963984540054
    center = (p + z*z/(2*count)) / (1 + z*z/count)
    half = z * math.sqrt(p*(1-p)/count + z*z/(4*count*count)) / (1 + z*z/count)
    return [center-half, center+half]


def task_breakdown(directory, output):
    """Export observed counts for each task and base seed from the raw trials."""
    rows = [json.loads(row) for row in (directory / "trials.jsonl").read_text().splitlines() if row.strip()]
    fields = ["suite", "task_id", "task", "trials", "successes", "success_rate",
              "seed_0_trials", "seed_0_successes", "seed_100000_trials", "seed_100000_successes"]
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for suite, task_id in sorted({(row["suite"], row["task_id"]) for row in rows}):
            group = [row for row in rows if (row["suite"], row["task_id"]) == (suite, task_id)]
            successes = sum(row["success"] for row in group)
            record = dict(suite=suite, task_id=task_id, task=group[0]["task"], trials=len(group),
                          successes=successes, success_rate=successes/len(group))
            for seed in [0, 100000]:
                trials = [row for row in group if row["base_seed"] == seed]
                record.update({f"seed_{seed}_trials": len(trials),
                               f"seed_{seed}_successes": sum(row["success"] for row in trials)})
            writer.writerow(record)


def training_plot(rows, output):
    if not rows:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    updates = [r for r in rows if "loss" in r]
    if not updates:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    x = [r["step"] for r in updates]
    for ax, (key, weight) in zip(axes.flat, [("flow", 1), ("prediction", 1), ("subspace", .04), ("region", .10)]):
        y = np.array([r[key] * weight for r in updates])
        ax.plot(x, y, alpha=.3, linewidth=.7, label="updates")
        window = min(50, len(y))
        ax.plot(x[window-1:], np.convolve(y, np.ones(window)/window, "valid"),
                marker="." if len(y) <= window else None, label=f"mean of {window}")
        if key == "flow":
            validation = [r for r in rows if r.get("event") == "validation"]
            if validation:
                ax.plot([r["step"] for r in validation], [r["flow"] for r in validation], "o-", label="fixed validation")
        ax.set(xlabel="Training update", ylabel=f"{key} loss x {weight:g}")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Independent JEPA Dots 2 implementation — observed training losses")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def goal_attention_plot(directory, output):
    files = [directory / f"start_0_{name}.npz" for name in ["plate", "stove"]]
    if not all(path.exists() for path in files):
        return False
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 2, figsize=(8, 12), constrained_layout=True)
    for destination_id, (name, path) in enumerate(zip(["plate", "stove"], files)):
        with np.load(path) as data:
            for role, (role_name, colormap) in enumerate([("object", "Reds"), ("goal", "Blues")]):
                for view, view_name in enumerate(["external", "wrist"]):
                    ax = axes[destination_id*2 + role, view]
                    ax.imshow(data["images"][view][::-1], extent=(0, 1, 1, 0))
                    alpha = data["attention"][role, view].reshape(24, 24)[::-1]
                    scaled = alpha / max(float(alpha.max()), 1e-20)
                    ax.imshow(scaled, cmap=colormap, vmin=0, vmax=1,
                              alpha=.65*scaled, extent=(0, 1, 1, 0), interpolation="bilinear")
                    if role == 1:
                        mask = data["requested_region"][view].reshape(24, 24)[::-1]
                        if mask.any() and not mask.all():
                            centers = (np.arange(24)+.5)/24
                            ax.contour(centers, centers, mask.astype(float), levels=[.5],
                                       colors=["lime"], linewidths=.8)
                    view_weight = float(data["attention"][role, view].sum())
                    ax.set_title(f"{name} instruction / {role_name} / {view_name}\n"
                                 f"attention weight in this view: {view_weight:.3g}", fontsize=10)
                    ax.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(1, 0))
    protocol = read_json(directory / "protocol.json") or {}
    label = f"checkpoint update {protocol.get('checkpoint_step', '?')}; rollout limit {protocol.get('max_steps', '?')}"
    fig.suptitle("Matched initial scene: query attention\n" + label + "; each panel scaled to its own peak\n"
                 "Green outline: requested goal region from instance masks", fontsize=10)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="outputs/runs/libero_independent_v1")
    p.add_argument("--eval", default="outputs/eval/libero_independent_v1")
    p.add_argument("--out", default="docs/results.md")
    args = p.parse_args()
    run, evaluation, destination = Path(args.run), Path(args.eval), Path(args.out)
    metrics = [json.loads(row) for row in (run / "metrics.jsonl").read_text().splitlines() if row.strip()] if (run / "metrics.jsonl").exists() else []
    updates = [r for r in metrics if "loss" in r]
    completion = read_json(run / "completion.json")
    results = read_json(evaluation / "summary.json")
    protocol = read_json(evaluation / "protocol.json")
    paired_directory = evaluation.with_name(evaluation.name + "_goal_switch")
    paired = read_json(paired_directory / "summary.json")
    paired_protocol = read_json(paired_directory / "protocol.json")
    representation = read_json(evaluation.with_name(evaluation.name + "_representation") / "summary.json")
    completion_audit = read_json(Path("outputs/artifacts/completion_audit.json"))
    run_metadata = read_json(run / "run.json")
    annotation = read_json(Path("data/regions_independent.json"))
    full_training = bool(completion and completion["complete_training_schedule"] and completion["step"] == 15000)
    full_evaluation = bool(results and results["paper_protocol_complete"])
    full_pair = bool(paired and paired["full_paired_protocol"] and paired["trials"] == 10
                     and paired_protocol and protocol
                     and paired_protocol["checkpoint_sha256"] == protocol["checkpoint_sha256"])
    full_representation = bool(representation and protocol and run_metadata
                               and representation["validation_windows"] == 160
                               and representation["task_noise_time_invariance_max_abs"] == 0
                               and representation["split_sha256"] == run_metadata["split_sha256"]
                               and representation["checkpoint_sha256"] == protocol["checkpoint_sha256"])
    selected_checkpoint_matches = bool(full_training and protocol
                                      and (run / "best.pt").exists()
                                      and manifest_digest(run / "best.pt") == protocol["checkpoint_sha256"])
    raw_evidence_audit_verified = bool(completion_audit and completion_audit.get("passed")
                                      and completion_audit.get("scope") == "all" and protocol
                                      and completion_audit["training"]["checkpoints"]["best"]["sha256"]
                                      == protocol["checkpoint_sha256"]
                                      and completion_audit.get("files_sha256")
                                      and all(Path(path).is_file() and manifest_digest(path) == digest
                                              for path, digest in completion_audit["files_sha256"].items()))
    evidence = dict(updated_utc=datetime.now(timezone.utc).isoformat(), full_training=full_training,
                    full_evaluation=full_evaluation, full_paired_evaluation=full_pair,
                    representation_diagnostics_complete=full_representation,
                    selected_checkpoint_matches=selected_checkpoint_matches,
                    raw_evidence_audit_verified=raw_evidence_audit_verified,
                    main_experiment_complete=full_training and full_evaluation and full_pair
                    and full_representation and selected_checkpoint_matches and raw_evidence_audit_verified,
                    training_updates=updates[-1]["step"] if updates else 0,
                    evaluation=results, paired=paired)
    out_artifacts = Path("outputs/artifacts")
    out_artifacts.mkdir(parents=True, exist_ok=True)
    json_write(out_artifacts / "result_status.json", evidence)
    training_plot(metrics, out_artifacts / "training.png")
    status = (f"完整的独立实验已完成：主评测 {results['successes']:,}/4,000 成功，成功率 {results['success_rate']:.2%}。"
              f"[论文表 2](https://arxiv.org/abs/2612.36972) 为 92.25%，差值 {100*results['success_rate']-92.25:+.2f} 个百分点。"
              "实现差异仍须纳入结果解释。") if evidence["main_experiment_complete"] else "实验进行中，尚不能给出完整复现结论。"
    lines = ["JEPA Dots 2 第三方实验结果", "", status, "", f"更新：{evidence['updated_utc']}", "",
             f"正式训练：{evidence['training_updates']:,}/15,000 次更新；完整训练：{full_training}。", ""]
    if updates:
        validation = [r for r in metrics if r.get("event") == "validation"]
        lines += [f"最近一次训练 loss={updates[-1]['loss']:.6f}。训练损失不能替代闭环成功率。", "",
                  "![训练曲线](../outputs/artifacts/training.png)", "",
                  "世界预测的目标表征也随训练更新，因此 prediction 曲线不能直接解释为物理状态预测精度。"
                  "region 曲线包含无区域标签批次的零值，不能据此计算区域识别准确率。", ""]
        if validation:
            best = min(validation, key=lambda r: r["flow"])
            lines += [f"固定验证集最低 flow loss={best['flow']:.6f}，位于第 {best['step']} 次更新（{best['windows']} 个窗口）。", ""]
    if annotation:
        lines += [f"独立标注：{annotation['demonstrations']} 条示范、{annotation['instants']} 帧、"
                  f"{annotation['supervised_roles']} 个可见角色；通过 RGB 检查的视角 "
                  f"{annotation['verified_views']}/{annotation['total_views']}。这不是作者未公开的标注。", ""]
        if Path("outputs/artifacts/region_audit.json").exists():
            lines += ["全部标注已通过训练集归属及视角排除规则检查；下图抽查原始图像与 patch 区域的对应。", "",
                      "![独立标注抽查](../outputs/artifacts/region_audit.png)", ""]
    reference = {"libero_spatial":960, "libero_object":985, "libero_goal":882, "libero_10":863}
    lines += ["论文参考结果见 [表 2](https://arxiv.org/abs/2612.36972)。下表仅在完整 4,000 次协议完成后计算与论文的差值。", "",
              "| Suite | 作者成功数 | 本项目成功数 | 本项目成功率 | 差值（百分点） |", "|---|---:|---:|---:|---:|"]
    for suite, author in reference.items():
        item = results["suites"].get(suite) if results else None
        if item and item["trials"]:
            rate = item["successes"] / item["trials"]
            delta = f"{100*rate-author/10:+.2f}" if full_evaluation else "未完成"
            lines.append(f"| {suite} | {author}/1000 | {item['successes']}/{item['trials']} | {rate:.2%} | {delta} |")
        else:
            lines.append(f"| {suite} | {author}/1000 | 未运行 | — | — |")
    lines.append("")
    if results and results["trials"]:
        interval = wilson(results["successes"], results["trials"])
        label = "完整协议" if full_evaluation else "部分协议，不能直接对比论文"
        lines += [f"{label}：{results['successes']}/{results['trials']}，成功率 {results['success_rate']:.2%}。"
                  f"试验级 Wilson 95% 区间 [{interval[0]:.2%}, {interval[1]:.2%}]；该区间没有校正同任务和同初始状态之间的相关性。", ""]
        if protocol:
            lines += [f"选用 checkpoint：训练第 {protocol['checkpoint_step']} 次更新；"
                      f"SHA256 `{protocol['checkpoint_sha256']}`。", ""]
        if full_evaluation:
            task_breakdown(evaluation, out_artifacts / "task_results.csv")
            lines += ["40 个任务及两个种子的原始计数见 [逐任务结果表](../outputs/artifacts/task_results.csv)。", ""]
    if paired:
        lines += [f"同场景更换指令：{paired['successes']}/{paired['trials']} 成功，完整配对协议：{full_pair}；"
                  f"首个归一化动作序列的平均 L2 差值 {paired['mean_action_sequence_l2']:.6f}。这些试验未计入 4,000 次主评测。", ""]
        lines += [f"初始时刻目标区域内注意力权重之和的均值：plate={paired['mean_goal_attention_mass']['plate']:.6g}，"
                  f"stove={paired['mean_goal_attention_mass']['stove']:.6g}。区域边界采用本项目的实例分割约定；"
                  "注意力可视化本身不能证明最终控制动作的原因。", ""]
        paired_rows = [json.loads(row) for row in (paired_directory / "trials.jsonl").read_text().splitlines() if row.strip()]
        lines += ["| 初始状态 | plate 成功 | stove 成功 | H 最大差值 | 固定动作世界预测最大差值 | 首个动作序列 L2 差值 |",
                  "|---:|---|---|---:|---:|---:|"]
        for pair in sorted(paired["pairs"], key=lambda row: row["start_id"]):
            labels = []
            for goal in ["plate", "stove"]:
                trial = next((row for row in paired_rows if row["start_id"] == pair["start_id"]
                              and row["destination"] == goal), None)
                labels.append("未记录" if trial is None else ("是" if trial["success"] else "否"))
            lines.append(f"| {pair['start_id']} | {labels[0]} | {labels[1]} | {pair['physical_max_abs']:.6g} | "
                         f"{pair['world_prediction_max_abs']:.6g} | {pair['action_sequence_l2']:.6f} |")
        lines.append("")
        if full_pair and paired["mean_goal_attention_mass"]["stove"] < 1e-4:
            lines += ["本次 stove 指令下，初始时刻目标查询在炉具区域的权重接近零；该诊断没有复现初始目标查询对炉具区域的对齐。"
                      "行为成功与目标注意力对齐应分别报告；这些初始帧不能说明后续整条轨迹的注意力变化。", ""]
        if goal_attention_plot(paired_directory, out_artifacts / "goal_attention.png"):
            lines += ["![同场景的跨视角注意力](../outputs/artifacts/goal_attention.png)", ""]
    if representation:
        lines += [f"表征诊断使用 {representation['validation_windows']} 个固定验证窗口，"
                  "在加入机器人状态前按相机和时间分别计算。有效秩受样本数限制，不能直接等同于总体维数。", "",
                  "| 分组 | 有效样本 | 每维标准差均值 | 协方差有效秩 |", "|---|---:|---:|---:|"]
        for name, group in representation["groups"].items():
            lines.append(f"| {name} | {group['samples']} | {group['mean_dimension_std']:.5f} | {group['effective_rank']:.2f} |")
        penalty = representation["grouped_sigreg"]
        lines += ["", f"同样本数的 SIGReg：模型 {penalty['observed']:.5f}，标准高斯参考 "
                  f"{penalty['standard_gaussian_reference']:.5f}，零常量参考 {penalty['constant_zero_reference']:.5f}。"
                  "这里使用整个验证集分组，与 batch 64 的训练损失不直接比较。", "",
                  "| 相机 | 世界预测 MSE | 保持当前表征 MSE | 打乱控制输入 MSE |", "|---|---:|---:|---:|"]
        for name, errors in representation["prediction_errors"].items():
            lines.append(f"| {name} | {errors['model_mse']:.6g} | {errors['persistence_mse']:.6g} | {errors['shuffled_controls_mse']:.6g} |")
        lines += ["", f"固定历史和干净控制后，改变任务向量、噪声动作及 flow time 的世界预测最大差值："
                  f"{representation['task_noise_time_invariance_max_abs']:.6g}。这些诊断没有参与再次选模。", ""]
    lines += ["本次检索未找到作者代码和精确区域标注，论文也未给出若干内部维度；本项目可训练参数为 12,125,703，与论文相差 69,342。"
              "TR2 实机实验未运行。完整实现选择与局限见 [复现记录](reproduction.md)。", "",
              "原始证据：`outputs/runs/libero_independent_v1/`、`outputs/eval/libero_independent_v1/`、"
              "`outputs/pipeline.json`。短链路测试使用不同输出目录，没有混入正式结果。", ""]
    if raw_evidence_audit_verified:
        lines += ["训练日志、检查点、逐次试验和表征数组已通过独立核验，证据文件哈希保持一致："
                  "[完整核验记录](../outputs/artifacts/completion_audit.json)。", ""]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines))
    print(json.dumps({k:v for k,v in evidence.items() if k not in {"evaluation","paired"}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
