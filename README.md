# JEPA Dots 2 第三方复现

目标论文是 [JEPA Dots 2: Toward General Physical Intelligence, arXiv:2612.36972v1](https://arxiv.org/abs/2612.36972)。这里是根据论文独立实现的代码，**不是作者官方仓库**。详细设置、来源和差异见 [复现记录](docs/reproduction.md)。

**本轮独立实现与复现实验已完成，但未达到论文报告的成功率。** 60 epoch 训练后，完整 LIBERO 主评测为 **3,400/4,000（85.00%）**，比论文的 92.25% 低 7.25 个百分点；十次同场景配对实验为 **9/10**。22 项测试通过，训练、评测和保存数组的完整审计通过。实测结果、注意力诊断与局限见 [结果报告](docs/results.md)，完成记录与证据索引见 [状态](docs/status.md)。本次范围为 LIBERO，未运行 TR2 实机实验或论文第 5 节扩展。

已保存 [最佳训练检查点](https://github.com/TianyangLiu-Work/jepadots2_reproduction/releases/download/v0.1.0/best.pt)、[40 个任务的结果表](outputs/artifacts/task_results.csv) 和 [完整审计记录](outputs/artifacts/completion_audit.json)。推理仍需 `assets/` 中的冻结骨干及 tokenizer。配对实验的行为成功并未伴随初始 stove 目标查询对炉具区域的注意力对齐，报告对此单独记录。

**GitHub 发布：** 原始 `best.pt` 和 `last.pt` 可从 [v0.1.0 Release](https://github.com/TianyangLiu-Work/jepadots2_reproduction/releases/tag/v0.1.0) 下载；代码、图表、固定划分、独立标注和实验记录保存在本仓库。新机器请先阅读 [下载、环境配置与证据恢复说明](docs/github-release.md)。

工作区内容：

- `src/jepadots2/`：冻结 V-JEPA、Qwen LoRA、跨视角角色查询、双分支 MoT、SIGReg、数据与推理。
- `scripts/`：下载、数据划分、标注回放、训练、闭环评测及 Slurm 入口。
- `configs/libero_independent_regions.yaml`：本轮正式训练配置；基础配置与独立实现选择见复现记录。
- `references/sources.lock.json`、`references/download_manifest_all.json`：代码 revision、数据/模型来源及校验值。
- `data/protocol/`：固定的示范级训练/验证划分、训练集归一化统计和 160 个固定验证窗口。
- `outputs/`：原始日志、检查点、逐次试验结果；不把失败或短测试隐藏在主评测里。

原实验机器使用项目内 `.venv`。新机器按上述恢复说明安装后，使用：

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m pip check
```

重新准备环境时，使用 Python 3.11 建立隔离虚拟环境，按 `requirements.lock.txt` 安装；PyTorch CUDA wheel 使用 `https://download.pytorch.org/whl/cu128`。不要修改其它项目的 Conda 环境。

数据与模型下载约占 40GB，此外需要环境、缓存和检查点空间：

```bash
.venv/bin/python scripts/download_assets.py --data all
.venv/bin/python scripts/prepare_data.py
```

下载器将 Hugging Face revision 固定到清单中，并验证 LFS SHA256。已下载的完整文件会复用。第三方源码需按 `references/sources.lock.json` 的 commit checkout；V-JEPA 实现从其中的 JEPA_WAM checkout 加载。

运行一项显式不含区域监督的链路诊断：

```bash
sbatch scripts/slurm_train.sbatch \
  --config configs/libero.yaml \
  --out outputs/runs/my_diagnostic --steps 3 --allow-missing-regions
```

训练的主配置必须指定区域标注，或者显式声明它是缺失区域监督的变体。独立标注使用训练示范回放生成，保留每个视角的 RGB 对齐误差，不等同于作者标注。

```bash
.venv/bin/python scripts/annotate_regions.py
```

含独立区域监督的正式训练与自动恢复入口：

```bash
sbatch scripts/slurm_resume_train.sbatch outputs/runs/RUN
```

默认正式实验 `libero_independent_v1` 已完成。重跑请使用新的 run 目录；训练接近 Slurm 时限会保存状态，恢复时检查代码、数据统计、标注和验证窗口的哈希。训练源码快照保存在 run 目录。

闭环评测默认四个 suite、每任务 50 个初始状态、两个种子，保存逐次结果并支持接着运行：

```bash
.venv/bin/python scripts/evaluate_parallel.py \
  --checkpoint outputs/runs/RUN/best.pt --out outputs/eval/RUN
```

正式流水线使用 `scripts/evaluate_parallel.py` 同时处理 8 个独立环境，并在训练完成后才启动。`scripts/evaluate_goal_switch.py` 单独运行五组配对指令实验，`scripts/audit_representation.py` 运行固定验证集的表征诊断。可随时刷新记录与训练曲线：

```bash
.venv/bin/python scripts/report_results.py
```

现有流水线已完成独立核验和最终报告，九个正式 Slurm 作业均正常退出。可手动重新核验当前实验并刷新报告：

```bash
.venv/bin/python scripts/audit_completed_run.py
.venv/bin/python scripts/report_results.py
```

核验会重新检查 15,000 次训练更新、60 次固定验证、最佳检查点、4,000 条唯一主试验、10 条配对试验及保存的表征数组。检查结果和证据文件哈希保存在 `outputs/artifacts/completion_audit.json`；缺失、重复或未完成的实验会返回失败。仅核验完整训练可使用 `--stage training --out outputs/artifacts/full_training_audit.json`。

GPU 程序在这台共享机器上通过 Slurm 运行。评测减少任务数、初始状态或步数时，输出会明确标为部分协议；短评测不能直接与论文表 2 比较。
