# GitHub 发布与恢复

本次发布保存已完成的 LIBERO 第三方复现实验。60 epoch、15,000 次更新后的主评测为 **3,400/4,000（85.00%）**，论文报告为 92.25%；同场景更换指令为 9/10。完整结果和局限见 [结果报告](results.md)。TR2 实机和论文第 5 节扩展未运行。

## 发布内容

仓库包含原始实现、配置、测试、固定训练/验证划分、训练集统计、独立区域标注、训练日志、逐次评测记录、保存的诊断数组、图表和审计记录。短链路实验和早期失败记录保存在各自目录，没有混入主评测成绩。安装过程的 pip 日志和中间训练检查点保留在原始工作区。

[v0.1.0 Release](https://github.com/TianyangLiu-Work/jepadots2_reproduction/releases/tag/v0.1.0) 提供以下两个原始检查点及 `SHA256SUMS`：

| 文件 | 用途 | 训练更新 | SHA256 |
|---|---|---:|---|
| `best.pt` | 固定验证集选出的模型，用于报告中的全部正式评测 | 13,750 | `c3365c38e6787a4c8108f9355860ea1266918ee08d8caa143d39c82964a04143` |
| `last.pt` | 第 60 epoch 结束状态，用于完整训练核验或恢复 | 15,000 | `85ea7cd81aeacc28692dc56a1de5b87580fdfce45b3dc8fb79996cf5801d4f23` |

检查点含控制器、语言 LoRA、优化器和实验状态。推理还需单独下载冻结的 V-JEPA、Base VLM 和 tokenizer；第三方源码与资源的来源和固定版本见 [复现记录](reproduction.md) 及 `references/` 中的清单。

## 恢复检查点

在仓库根目录执行：

```bash
mkdir -p outputs/runs/libero_independent_v1
curl -fL --retry 3 https://github.com/TianyangLiu-Work/jepadots2_reproduction/releases/download/v0.1.0/best.pt -o outputs/runs/libero_independent_v1/best.pt
curl -fL --retry 3 https://github.com/TianyangLiu-Work/jepadots2_reproduction/releases/download/v0.1.0/last.pt -o outputs/runs/libero_independent_v1/last.pt
curl -fL --retry 3 https://github.com/TianyangLiu-Work/jepadots2_reproduction/releases/download/v0.1.0/SHA256SUMS -o outputs/runs/libero_independent_v1/SHA256SUMS
(cd outputs/runs/libero_independent_v1 && sha256sum -c SHA256SUMS)
```

## 环境与固定资源

使用独立的 Python 3.11 环境，安装记录中的版本：

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

按固定 commit 恢复第三方源码；下面的命令不会覆盖已有目录：

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
import subprocess

for item in json.loads(Path('references/sources.lock.json').read_text())['repositories']:
    path = Path(item['path'])
    if path.exists():
        actual = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != item['commit']:
            raise RuntimeError(f'Unexpected existing revision: {path}')
    else:
        subprocess.run(['git', 'clone', item['url'], str(path)], check=True)
        subprocess.run(['git', '-C', str(path), 'checkout', '--detach', item['commit']], check=True)
PY
```

按发布的清单恢复原实验的冻结模型和原始 LIBERO 数据，约需 40GB 空间。此入口直接读取已保存的 revision 和校验值；`scripts/download_assets.py` 的普通入口会重新发现当前上游 revision。

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from scripts.download_assets import download

for item in json.loads(Path('references/download_manifest_all.json').read_text()):
    download(item)
PY
```

固定划分、归一化统计、验证窗口和独立区域标注已经包含在仓库里，恢复原实验时直接使用。若重新生成这些文件，内容必须与原实验指纹一致才能通过审计。

## 核验已有证据

完成环境安装和两个检查点下载后，可在 CPU 上核验保存的证据；此步骤不启动训练或闭环评测，也不需要下载冻结骨干和原始 LIBERO 数据：

```bash
.venv/bin/python scripts/audit_completed_run.py
.venv/bin/python scripts/report_results.py
```

发布保留了原始审计 JSON，其中审计脚本的键含原工作区绝对路径。换机器后，先执行审计脚本会生成当前路径的核验记录，然后再刷新报告。代码与证据文件的内容哈希不变。`upload_readiness_audit.json` 是上传前复核记录。

重新训练或评测时请使用新输出目录，避免把不同运行混入已发布记录。完整运行入口见 [README](../README.md)。Slurm 脚本使用原机器的 `gpu` 分区和 `gpushare` 资源名，在其它集群需按实际配置调整。
