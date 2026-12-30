本项目按第三方标准复现 JEPA Dots 2，保留原始输入、固定数据划分、可恢复训练、逐次评测记录和实现差异。研究对象于 2026-12-25 确认，论文版本固定为 [2612.36972v1](https://arxiv.org/abs/2612.36972)。

**复现范围与成功判据**

主要目标是论文的 LIBERO 实验：完成同一套 40 个任务上的训练与闭环测试，报告各 suite 成功数、与论文的差值，并另外测试同一场景更换指令。结构不变量测试用于检查实现正确性，不代表控制成功率。TR2 实机实验需要专用机器人与未公开示范数据，当前不作为已完成项目。论文第 5 节 Content–Structure 是独立扩展，不在主控制器中暗中加入。

**一手来源与资源**

| 资源 | 来源与使用方式 |
|---|---|
| Dots 2 方法 | 上述论文第 3、4 节；PDF SHA256 在 sources.lock.json |
| V-JEPA 2.1 ViT-L | Meta 官方 `vjepa2_1_vitl_dist_vitG_384.pt`；加载 EMA encoder，冻结 |
| 视觉投影与 Qwen 权重 | [JEPA-WAM](https://github.com/SpriteWithoutIce/JEPA_WAM)，[Base VLM](https://huggingface.co/CokeAnd1ce/JEPA_WAM) |
| Tokenizer/配置 | [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B)；语言权重来自 Base VLM |
| LIBERO | [官方代码](https://github.com/Lifelong-Robot-Learning/LIBERO)，[原始 HDF5 示范](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets) |
| MoT 设计参考 | 论文引用的 [LeWAM](https://github.com/MinghaoFu/lewam)；本地实现显式执行 Dots 2 的掩码 |
| 正则数值约定 | [Sub-JEPA](https://github.com/intcomp/Sub-JEPA/blob/main/subjepa.py) 的 SIGReg 积分窗口与样本数缩放 |

未找到 Dots 2 官方公开代码、训练检查点及其区域标注；这表示此次检索未发现，不断言它们永远不公开。已发现的 ZhiChengAIR/Chengling-PWM 是另一套 EBT 方法，未当成 Dots 2 使用。

**保持的主要设置**

| 项目 | 设置 |
|---|---|
| 图像 | 两相机，每次两个相邻历史帧；每张图独立编码，384px；block 17/23 |
| 表征 | 256 维空间适配器；192 维潜变量；4 个物理历史 token、3 个任务 token |
| 语言 | Qwen q/k/v/o 的 rank-32 LoRA；原始权重与视觉投影冻结；保留 64 个尾部占位符 |
| 世界预测 | 两个给定动作预测 t+2；目标表征也接收梯度 |
| 策略 | 四层、四头 MoT；8×7 动作 chunk；8 步 Euler；每次执行两步 |
| 正则 | 8 个固定、内部正交的 24 维子空间；按相机与时间在 batch 内独立计算 |
| 损失权重 | prediction 1、flow 1、subspace 0.04、region 0.10 |
| 训练 | seed 3072，60 epoch，每 epoch 250 update，batch 64 |
| 学习率 | 下游 1e-4、LoRA 2e-5；5 epoch warmup，之后 cosine；clip 1 |
| 验证 | 每任务 45/5 条完整示范；固定 160 个验证窗口，用 action flow loss 选最佳 checkpoint |
| 评测 | 40×50×2=4,000 次；base seeds 0/100000；10 步 warmup 后最多 600 步 |

**作者未公开细节与独立实现选择**

- 示范划分：按每任务数字排序后的 50 条示范，用固定 RNG 排列后选 45/5；具体 ID 写入 split.json，禁止轨迹交叉。
- 采样：任务等频，任务内均匀选示范与时间，保留原始时间步；epoch 表示 16,000 次有放回窗口抽样。
- 状态：joint 7 + gripper 2 + ee position 3 + axis-angle 3。状态与动作的 z-score 只用训练示范拟合；动作尾部 padding 不计入损失，越界未来帧不计入预测或正则。
- 原始数据时间约定：LIBERO `scripts/create_dataset.py` 在执行动作后保存 `obs[t]`，同时保留执行前的 `states[t]`。训练保留 HDF5 原有的 `obs[t]`/`actions[t]` 配对；作者未公开是否额外修正这一配对。标注回放必须使用 `states[t+1]`，并将 Euler 最后一次位置积分倒退一个物理步，才能匹配图像传感器的位姿。此校正仅用于离线标注，不用于闭环控制。
- 视觉适配器：两层 pre-LN Transformer，4 头、4×FFN、无 dropout，可学习相机及位置嵌入。图像 bicubic 插值使用 PyTorch antialias，可能与作者 PIL/其它实现有小差异。
- 物理投影：空间 softmax 温度 1，坐标范围 [-1,1]；512→384→192 MLP，robot 15→192→192 MLP。
- 任务读取：指令 MHA 后在两个相机拼接网格上做一次 softmax；视觉值使用特征加同相机 3×3 局部均值。三个任务向量共享 256→192 投影。
- MoT：H/S/G 使用 state expert，C/U 使用 action expert；只对 U 使用基于时间的 AdaLN-zero，防止 flow time 流向预测支路。
- LoRA alpha=64、dropout=0；AdamW weight decay=1e-4、默认 betas/epsilon。使用 BF16 与梯度检查点，**不以 microbatch 的 SIGReg 替代 batch=64 的统计**。
- 原始区域标注未公开：本项目独立选择 10 个 Spatial 和 2 个 Object 任务，各取两条训练示范、每条 60 帧。只允许通过 RGB 对齐检查的相机提供区域监督。数量、可见性及选择均与作者不同，单独报告。
- 独立标注结果：1,440 帧、2,879 个可见角色；2,874/2,880 视角通过 RGB MAE≤3/255 检查，位姿误差上限 1e-5。实际关节误差为 0、末端误差最大 1.11e-15；阈值未通过的视角不参与损失。区域来自可见实例分割，patch 内覆盖至少 5% 时纳入区域。
- 闭环随机流按 `base_seed + task_id*1000 + start_id` 固定。初始状态来自官方 pruned_init。训练 HDF5 的图像约定是 OpenGL，评测保持相同朝向。策略历史保留执行中间动作后的帧，避免误把相邻决策当作相邻帧。
- 正式评测批量处理最多 8 个独立环境，每个 trial 持有独立噪声生成器和历史。CPU 参考测试验证批量与单条推理在 1e-5 容差内一致；实际 CUDA 使用 BF16，数值不保证跨 batch 大小逐位相同。
- 配对指令实验始终恢复 bowl-to-plate 任务的前五个初始状态，只替换指令与原生成功判据，匹配物理历史哈希和动作噪声。默认十步无操作 warmup、每条最多 500 步；stove 的注意力区域用整个炉具实例，作者具体区域边界未公开，因此注意力质量不能视为同一标注协议。
- 仿真运行版本为 MuJoCo 3.3.2、robosuite 1.4.1、robomimic 0.3.0；完整依赖锁见 `requirements.lock.txt`。作者的精确运行版本未披露，不能假设不同渲染/接触求解器版本逐位等价。

独立实现的参数计数：

| 组件 | 本项目参数数 | 论文约数 |
|---|---:|---:|
| Visual adapter | 2,252,032 | 2.26M |
| Spatial/state | 311,040 | 0.31M |
| Cross-view readout | 674,752 | 0.69M |
| Joint module | 4,562,503 | 4.61M |
| 下游合计 | 7,800,327 | 7.87M |
| Qwen LoRA | 4,325,376 | 4.33M |
| 可训练合计 | 12,125,703 | 12,195,045 |

可训练参数差 69,342。没有添加无用参数去凑数量，也不声称与作者网络逐参数相同。

**评测解释**

论文表 2 的参考成功数为 Spatial 960/1000、Object 985/1000、Goal 882/1000、LIBERO-10 863/1000，总计 3690/4000。本项目实测分别为 892、986、892、630，总计 **3400/4000（85.00%）**，比作者报告的 92.25% 低 7.25 个百分点。完整日志已通过核验，详见 [结果报告](results.md)。差距主要出现在 Spatial 与 Long；本次没有通过受控消融确定成因，前述独立实现选择仍须纳入解释。Dots 与 Dots 2 的预训练、视觉骨干和监督均不同，也不能把二者差值单独归因为跨视角查询。

完整评测保存每个 trial 的 suite、task、initial state、seed、成功与步数；不同 checkpoint/protocol 不允许混写。缩短步数的烟雾测试只验证系统链路。没有物理机器人测试时，不从仿真推断 TR2 表现。

训练后的表征诊断使用固定验证集，报告加入 proprioception 前的各相机/时间组标准差、协方差有效秩，以及同样本数的高斯/常量 SIGReg 参考；同时比较两步世界预测、当前表征保持不变及打乱控制输入的预测误差。这些指标用于检查模型行为，不用于再次选择检查点，也不替代闭环成功率。

配对实验实际为 plate 4/5、stove 5/5，五组相同初始历史的 H 和固定动作世界预测差值均为 0。初始目标区域注意力权重之和的均值为 plate 0.971390、stove 1.1082e-9；已核对图中实例区域与场景对应。该诊断未复现初始目标查询对炉具区域的对齐，不能把行为成功等同于注意力重定向成功，也不能由初始帧推断整条轨迹的注意力。
