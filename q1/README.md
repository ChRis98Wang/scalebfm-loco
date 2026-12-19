# Q1 · 多模式动作跟踪

一套 22 关节策略接收八种不同粒度的位姿指令。Actor 使用 ScaleBFM 的 14 点掩码思路。训练复用 PartyMimic 的可微世界模型、价值网络和短时域目标函数。这个目录独立于仓库中的 G1 / Isaac Lab 任务。

**目前是可运行的 MuJoCo 研究原型。** 已在 Linux CPU 上验证数据转换、正运动学、训练更新、掩码隔离和逐模式回放。没有发布可部署的 Q1 权重。打开 [交互式网络与掩码说明](Q1_Masked_Control.html) 需下载后在浏览器中查看。

## 从干净目录开始

使用 Python 3.12，以下命令都在本仓库的 `q1/` 里执行。首个脚本下载固定版本的 [Q1 v3 MJCF](https://github.com/QyroTech/qyro-q1-urdf/blob/9657817ba375f41b0e5d2b62d8d6b72b757cdf4f/xml/q1_v3.xml)，检查源文件与转换结果的 SHA-256。也可以给它传入 `--source /path/to/q1_v3.xml` 使用同版本的本地源文件。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python prepare_model.py
python demo.py
python fk.py demo_data/stand_squat.npz
python from_frax.py --self-test
python train.py --data demo_data --iters 2 --out runs/smoke
python evaluate.py --data demo_data --checkpoint runs/smoke/model.pt --output runs/smoke/eval.json
python sparse.py --data demo_data --checkpoint runs/smoke/model.pt
python check_dynamics.py --data demo_data --checkpoint runs/smoke/model.pt --steps 8 --output runs/smoke/grad.json
```

样例只生成 5 秒合成站姿和轻蹲轨迹，共 251 帧。训练脚本会拒绝覆盖旧实验。重复测试时选新的输出目录，已生成的样例无需重复生成。用 `--init runs/smoke/model.pt` 能把权重载入新实验，优化器、采样及回放缓存重新开始。

## 如何提供稀疏指令

`sparse.SparseController` 只需要当前机器人状态和当前模式选中的目标。以双腕为例，控制接口调用如下。

```python
from sparse import SparseController

controller = SparseController("runs/smoke/model.pt")
controller.reset()  # 每个回合调用一次
links = controller.names("hands")
# 在 50 Hz 循环中调用。qpos 和 qvel 来自同一个仿真状态。
# wrist_xyz 的形状为 [6,2,3]，wrist_R 为 [6,2,3,3]，左右顺序见 links。
target_rad = controller.step(qpos, qvel, "hands", wrist_xyz, wrist_R, far=16)
```

| 模式 | 目标数 | 目标 |
|---|---:|---|
| `root` | 1 | 骨盆 |
| `hands` | 2 | 双腕 |
| `root_hands` | 3 | 骨盆、双腕 |
| `ends` | 4 | 双踝、双腕 |
| `root_ends` | 5 | 骨盆、双踝、双腕 |
| `upper` | 6 | 双肩、双肘、双腕 |
| `root_upper` | 7 | 骨盆、双肩、双肘、双腕 |
| `whole` | 14 | 骨盆、双髋膝踝、躯干、双肩肘腕 |

- 目标是世界系位置和旋转矩阵，每帧顺序由 `controller.names(mode)` 决定。手部取固定腕点，足部取踝关节原点。使用当前机器人根位姿转换坐标，世界系跟踪需要可用的机器人定位。
- 时间偏移按控制帧数为 1、2、3、4、5、far，训练的 far 在 6 到 33 之间随机抽取，评估固定 16。需 120–660 ms 的未来指令。实时遥操需要额外处理时延和未来信息。
- 动作头以当前关节角为基准，加上最大绝对值为 0.55 rad 的残差，再按 XML 关节限位裁剪。若仿真上层改变了上一步目标，将最终目标通过 `applied` 传回。跨模式连续切换尚未训练。

## 网络和梯度

每个环境重置时选一个模式，保存到回放缓存。采样窗口和 32 步想象轨迹内都保留这个模式。默认 8 个环境正好覆盖八种输入。

| 模块 | 本实现 |
|---|---|
| 目标编码 | 每点位置 3、位置误差 3、旋转 6、旋转误差 6，逐点屏蔽，再接 14 位 mask 和时间偏移，每帧 267 维 |
| 历史编码 | 三帧 50 维本体和 22 维上次动作，分别投影到 96 维，交错排列并加查询向量 |
| Actor | 一层 4 头自注意力，交叉注意力读取 6 个目标，输出 22 个关节目标 |
| 动力学 | 57 维不变状态特征与 22 维动作输入，三层 192 维 MLP，输出 56 维状态增量及积分修正 |
| Critic | 仿真状态特征、下一帧完整参考位姿误差和 mask，以 λ-return 更新 |
| 训练 | MuJoCo 采样轨迹做 8 步自回归拟合。冻结 WM 与 Critic 权重后，对 32 步奖励和末端价值反传，保留动作和状态梯度 |

Actor 不接收参考关节角、隐藏根姿态或完整目标的逆运动学结果。世界模型不读取指令。对单个可见点，目标与误差都在当前机器人的根坐标系计算。旋转取前两列按行展开。这里的 token 排布和权重与 G1 模型不通用。

## 导入动作并做对照

输入目录的每个 NPZ 对应一段连续轨迹。对 [frax-q1](https://github.com/ChRis98Wang/frax-q1) 封存数据，先在原环境执行数据集校验，再分开转换。

```bash
python from_frax.py --dataset /path/to/sealed --split train --out train_data
python from_frax.py --dataset /path/to/sealed --split eval --out eval_data
python train.py --data train_data --envs 16 --batch 32 --steps 16 --warmup 60 \
  --wm-updates 6 --wm-batch 64 --iters 100 --visible-weight 0.5 --out runs/mixed
python evaluate.py --data eval_data --checkpoint runs/mixed/model.pt --output runs/mixed/eval.json
```

- 单个 FRAX NPZ 可用 `python from_frax.py /path/to/clip.npz --out train_data`。采用 WXYZ，按关节名重排，球面插值并计算速度。该工具不能直接读取 XYZW CSV。
- 含逐帧 MuJoCo 状态和刚体位置的丰富 NPZ 可用 `python make_data.py /path/to/raw --out train_data`。转换前核对关节次序、世界系角速度和全身 FK。目标数据只保存运动学状态。
- 统一格式为 50 Hz，`q[T,29]` = xyz、wxyz、22 关节，`vel[T,28]` 为 MuJoCo qvel，含世界系线速度和局部角速度，另存 `fps` 和 `joint_names`。默认训练要求单段至少 82 帧，短段不采样，窗口不跨动作。
- `--visible-weight 0` 使用全身平均跟踪奖励，`0.5` 对全身均值与可见点均值各取一半。固定 seed 和数据比较。用 `--mode root_ends` 可固定五点训练，默认 `mix`。换训练集时使用独立来源的评估动作。
- `--device cuda` 可把网络和 FK 移到 CUDA，采样仍为 CPU MuJoCo，未做 GPU 性能测试。代码按小规模对照实验设计，动作库常驻内存，尚无大规模分布式训练后端。

## 验证边界

1. `fk.py` 将位置、旋转和关节梯度与 MuJoCo 正运动学、刚体雅可比比较。
2. `evaluate.py` 对相同窗口强制运行八种模式，逐模式报告可见点、全身、双腕和双踝世界系位置误差。还会扰动隐藏输入、替换为 NaN 并检查隐藏输入的梯度。默认每个窗口 32 帧，结果不代表整段完成率。
3. `sparse.py` 检查只提供可见目标时与完整参考经 mask 后的动作是否一致。测试包含连续四步输入。
4. `check_dynamics.py` 固定后续动作，用 ±0.001 rad 微扰首步目标，比较 14 点位置雅可比与 MuJoCo 中心差分。默认五点模式，可用 `--steps 32`。关注余弦和相对误差，接触切换可能导致差分不稳定。请在少量代表片段上运行。
5. `compare_models.py /path/to/q1_contact_v2.xml` 可比较两版 MJCF。对照[已公开的 Q1 SuperMimic 实验](https://github.com/SherlockNolan/ScaleBFM_Plus/tree/857dbc6ef2263c89b6bf60f9368aeac15b086ecc/experiments/q1_scalebfm_supermimic)，v3 的 22 个关节限位均更窄，左右腕相对其手部固定点各差约 77.6 mm。这个数值是两种几何定义之差。

物理步长 2 ms，策略步长 20 ms。每足用 5 个球近似接触，去除了头部碰撞网格。PD、扭矩上限和转子惯量均取仿真假设。当前平地任务不包含球、外部载荷、传感器延迟或域随机化。全程跟踪、长时梯度可靠性和硬件闭环仍需验证。

## 来源和许可

- [ScaleBFM 原论文表 4](https://scalebfm.github.io/assets/paper/paper.pdf#page=25) 给出八种控制模式。当前轻量 Actor 和训练循环为本目录实现。
- [PartyMimic 固定版本](https://github.com/Roboparty/PartyMimic/tree/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic) 提供 `party/` 下的网络和状态特征子集、旋转工具、地形工具与目标函数。沿用其 [MIT 许可](party/LICENSE) 和 [上游声明](party/THIRD_PARTY_NOTICES.md)。Q1 按 10 个仿真子步将积分权重设为 0.55。
- [ScaleBFM_Plus](https://github.com/Hxxxz0/ScaleBFM_Plus/blob/main/ScaleTrack/README.md#fast-training-with-a-learned-world-model-supermimic) 提供 G1 的相近方案。此处没有拷贝该分支或 Q1 分支的训练源码和资产。
- 机器人模型、动作和权重由使用者单独准备，遵循其各自的条款。本目录不更改仓库其他部分的许可。
