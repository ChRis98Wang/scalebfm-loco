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
| 动力学 | 基线为 57 维不变状态特征与 22 维动作输入，三层 192 维 MLP，输出 56 维状态增量及积分修正 |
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

## Q1 世界模型对照实验

固定真实仿真步长 2 ms、控制频率 50 Hz、世界模型训练窗口 8 步和 Actor BPTT 32 步。以下选项只影响训练中的世界模型。五种模型使用同一套策略输入和动作语义。

| `--wm-kind` | 动态模型输入与计算 |
|---|---|
| `absolute` | 原版基线，输入绝对关节目标。老检查点与新实验默认使用此项 |
| `error` | 用目标角减去当前关节角。对两个量都保留梯度 |
| `pd` | 在关节误差基础上，加入由全身惯性矩阵计算的线性 PD 响应，网络预测剩余变化 |
| `foot` | 在 PD 版本上，利用当前状态的可微 FK 计算十个足底球到平面的有符号距离，并给每个距离应用 tanh(d/0.04) |
| `body` | 用当前姿态下全身碰撞几何到地面的距离替换仅足底的特征，适合做多部位支撑对照 |

`pd` 的姿态固定为轻微屈膝，初始化时计算一次悬空机器人的 28×28 质量矩阵。22 个关节的位置误差和速度组成 44 个输入，在该姿态下对每个基向量做 10 个半隐式子步。最后得到一个固定的线性映射，包含关节间的耦合与骨盆的反作用。它没有显式求解接触，也没有覆盖全部姿态下的惯量变化。重力、接触、饱和与其他偏差由网络从采样数据中学习。仿真器仍使用完整的非线性运动方程和力矩限幅。

训练时 `--one-step-weight` 可为每个实测状态增加一步预测损失，默认 0。即使打开，原有 8 步自回归拟合仍保留。加载旧检查点自动恢复其对应的模型类型，禁止在 `--init` 时改变输入语义。

### 对齐梯度检查的条件

```bash
python verify_dynamics.py
python train.py --data demo_data --iters 2 --wm-kind pd --out runs/pd
python check_feedback.py --data demo_data --checkpoint runs/pd/model.pt \
  --actor-checkpoint runs/smoke/model.pt --steps 8 --sensitivity --output runs/pd/feedback.json
python check_dynamics.py --data demo_data --checkpoint runs/pd/model.pt \
  --actor-checkpoint runs/smoke/model.pt --steps 8 --output runs/pd/open.json
```

1. `verify_dynamics.py` 对同一个模型比较自动微分和双精度中心差分。该测试定位实现错误，不评价物理真实性。
2. `check_feedback.py` 微扰首步实际目标角，后续每步都在各自的新状态上重算 FK、目标误差、历史和动作。它对比模型和 MuJoCo 的闭环位置雅可比。使用 `--mode 4` 选择骨盆与四末端，使用 `--steps 32` 同时看第 1、8、32 步。
3. `check_dynamics.py` 固定后续动作，检查开环响应。比较两套模型时，给两次运行传入同一个 `--actor-checkpoint`，保证评估策略一致。
4. 每个窗口分别计算 42 个位置分量对 22 个首步目标的导数。触碰上下限的输入列排除。余弦只看方向，相对误差也受幅度影响。加 `--sensitivity` 可检查把扰动缩小一半后仿真差分本身是否稳定。
5. `evaluate.py` 和 `check_feedback.py` 支持 `--stride 32`，每隔 32 帧按参考状态重新初始化。短窗口不检验长时间平衡，也不等于整段完成率。梯度诊断只针对首步动作对位置的影响，不能等同于完整策略参数的回报梯度。

### 左右镜像、非足支撑与长时漂移

`--mirror` 在训练动作库内为每段动作额外建立一个左右镜像副本，采样仍按有效起点等概率进行。原段和镜像段独立，缓存中的任一窗口都不会跨段。假设地面为水平面，动作没有必须保留的绝对左右语义。对指定手、指定脚或存在外部物体的任务，使用前需同步处理对应的任务标签和物体。

- 反射平面是世界 XZ，令 `D = diag(1, -1, 1)`。根位置和线速度乘 D，旋转变为 `D R D`，四元数 wxyz 变为 `(w, -x, y, -z)`。根角速度是轴向量，乘 −D。左右同名关节互换，髋、肩、腰等关节的角度和速度按 XML 转轴确定符号。
- 在变换后的关节状态上重新做 FK、生成指令并由 MuJoCo 采样。八种 mask 语义、每轮仿真步数和 Actor 输入保持不变。评估默认只读取给定原始动作。`--init` 复用网络类型，数据增强需要每次显式指定。
- `body` 对球、圆柱、盒子分别计算到地面的有符号距离。用碰撞体中心高度减去其在竖直方向的支撑半径，圆柱和盒子在轴对齐处做平滑。含双膝、髋、肘、手腕和足底在内共 45 个量，取代 `foot` 的 10 个量。仅从世界模型当前状态推导，未向策略或想象轨迹提供仿真接触标签。包含更多几何特征可能增大分布外误差，应与 `foot` 对照。
- `--steps` 控制采集期间每个环境多久重置一次。对比 `--steps 16 --envs 16` 和 `--steps 32 --envs 8` 时，每轮都是 256 个仿真控制步，重置次数、初始状态分布和可抽取起点会变化。对应最短动作分别为 82、98 帧。两种设置都保持世界模型拟合 8 步、Actor 反传 32 步。

在前面的 demo 上可运行以下验证。实际对照实验请分别用训练目录和独立的验证目录替换 `demo_data`，增加训练轮数并重复多个种子。

```bash
python verify_geometry.py
for kind in foot body; do
  python train.py --data demo_data --wm-kind "$kind" --mirror --visible-weight 0.5 \
    --iters 2 --out "runs/${kind}_mirror"
done
python compare_rollouts.py --data demo_data --stride 32 \
  --actor-checkpoint runs/foot_mirror/model.pt \
  --models runs/foot_mirror/model.pt runs/body_mirror/model.pt \
  --output results/drift.json
```

`verify_geometry.py` 检查镜像两次是否还原、镜像与速度积分是否一致、14 个跟踪点的位置和旋转、全部几何体的离地距离和导数。

`compare_rollouts.py` 只运行一个指定的策略。每个窗口从参考状态初始化，先在 MuJoCo 中生成 32 步动作，再把相同的初态与全部已执行的关节目标给每个世界模型，中途不校正。报告第 1、8、16、24、32 步各自的末帧误差。新脚本与 `evaluate.py` 各自评估的量不同，后者另行报告策略在仿真中跟踪参考动作的时间平均误差。

| JSON 字段 | 定义 |
|---|---|
| `world_mm` / `local_mm` | 14 点的世界位置误差 / 分别消去预测与仿真骨盆平移和旋转后的点位误差 |
| `root_mm` / `root_x_mm` 等 | 骨盆位置欧氏误差 / 世界坐标分轴绝对误差 |
| `root_deg` / `joint_mae_deg` | 骨盆姿态的相对旋转角 / 22 关节平均绝对角度误差 |
| `contacts` | 从对应时刻的仿真姿态重算触地几何，每个刚体每例至多计一次。未统计两帧之间的碰撞或接触力 |
| `nonfoot_at_8` / `other_at_8` | 按仿真第 8 步是否有足以外的部位触地分组。其余组含腾空，空组输出 null。分组固定用于回顾分析，和动作成败无直接对应关系 |

## 来源和许可

- [ScaleBFM 原论文表 4](https://scalebfm.github.io/assets/paper/paper.pdf#page=25) 给出八种控制模式。当前轻量 Actor 和训练循环为本目录实现。
- [PartyMimic 固定版本](https://github.com/Roboparty/PartyMimic/tree/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic) 提供 `party/` 下的网络和状态特征子集、旋转工具、地形工具与目标函数。沿用其 [MIT 许可](party/LICENSE) 和 [上游声明](party/THIRD_PARTY_NOTICES.md)。Q1 按 10 个仿真子步将积分权重设为 0.55。
- [ScaleBFM_Plus](https://github.com/Hxxxz0/ScaleBFM_Plus/blob/main/ScaleTrack/README.md#fast-training-with-a-learned-world-model-supermimic) 提供 G1 的相近方案。此处没有拷贝该分支或 Q1 分支的训练源码和资产。
- 机器人模型、动作和权重由使用者单独准备，遵循其各自的条款。本目录不更改仓库其他部分的许可。
