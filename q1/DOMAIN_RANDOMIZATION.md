# Q1 V3 硬件鲁棒随机域

本入口是 Q1 22 关节、500 Hz MuJoCo / 50 Hz 控制的 ScaleBFM + 可微世界模型训练。原有 `train.py` 仍是标称基线，Actor 输入维度不变。随机域作用于真实采样；世界模型预测随机环境下的物理状态，标注不注入传感噪声。尚未进行实机验证。

| 项目 | 逐环境重置设置 |
|---|---|
| 地面 | 切向摩擦均匀 0.30–1.50；保留其他接触参数 |
| 质量与惯量 | 总质量 16.917 kg ±3 kg，按质量比例缩放刚体质量和主惯量 |
| 质心 | 骨盆局部坐标系 X/Y ±8 mm、Z ±5 mm；用骨盆和躯干的惯性坐标偏移实现，重置时核对整机质心 |
| 关节 | Kp/Kd 逐关节独立 0.80–1.20；力矩上限 0.75–1.00；转子折算惯量 0.80–1.20 |
| 本体反馈 | 逐回合抽 0 或 1 帧（0/20 ms）；延迟关节与 IMU 反馈，不延迟本地保存的上次动作 |
| 噪声 | 角速度 σ 0.025 rad/s；姿态 roll/pitch σ 0.006 rad；关节位置 σ 0.005 rad、速度 σ 0.10 rad/s；另有小幅回合偏置 |
| 机身外扰 | 30% 的采样段中出现一次 50 ms 脉冲，水平 X/Y 各 ±10 N、Z ±2 N，力矩各轴 ±1/1/0.5 N·m |

测量与物理真值分离，参考指令不加延迟。采样和 BPTT 按相同的已到反馈帧生成 Actor 的本体及目标坐标；奖励、Critic 和动力学仍使用当前仿真状态。本体延迟逻辑参考 [Forget-Me-Not T1 deploy](https://github.com/ChRis98Wang/forget-me-not/blob/t1-challenges/forget_me_not/t1/domain.py)；没有引入相机延迟或把视觉误差作为本体误差。Actor 不接收域参数；世界模型单独接收 99 维上下文，并使用逐维 Running Norm。它也不代替真实机器人的位姿估计、电机标定或安全保护。

## 训练

先按 [Q1 README](README.md) 准备本地 MJCF 和 50 Hz NPZ。预先按源动作分训练和验证，不要把同一条源动作切段后混到两边。项目不包含数据、权重或本地机器人模型。训练需同时有 ≥82 帧长片与 2–81 帧短片；短片在真实终点截断 BPTT，不用填充帧作为目标。验证需足够多的独立长片，默认 64 个窗口。

```bash
python pack_q1_states.py --train /path/to/train_npz --eval /path/to/eval_npz --out data/packed
python train_q1_dr.py --data data/packed/long --short-data data/packed/short \
  --wm-kind body_dr --device cuda --mode mix \
  --envs 32 --steps 16 --batch 64 --wm-updates 6 --wm-batch 128 \
  --warmup 60 --iters 8858 --save-every 500 --visible-weight 0.5 --out runs/q1-dr
```

`--iters` 是绝对轮次；`--init` 载入已有 Actor/WM/Critic，并从该轮继续编号，优化器和采样缓存重新建立。如果采样顺序或数据包已变，不要把相同编号当作同一语料遍历位置。新实验目录必须不存在训练记录。每 500 轮和最后一轮原子覆盖 `model.pt`；`dr_resolved.json` 保存首批实际抽样和模型读回。GPU 只负责网络，MuJoCo 采样在 CPU。每轮 32 个窗口为长片 24、短片 8。

## 成对评估

```bash
python eval_q1_hardware.py --checkpoint /path/to/model.pt --data data/packed/long \
  --output /path/to/paired.eval.json --windows 64 --seed 41221
```

标称和弱硬件使用同窗口、同 mask、同前瞻和同随机种子；弱硬件条件锁定 75–85% 峰值力矩且每个窗口有一次外扰。报告可见点误差、2 cm 内命中率、腕踝误差及持续塌落窗口。腕/踝为模型链接原点，不是工具中心或实际脚底点。

## World Model 和遥操 Actor 的接口

- **世界模型 223 维**：57 维状态特征、22 维关节目标误差、45 维几何距离、99 维域上下文。上下文为整机质量、地面摩擦、3 维质心偏移（mm）、4×22 维关节倍率、每控制步实际施加的平均 6 维力/力矩。录入 replay 后，用同一条环境记录拟合 8 步物理并参与 32 步 BPTT。Running Norm 只在真实仿真 rollouts 更新，想象和评测不更新。和 [SuperMimic](https://arxiv.org/abs/2610.28480) 一样把仿真域上下文和 Actor 分开；不同点是这里保留有限时长且显式输入的外力，而不是给根速度做瞬时跳变。
- **Actor 实机接口**：`RobotLocalController.step(gyro_body, gravity_body, joint_q, joint_qd, mode, positions, rotations=None, applied=None)`。只有机身坐标系角速度和单位重力、22 关节角/角速度、前一周期最终下发的 22 个目标角、遥操的 pelvis-local 可见关键点。后续周期必须显式给 `applied`。训练时仿真把参考动作转换成这个局部遥操接口；机上不需要绝对根位置、世界朝向真值、全身目标、地形、世界模型或域参数。机器侧需先标定 IMU 与骨盆轴，遥操端须提供已对齐的局部目标。
- **实时和预览**：`positions` 允许 `[1,K,3]` 单帧，或 `[6,K,3]` 预览；`rotations` 对应 `[1/6,K,3,3]`，也可省略。训练中 25% 片段使用实时单帧，50% 省略目标朝向，不填隐藏点。K 是 `RobotLocalController.names(mode)` 返回的关键点数。必须在 50 Hz 调用并另设设备端限幅、看门狗、急停；未验证实机。
- 新版 `body_dr` 比旧 `body` 的 WM 输入层更宽，不能把旧 WM 当作兼容续训。正式版从零开始，无 `--init`；今后同结构的 `--init` 仍只恢复网络（包含 Running Norm），不恢复优化器。
- `python verify_q1_dr.py` 用两个端点场景检查实际摩擦、质量、质心、外力、力矩限幅、延迟和 Running Norm 更新路径。
