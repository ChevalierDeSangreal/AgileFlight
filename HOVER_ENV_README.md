# AgileFlight 悬停环境 (Hover Environment)

本项目为 AgileFlight MultiAgent 添加了一个新的单智能体悬停环境，用于评估从 HoverVer2 训练的策略。

## 概述

### 新增内容

1. **悬停环境** (`src/isaac_quad_sim2real/tasks/hover/`)
   - 基于 Isaac Lab DirectRLEnv 实现
   - 使用与 HoverVer2 相同的观测空间 (9维)
   - 实现与 HoverVer2 相匹配的奖励函数
   - 支持参数随机化和批量并行模拟

2. **评估脚本** (`scripts/eval_hover_policy.py`)
   - 加载 HoverVer2 训练的 JAX/Flax 策略
   - 在 Isaac Lab 物理引擎中评估性能
   - 支持多环境并行评估
   - 自动处理观测归一化和动作缓冲区

## 环境详情

### 观测空间 (9维)

与 HoverVer2 完全一致：

```python
observation = [
    velocity_body_x,      # 机体坐标系速度 X (m/s)
    velocity_body_y,      # 机体坐标系速度 Y (m/s)
    velocity_body_z,      # 机体坐标系速度 Z (m/s)
    gravity_body_x,       # 机体坐标系重力方向 X
    gravity_body_y,       # 机体坐标系重力方向 Y
    gravity_body_z,       # 机体坐标系重力方向 Z
    rel_pos_body_x,       # 到目标的相对位置 X (m)
    rel_pos_body_y,       # 到目标的相对位置 Y (m)
    rel_pos_body_z,       # 到目标的相对位置 Z (m)
]
```

### 动作空间 (4维)

归一化到 `[-1, 1]` 范围:

```python
action = [
    thrust_normalized,    # 推力（归一化）
    omega_x_normalized,   # 绕X轴角速度（归一化）
    omega_y_normalized,   # 绕Y轴角速度（归一化）
    omega_z_normalized,   # 绕Z轴角速度（归一化）
]
```

### 奖励函数

与 HoverVer2 保持一致的奖励设计：

```python
total_loss = (
    10 * position_loss +      # 水平位置损失（高权重）
    100 * height_loss +        # 高度损失（最高权重）
    5 * velocity_loss +       # 速度损失（高权重）
    10 * orientation_loss +   # 姿态损失（中等权重）
    80 * angular_vel_loss +   # 角速度损失（低权重）
    80 * action_smoothness_loss  # 动作平滑损失（低权重）
)

reward = -total_loss
```

**零惩罚区间**:
- 位置误差 < 10cm: 损失为0
- 高度误差 < 10cm: 损失为0
- 速度 < 0.1m/s: 损失为0

### 初始化条件

与 HoverVer2 训练时一致的随机化：

- **位置**: 目标位置周围 0.5m 半径球内均匀分布
- **速度**: 随机方向，幅值 0~0.5 m/s
- **姿态**: Roll/Pitch ±30°, Yaw ±180°
- **角速度**: 初始化为 0

### 终止条件

- 距离目标超过 10m
- 高度低于 0.1m (撞地)
- 达到最大步数 (1000步 @ 50Hz = 20秒)

## 使用方法

### 1. 基础评估

```bash
cd /home/core/wangzimo/AgileFlight_MultiAgent

# 使用默认策略评估
python scripts/eval_hover_policy.py

# 指定策略文件
python scripts/eval_hover_policy.py \
    --policy_path /path/to/your/hoverVer2_policy.pkl \
    --num_envs 64
```

### 2. 录制视频

```bash
python scripts/eval_hover_policy.py \
    --video \
    --video_length 500 \
    --num_envs 1 \
    --headless
```

### 3. 实时可视化

```bash
python scripts/eval_hover_policy.py \
    --num_envs 1 \
    --real_time
```

### 4. 无头模式 (服务器)

```bash
python scripts/eval_hover_policy.py \
    --headless \
    --num_envs 256
```

## 命令行参数

### 评估脚本参数

- `--policy_path`: HoverVer2 策略文件路径 (默认: `Aquila/aquila/param/hoverVer2_policy.pkl`)
- `--num_envs`: 并行环境数量 (默认: 64)
- `--max_steps`: 每个episode最大步数 (默认: 2000)
- `--video`: 启用视频录制
- `--video_length`: 视频长度（步数）(默认: 500)
- `--real_time`: 实时运行模式

### Isaac Lab 参数

- `--headless`: 无头模式运行
- `--device`: 设备选择 (`cuda` 或 `cpu`)
- `--num_envs`: 环境数量

## 环境配置

环境配置位于 `src/isaac_quad_sim2real/tasks/hover/config/crazyflie/hover_env.py`

关键参数：

```python
class HoverEnvCfg(DirectRLEnvCfg):
    episode_length_s = 20.0          # Episode时长
    decimation = 10                   # 仿真频率/策略频率 (500Hz/50Hz)
    hover_height = 2.0                # 悬停目标高度 (m)
    init_pos_range = 0.5              # 初始位置范围 (m)
    max_distance = 10.0               # 最大允许距离 (m)
    
    # 电机动力学参数
    tau_m = 0.005                     # 电机时间常数 (s)
    thrust_to_weight_min = 3.8        # 最小推重比
    thrust_to_weight_max = 4.1        # 最大推重比
```

## 技术实现细节

### 1. 动力学模型

环境使用 **完整的电机动力学模型**:

```
电机转速 → 推力/力矩 → 施加到刚体 → 物理仿真
```

- 一阶电机动力学: `τ_m * dω/dt = ω_des - ω`
- 电机混合矩阵: `[T, Mx, My, Mz] = f_to_TM @ [f1, f2, f3, f4]`
- Isaac Lab 物理引擎提供高保真度仿真

### 2. 坐标系

**World Frame (Isaac Lab)**:
- X: 前 (Forward)
- Y: 左 (Left)
- Z: 上 (Up)

**Body Frame**:
- X: 前 (Forward)
- Y: 左 (Left)
- Z: 上 (Up)

**注意**: 环境内部自动处理与 HoverVer2 NED 坐标系的转换。

### 3. 观测归一化

```python
obs_normalized = 2.0 * (obs - obs_min) / (obs_max - obs_min) - 1.0
```

观测范围:
- 速度: `[-20, 20]` m/s
- 重力方向: `[-1, 1]` (单位向量)
- 相对位置: `[-100, 100]` m

### 4. 推理流程

与训练时保持完全一致:

```python
# 1. 维护动作-观测缓冲区 (50个历史记录)
buffer = [(action_0, obs_0), ..., (action_49, obs_49)]

# 2. 每2步获取新动作 (action repeat)
if step % 2 == 0:
    # 添加空动作
    buffer.append((zeros, current_obs))
    # 推理
    new_action = policy(buffer.flatten())
    # 更新缓冲区
    buffer[-1] = (new_action, current_obs)

# 3. 执行动作
env.step(new_action)
```

## 性能对比

### HoverVer2 (训练环境)
- 简化动力学模型
- JAX 加速
- 单环境延迟: ~1ms

### AgileFlight Hover (评估环境)
- 完整电机动力学
- Isaac Lab 物理引擎
- 批量模拟: 64环境 @ 50Hz 实时

### 预期差异

由于动力学模型差异，策略在新环境中的表现可能略有不同:

- ✅ **位置控制**: 应该保持良好
- ⚠️ **响应速度**: 可能略慢（真实电机延迟）
- ⚠️ **稳定性**: 可能有小幅振荡（模型不匹配）

## 调试和开发

### 查看环境状态

在评估过程中，可以通过 info 字典获取额外信息:

```python
obs, reward, terminated, truncated, info = env.step(action)
# info 包含环境内部状态
```

### 修改奖励函数

编辑 `hover_env.py` 中的 `_get_rewards()` 方法：

```python
def _get_rewards(self) -> torch.Tensor:
    # 自定义奖励计算
    total_loss = (
        w1 * position_loss +
        w2 * height_loss +
        ...
    )
    return -total_loss
```

### 修改初始化分布

编辑 `hover_env.py` 中的 `_reset_idx()` 方法：

```python
def _reset_idx(self, env_ids):
    # 自定义初始化逻辑
    init_pos = ...  # 自定义位置
    init_vel = ...  # 自定义速度
    ...
```

## 故障排除

### 1. 导入错误

确保路径正确添加:

```bash
export PYTHONPATH=$PYTHONPATH:/path/to/AgileFlight_MultiAgent
export PYTHONPATH=$PYTHONPATH:/path/to/Aquila
```

### 2. CUDA 内存不足

减少并行环境数量:

```bash
python scripts/eval_hover_policy.py --num_envs 16
```

### 3. 策略文件不存在

检查策略路径:

```bash
ls Aquila/aquila/param/hoverVer2_policy.pkl
# 或
python scripts/eval_hover_policy.py --policy_path /absolute/path/to/policy.pkl
```

### 4. 环境未注册

确保导入了任务模块:

```python
import src.isaac_quad_sim2real.tasks  # 自动注册所有环境
```

### 5. 性能差

- 检查 GPU 是否可用: `nvidia-smi`
- 启用 Fabric: `--use_fabric` (默认已启用)
- 增加批量大小: `--num_envs 256`

## 文件结构

```
AgileFlight_MultiAgent/
├── src/isaac_quad_sim2real/tasks/
│   └── hover/                           # 新增悬停任务
│       ├── __init__.py
│       └── config/
│           ├── __init__.py
│           └── crazyflie/
│               ├── __init__.py
│               └── hover_env.py         # 主环境实现
├── scripts/
│   └── eval_hover_policy.py             # 评估脚本
└── HOVER_ENV_README.md                  # 本文档
```

## 下一步

1. **Fine-tuning**: 在 AgileFlight 环境中继续训练以适应新动力学
2. **Domain Randomization**: 添加质量、推力等参数的随机化
3. **实机部署**: 将策略部署到真实 Crazyflie 无人机
4. **多任务**: 扩展到轨迹跟踪、避障等任务

## 引用

如果使用本环境，请引用：

- **AgileFlight**: Song, Y., et al. "Learning High-Speed Flight in the Wild." Science Robotics (2023).
- **Isaac Lab**: NVIDIA Isaac Lab Documentation
- **HoverVer2/Aquila**: [Your training framework]

## License

遵循 AgileFlight 的 BSD-3-Clause 许可证。

