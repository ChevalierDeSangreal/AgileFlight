# Track Task for Isaac Lab

这个目录包含了基于 Isaac Lab 的无人机追踪任务实现。

## 概述

Track Task 是一个四旋翼目标追踪任务，使用训练好的神经网络策略控制 Crazyflie 无人机追踪移动目标。

### 主要特性

- **目标追踪**: 无人机追踪在3D空间中做圆周运动的目标
- **神经网络策略**: 使用训练好的MLP策略进行控制
- **动作重复**: 每2个step执行一次新动作(50Hz有效控制频率)
- **历史缓冲**: 维护50步的动作-观测历史用于策略推理
- **完整动力学**: 基于 Crazyflie 的完整四旋翼动力学模型

## 目录结构

```
AgileFlight_MultiAgent/
├── scripts/
│   └── eval_track_policy.py            # Track策略评估脚本
└── src/isaac_quad_sim2real/tasks/track/
    ├── __init__.py                      # 任务包初始化
    ├── config/
    │   ├── __init__.py                  # 配置包初始化
    │   └── crazyfile/
    │       ├── __init__.py              # Gym环境注册
    │       └── track_env.py             # 主环境实现
    ├── README.md                        # 本文档
    └── CONFIG.md                        # 配置文档
```

## 环境配置

### 观测空间 (39维)

1. **机体系速度** (3维): [vx, vy, vz]
2. **机体系重力方向** (3维): [gx, gy, gz]
3. **机体系目标速度** (3维): [tvx, tvy, tvz]
4. **动作-观测缓冲** (30维): 历史信息的压缩表示

### 动作空间 (4维)

1. **归一化推力**: [-1, 1] → 实际推力范围
2. **Roll rate**: [-1, 1] → 角速度命令
3. **Pitch rate**: [-1, 1] → 角速度命令
4. **Yaw rate**: [-1, 1] → 角速度命令

### 追踪任务参数

根据 `train_trackVer16.py` 配置:

- **目标高度**: 2.0m
- **初始距离**: 0.5~1.5m (随机)
- **目标最大速度**: 2.0 m/s
- **目标最大加速度**: 3.0 m/s²
- **重置距离**: 100.0m (超出此距离重置)
- **最大速度**: 20.0 m/s (无人机速度限制)

### 控制参数

- **仿真频率**: 100 Hz
- **策略频率**: 50 Hz (action_repeat=2)
- **PID频率**: 100 Hz
- **Episode长度**: 12秒 (600步 @ 50Hz)

## 模型结构

### 神经网络架构

基于 `train_trackVer16.py` 的实现:

```
输入: buffer_size × (obs_dim + action_dim) = 50 × (9 + 4) = 650
       ↓
     Dense(128) + ReLU
       ↓
     Dense(128) + ReLU
       ↓
     Dense(7)
       ↓
输出: action(4) + aux_output(3)
```

- **输入维度**: 650 (50步历史 × 13维特征)
- **隐藏层**: 2层，每层128个神经元
- **输出维度**: 7 (4个动作 + 3个辅助输出)
- **初始化**: variance scaling (scale=0.2)

### 策略权重

使用训练好的模型权重: `trackVer16_policyVer5.pkl`

权重文件位置: `/home/carlson/wangzimo/trackVer16_policyVer5.pkl`

## 使用方法

### 1. 安装依赖

确保已安装以下依赖:

```bash
# Isaac Lab
# JAX (用于策略推理)
pip install jax jaxlib
pip install flax optax

# Gymnasium
pip install gymnasium
```

### 2. 运行评估脚本

```bash
cd /home/carlson/wangzimo/AgileFlight_MultiAgent

# 基础评估(64个并行环境)
python scripts/eval_track_policy.py --num_envs 64

# 单环境评估(方便调试)
python scripts/eval_track_policy.py --num_envs 1

# 指定策略文件
python scripts/eval_track_policy.py \
    --policy_path /path/to/your/policy.pkl \
    --num_envs 64 \
    --max_steps 600

# 录制视频
python scripts/eval_track_policy.py \
    --num_envs 1 \
    --video \
    --video_length 500

# 实时运行(降低速度以匹配真实时间)
python scripts/eval_track_policy.py \
    --num_envs 1 \
    --real_time

# 查看所有选项
python scripts/eval_track_policy.py --help
```

### 3. 在代码中使用环境

```python
import gymnasium as gym
from isaaclab_tasks.utils import parse_env_cfg

# 创建环境
env_cfg = parse_env_cfg("Isaac-Track-Crazyflie-v0", num_envs=64)
env = gym.make("Isaac-Track-Crazyflie-v0", cfg=env_cfg)

# 重置环境
obs_dict, info = env.reset()
obs = obs_dict["policy"]

# 运行仿真
import torch
for _ in range(600):
    action = torch.zeros((env.unwrapped.num_envs, 4), device=env.device)
    obs_dict, reward, terminated, truncated, info = env.step(action)
    obs = obs_dict["policy"]

env.close()
```

### 4. 自定义配置

修改 `track_env.py` 中的 `TrackEnvCfg` 类来自定义环境参数:

```python
@configclass
class TrackEnvCfg(DirectRLEnvCfg):
    # 修改目标参数
    target_height = 2.5  # 改变目标高度
    target_speed_max = 3.0  # 改变目标最大速度
    
    # 修改缓冲参数
    action_repeat = 3  # 改变动作重复次数
    buffer_size = 100  # 改变缓冲大小
    
    # 修改策略模型路径
    policy_model_path = "/path/to/your/policy.pkl"
```

## 技术细节

### 动作重复机制

为了匹配训练时的50Hz控制频率,环境实现了动作重复机制:

- 每 `action_repeat=2` 步才请求新的策略动作
- 在重复期间使用相同的动作
- 这样100Hz仿真 → 50Hz有效控制

### 历史缓冲

环境维护一个大小为50的动作-观测历史缓冲:

- 每步存储: [action(4), velocity(3), gravity(3), target_vel(3)] = 13维
- 总缓冲大小: 50 × 13 = 650维
- 观测中使用最后30维作为压缩表示

### 目标轨迹生成

当前实现了简单的圆周运动轨迹:

- 半径: 2.0m
- 高度: 固定在 `target_height`
- 角速度: 根据 `target_speed` 计算

可以扩展为更复杂的轨迹(例如8字形、螺旋等)。

## 与训练代码的对应关系

本环境实现基于以下训练代码:

- **训练脚本**: `Aquila/aquila/scripts/train_trackVer16.py`
- **环境实现**: `Aquila/aquila/envs/target_trackVer16.py`
- **算法实现**: `Aquila/aquila/algos/bpttVer2.py`

### 主要对应关系

| 训练代码 | Isaac Lab实现 | 说明 |
|---------|--------------|------|
| `TrackEnvVer16` | `TrackEnv` | 环境类 |
| `buffer_size=50` | `cfg.buffer_size=50` | 缓冲大小 |
| `action_repeat=2` | `cfg.action_repeat=2` | 动作重复 |
| `MLP([650, 128, 128, 7])` | 相同网络结构 | 策略网络 |
| `max_steps=600` | `episode_length_s=12.0` | Episode长度 |

## 参考文件

实现参考了以下文件:

1. **Hover Task**: `AgileFlight_MultiAgent/src/isaac_quad_sim2real/tasks/hover/config/crazyfile/hover_env.py`
   - 环境结构和接口设计
   - Crazyflie动力学实现
   - PID控制器实现

2. **RealFlight Track**: `RealFlight/src/track_test/`
   - 目标追踪的ROS2实现
   - TFLite模型部署方案
   - 真实飞行的参数调优

3. **Aquila Training**: `Aquila/aquila/scripts/train_trackVer16.py`
   - 模型结构定义
   - 训练参数配置
   - 缓冲和动作重复机制

## 注意事项

1. **模型路径**: 确保 `policy_model_path` 指向正确的权重文件
2. **JAX设备**: 策略推理使用JAX,确保正确配置CUDA设备
3. **观测维度**: 如果修改缓冲大小,需要相应调整观测空间维度
4. **动作重复**: 修改 `action_repeat` 会影响有效控制频率
5. **目标轨迹**: 当前使用简单圆周运动,可根据需要扩展

## 故障排查

### 找不到策略文件

```
FileNotFoundError: Policy model not found: /home/carlson/wangzimo/trackVer16_policyVer5.pkl
```

**解决方案**: 检查文件是否存在,或修改 `policy_model_path` 配置

### JAX导入错误

```
ImportError: cannot import name 'MLP' from 'isaac_quad_sim2real.utils.mlp'
```

**解决方案**: 确保 `utils/mlp.py` 已正确实现JAX版本的MLP

### 观测维度不匹配

```
RuntimeError: Expected observation space (39,), got (XXX,)
```

**解决方案**: 检查 `buffer_size` 和观测空间配置是否一致

## 未来改进

- [ ] 实现更复杂的目标轨迹(8字形、螺旋等)
- [ ] 添加多目标追踪支持
- [ ] 集成在线策略更新
- [ ] 添加域随机化支持
- [ ] 实现Sim2Real迁移优化

## 许可证

BSD-3-Clause License (与 Isaac Lab 一致)
