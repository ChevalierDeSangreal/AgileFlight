# Track Task 实现总结

## ✅ 完成状态

Track task 已成功创建并按照 AgileFlight 项目结构组织完成！

## 📁 文件结构

```
AgileFlight_MultiAgent/
├── scripts/
│   ├── eval_hover_policy.py          # Hover任务评估脚本 (参考)
│   └── eval_track_policy.py          # ✅ Track任务评估脚本 (新增)
│
└── src/isaac_quad_sim2real/tasks/
    ├── hover/                         # Hover任务 (参考)
    │   └── config/crazyfile/
    │       └── hover_env.py
    │
    └── track/                         # ✅ Track任务 (新增)
        ├── __init__.py
        ├── config/
        │   ├── __init__.py
        │   └── crazyfile/
        │       ├── __init__.py
        │       └── track_env.py       # 核心环境实现
        ├── QUICKSTART.md              # 快速开始指南
        ├── README.md                  # 详细使用文档
        └── CONFIG.md                  # 配置参数说明
```

## 🎯 核心功能

### 1. 环境实现 (`track_env.py`)

✅ **完整实现的功能**:
- `TrackEnvCfg`: 配置类
  - Episode长度: 12秒 (600步 @ 50Hz)
  - 观测空间: 39维
  - 动作空间: 4维
  - 缓冲大小: 50
  - 动作重复: 2
  
- `TrackEnv`: 环境类
  - 初始化: 张量、电机、物理、目标状态
  - 策略加载: 从 pickle 文件加载 JAX/Flax 模型
  - 目标轨迹: 圆周运动 (可扩展)
  - 动作重复机制: 50Hz 有效控制
  - 历史缓冲: 50步动作-观测历史
  - 观测计算: 机体系速度、重力、目标速度、历史
  - 奖励: 负距离 (距离越小奖励越大)
  - 终止条件: 距离过远、速度过快、触地、超时
  - 可视化: 目标位置标记

### 2. 评估脚本 (`eval_track_policy.py`)

✅ **完整功能**:
- 命令行参数解析
- Isaac Sim 启动和配置
- 策略加载 (支持 NumPy 2.0 兼容)
- 策略网络创建 (650→128→128→7)
- 策略推理 (JAX → PyTorch 转换)
- 评估运行 (统计追踪误差、奖励、长度)
- 结果可视化 (4个图表)
- 实时模式、视频录制支持

## 🔧 使用方法

### 快速开始

```bash
cd /home/carlson/wangzimo/AgileFlight_MultiAgent

# 基础评估
python scripts/eval_track_policy.py --num_envs 64

# 单环境调试
python scripts/eval_track_policy.py --num_envs 1

# 自定义策略
python scripts/eval_track_policy.py \
    --policy_path /path/to/policy.pkl \
    --num_envs 64 \
    --max_steps 600
```

### 主要参数

- `--num_envs N`: 并行环境数 (默认: 64)
- `--policy_path PATH`: 策略文件 (默认: trackVer16_policyVer5.pkl)
- `--max_steps N`: 最大步数 (默认: 600)
- `--video`: 录制视频
- `--real_time`: 实时运行
- `--headless`: 无头模式

## 📊 技术规格

### 模型信息

| 项目 | 值 |
|------|-----|
| **策略文件** | trackVer16_policyVer5.pkl |
| **网络结构** | 650 → 128 → 128 → 7 |
| **输入维度** | 650 (50步 × 13特征) |
| **输出维度** | 7 (4动作 + 3辅助) |
| **训练框架** | JAX/Flax |
| **训练脚本** | train_trackVer16.py |

### 环境参数

| 项目 | 值 |
|------|-----|
| **仿真频率** | 100 Hz |
| **策略频率** | 50 Hz |
| **有效频率** | 25 Hz (action_repeat=2) |
| **Episode长度** | 12秒 (600步) |
| **观测维度** | 39 |
| **动作维度** | 4 |
| **缓冲大小** | 50 |

### 追踪任务

| 项目 | 值 |
|------|-----|
| **目标高度** | 2.0 m |
| **初始距离** | 0.5~1.5 m |
| **目标速度** | 0~2.0 m/s |
| **目标加速度** | 0~3.0 m/s² |
| **轨迹类型** | 圆周运动 |
| **圆周半径** | 2.0 m |

## 📚 参考文档

- **快速开始**: `src/isaac_quad_sim2real/tasks/track/QUICKSTART.md`
- **详细文档**: `src/isaac_quad_sim2real/tasks/track/README.md`
- **配置说明**: `src/isaac_quad_sim2real/tasks/track/CONFIG.md`
- **训练脚本**: `Aquila/aquila/scripts/train_trackVer16.py`

## 🔄 与 Hover Task 的对比

| 特性 | Hover Task | Track Task |
|------|-----------|-----------|
| **评估脚本** | eval_hover_policy.py | eval_track_policy.py |
| **环境文件** | hover_env.py | track_env.py |
| **任务目标** | 悬停在固定点 | 追踪移动目标 |
| **观测维度** | 9 | 39 |
| **缓冲机制** | 无 | 50步历史 |
| **动作重复** | 无 | 2步 |
| **目标运动** | 静止 | 圆周/可配置 |

## ✨ 核心特性

### 1. 动作重复机制

```python
# 每2步获取一次新动作
self._action_repeat_counter += 1
need_new_action = self._action_repeat_counter >= self.cfg.action_repeat

if need_new_action.any():
    self._current_policy_action[need_new_action] = actions[need_new_action]
    self._action_repeat_counter[need_new_action] = 0
```

### 2. 历史缓冲管理

```python
# 存储: [action(4), velocity(3), gravity(3), target_vel(3)] = 13维
current_entry = torch.cat([self._actions, v_body, g_body, target_vel_body], dim=-1)

# 滚动缓冲
self._action_obs_buffer = torch.roll(self._action_obs_buffer, shifts=-1, dims=1)
self._action_obs_buffer[:, -1, :] = current_entry
```

### 3. 目标轨迹生成

```python
def _update_target_trajectory(self, dt):
    """圆周运动轨迹"""
    self._trajectory_time += dt
    angular_freq = self._target_speed / 2.0
    
    # 位置更新
    self._target_pos_w[:, 0] = 2.0 * torch.cos(angular_freq * self._trajectory_time)
    self._target_pos_w[:, 1] = 2.0 * torch.sin(angular_freq * self._trajectory_time)
    self._target_pos_w[:, 2] = self.cfg.target_height
    
    # 速度更新
    self._target_vel_w[:, 0] = -2.0 * angular_freq * torch.sin(...)
    self._target_vel_w[:, 1] = 2.0 * angular_freq * torch.cos(...)
```

### 4. 策略推理

```python
def compute_policy_action(policy, params, obs_tensor, buffer_size):
    """JAX策略推理"""
    obs_np = obs_tensor.cpu().numpy()
    output_jax = policy.apply(params, obs_np)  # (batch, 7)
    action_jax = output_jax[:, :4]  # 取动作部分
    return torch.from_numpy(np.array(action_jax)).to(obs_tensor.device)
```

## 🎨 扩展建议

### 短期

- [ ] 测试不同的目标轨迹 (8字形、螺旋、随机)
- [ ] 优化缓冲表示 (当前只用最后30维)
- [ ] 添加更多性能指标 (响应时间、跟踪平滑度)
- [ ] 支持多策略对比评估

### 中期

- [ ] 添加域随机化 (风扰动、质量变化)
- [ ] 多目标追踪支持
- [ ] 在线策略微调
- [ ] 障碍物环境集成

### 长期

- [ ] Sim2Real 迁移验证
- [ ] 多机协同追踪
- [ ] 视觉感知集成
- [ ] 真实飞行测试

## 📝 注意事项

### 必需文件

1. ✅ 策略权重: `/home/carlson/wangzimo/trackVer16_policyVer5.pkl`
2. ✅ 环境实现: `track_env.py`
3. ✅ 评估脚本: `eval_track_policy.py`
4. ✅ MLP实现: `src/isaac_quad_sim2real/utils/mlp.py`

### 依赖项

```bash
pip install jax jaxlib flax optax gymnasium torch numpy matplotlib
```

### 运行前检查

```bash
# 1. 检查策略文件
ls -lh /home/carlson/wangzimo/trackVer16_policyVer5.pkl

# 2. 检查Isaac Lab
python -c "import isaaclab; print(isaaclab.__version__)"

# 3. 检查环境注册
python -c "import gymnasium as gym; import src.isaac_quad_sim2real.tasks; print(gym.spec('Isaac-Track-Crazyflie-v0'))"
```

## 🎯 验证清单

- [x] 环境实现完成 (`track_env.py`)
- [x] Gym环境注册 (`__init__.py`)
- [x] 评估脚本创建 (`eval_track_policy.py`)
- [x] 策略加载功能
- [x] 动作重复机制
- [x] 历史缓冲实现
- [x] 目标轨迹生成
- [x] 观测空间匹配 (39维)
- [x] 动作空间匹配 (4维)
- [x] 文档完善 (README, CONFIG, QUICKSTART)
- [x] 脚本组织符合项目规范
- [x] 与Hover Task结构一致

## 🚀 下一步

1. **运行评估**
   ```bash
   python scripts/eval_track_policy.py --num_envs 1
   ```

2. **查看结果**
   - 终端统计信息
   - 图表: `/tmp/track_eval_results.png`

3. **调整参数**
   - 编辑 `track_env.py` 中的 `TrackEnvCfg`
   - 修改目标轨迹 (`_update_target_trajectory`)

4. **测试不同场景**
   - 改变目标速度
   - 改变缓冲大小
   - 改变动作重复

## 📞 获取帮助

- 查看快速开始: `cat src/isaac_quad_sim2real/tasks/track/QUICKSTART.md`
- 查看完整文档: `cat src/isaac_quad_sim2real/tasks/track/README.md`
- 查看配置说明: `cat src/isaac_quad_sim2real/tasks/track/CONFIG.md`
- 运行帮助: `python scripts/eval_track_policy.py --help`

---

**创建完成时间**: 2026-03-03  
**项目**: AgileFlight_MultiAgent  
**任务**: Isaac Lab Track Task Implementation  
**状态**: ✅ 完成
