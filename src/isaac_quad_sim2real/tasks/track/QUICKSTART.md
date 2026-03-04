# Track Task 快速开始指南

## 文件位置

- **评估脚本**: `scripts/eval_track_policy.py`
- **环境实现**: `src/isaac_quad_sim2real/tasks/track/config/crazyfile/track_env.py`
- **配置文档**: `src/isaac_quad_sim2real/tasks/track/CONFIG.md`
- **详细文档**: `src/isaac_quad_sim2real/tasks/track/README.md`

## 快速运行

### 方式 1: 基础评估

```bash
cd /home/carlson/wangzimo/AgileFlight_MultiAgent

# 运行评估 (64个并行环境)
python scripts/eval_track_policy.py --num_envs 64
```

### 方式 2: 单环境调试

```bash
# 单个环境便于观察
python scripts/eval_track_policy.py --num_envs 1
```

### 方式 3: 自定义策略路径

```bash
python scripts/eval_track_policy.py \
    --policy_path /path/to/your/trackVer16_policy.pkl \
    --num_envs 64 \
    --max_steps 600
```

### 方式 4: 录制视频

```bash
python scripts/eval_track_policy.py \
    --num_envs 1 \
    --video \
    --video_length 500
```

## 命令行参数

```bash
python scripts/eval_track_policy.py --help
```

主要参数:
- `--num_envs N`: 并行环境数量 (默认: 64)
- `--policy_path PATH`: 策略文件路径 (默认: /home/carlson/wangzimo/trackVer16_policyVer5.pkl)
- `--max_steps N`: 每个episode最大步数 (默认: 600)
- `--video`: 录制视频
- `--video_length N`: 视频长度 (默认: 500)
- `--real_time`: 实时运行模式
- `--headless`: 无头模式运行

## 预期输出

```
================================================================================
Creating Isaac-Track-Crazyflie-v0 environment with 64 parallel environments
================================================================================

Loading TrackVer16 policy from: /home/carlson/wangzimo/trackVer16_policyVer5.pkl
✅ TrackVer16 policy parameters loaded successfully!
   Final loss: 0.123456
   Training epochs: 10000
   Action repeat: 2
   Buffer size: 50

✅ Policy network created:
   Input dimension: 650
   Hidden layers: 128 -> 128
   Output dimension: 7 (action 4 + aux 3)

================================================================================
Starting TrackVer16 Policy Evaluation
================================================================================

Environment info:
  - Number of environments: 64
  - Observation space: (39,)
  - Action space: (4,)
  - Buffer size: 50
  - Action repeat: 2
  - Max steps per episode: 600
  - Policy rate: 50 Hz
  - Sim rate: 100 Hz

Step    0/600: Avg distance:  2.345m, Done:    0/64, FPS: 125.3
Step   50/600: Avg distance:  1.234m, Done:    2/64, FPS: 132.7
...

================================================================================
Evaluation completed!
================================================================================
Total time: 45.23s (0.75 min)
Average FPS: 13.3

Tracking Performance:
  - Average tracking error: 1.234 ± 0.567 m
  - Median tracking error: 1.123 m
  - Min tracking error: 0.234 m
  - Max tracking error: 3.456 m

Episode Statistics (12 completed episodes):
  - Average episode reward: -123.456 ± 45.678
  - Average episode length: 587.3 ± 23.4
================================================================================

Results plot saved to: /tmp/track_eval_results.png
```

## 结果分析

评估完成后会生成:

1. **终端统计信息**
   - 追踪误差 (平均值、中位数、最小值、最大值)
   - Episode奖励和长度
   - FPS性能

2. **可视化图表** (`/tmp/track_eval_results.png`)
   - 追踪误差随时间变化
   - 追踪误差分布直方图
   - Episode奖励曲线
   - Episode长度曲线

## 常见问题

### 1. 找不到策略文件

```
FileNotFoundError: [Errno 2] No such file or directory: '/home/carlson/wangzimo/trackVer16_policyVer5.pkl'
```

**解决**: 指定正确的策略路径
```bash
python scripts/eval_track_policy.py --policy_path /path/to/your/policy.pkl
```

### 2. GPU 内存不足

```
RuntimeError: CUDA out of memory
```

**解决**: 减少并行环境数
```bash
python scripts/eval_track_policy.py --num_envs 16  # 或更小
```

### 3. 导入错误

```
ModuleNotFoundError: No module named 'isaac_quad_sim2real'
```

**解决**: 确保在项目根目录运行
```bash
cd /home/carlson/wangzimo/AgileFlight_MultiAgent
python scripts/eval_track_policy.py
```

## 与 Hover Task 的对比

| 特性 | Hover Task | Track Task |
|------|-----------|-----------|
| 评估脚本 | `scripts/eval_hover_policy.py` | `scripts/eval_track_policy.py` |
| 任务目标 | 悬停在固定点 | 追踪移动目标 |
| 观测维度 | 9 (vel + gravity + pos) | 39 (vel + gravity + target_vel + buffer) |
| 缓冲大小 | N/A | 50 |
| 动作重复 | N/A | 2 |
| Episode长度 | 可变 | 600步 (12秒 @ 50Hz) |

## 下一步

- 查看详细文档: `src/isaac_quad_sim2real/tasks/track/README.md`
- 配置参数说明: `src/isaac_quad_sim2real/tasks/track/CONFIG.md`
- 修改环境: 编辑 `track_env.py` 中的 `TrackEnvCfg` 类
- 自定义轨迹: 修改 `_update_target_trajectory()` 函数
