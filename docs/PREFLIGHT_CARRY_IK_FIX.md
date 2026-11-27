# 任务005 预检修复：圆盘 +Y 边缘的携带姿态

## 失败现象

本机按半径 2 cm 圆盘做 9 点预检，8/9 通过。失败点 `offset=[0,+0.02]`（机器人左侧最远端）在
`carry_robot_left_5cm` 阶段报：

```
InfeasiblePose: left unreachable: point=[0.31093308, 0.06743175, 0.88997075],
position_error_m=0.0018257, axis_error=0.050188
```

位置误差只有 1.8 mm，障碍是手 Y 轴方向误差 0.0502 rad，恰好越过 `ArmIK` 的 0.05 rad 验收线；
这是 5 自由度手臂在该点满伸时的姿态极限，不是阈值设置问题。

## 排查（只读 IK 求解，不改仿真）

在服务器真实 5 自由度、原 0.002 m / 0.05 rad 阈值下扫描携带点（seed 为共同 home，offset 用
`left_offset_in_hand`）：

| 携带终点改动 | tilt 0.2 | 0.25 | 0.3 | 0.35 |
|---|---|---|---|---|
| 原样（平移 5 cm，同高度） | 0.0587 | 0.0542 | 0.0510 | ok |
| 低 2 mm | 0.0525 | ok | ok | ok |
| 低 4 mm | ok | ok | ok | ok |
| 低 6 mm | ok | ok | ok | ok |

半径 2 cm 圆盘内 400 个按面积均匀采样点，用与教师相同的光轴（携带 `[0,-0.3,-1]`、放桌 `[0,0,-1]`）
复算：抬升点 0 失败、携带点 0 失败、放桌点 0 失败。

## 修改

- `configs/task2_left_five_finger.yaml`：`motion.carry_drop_m: 0.006`
- `src/r1_handover/pick_place.py`：携带终点由 `high+[0, dy, 0]` 改为 `high+[0, dy, -carry_drop_m]`，
  并校验 `0 <= drop < lift_height`
- `tests/test_task_motion.py`：断言横向仍是 5 cm、drop ≤ 1 cm、抬升预算仍 ≥ 3 cm

横向位移仍是 5 cm（`robot_leftward_motion` 的 dx 容差 2 cm 未用上），五指抓握、瓶身直立、
抬升≥2.5 cm、瓶底离桌≥1.5 cm、放桌/松手阈值都没改。携带时瓶底离桌仍约 24 mm（检查要求 >10 mm）。
源码变化后旧 preflight 的 `source_hashes` 自动失效，必须重新做 9 点预检，旧记录不得复用。
