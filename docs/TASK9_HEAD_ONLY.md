# 任务009：黑桌、仅头部输入、新采100条与一次闭环

任务单：`docs/EXECUTOR_TASK_009.md`。本文件只记录实现层面的改动与契约，不替代任务单。

## 策略输入契约
- `cameras: ['head']`；源序列 = 20×15 空间 token + 1 关节 token + 1 z token = **302×512**；动作输出仍 100×11。
- 任务007/008 保持 `['head','left_wrist']` 的 **602×512**，不得混用索引、配置或 checkpoint。

## 相机与场景
- `configs/task9_scene.yaml` 的 `cameras.enabled: ['head']`，并删除 `wrist_mounts`；`scene.py` 只编译启用的相机，因此 MJCF 与编译模型都不含 `left_wrist_preview`，`mj_name2id` 返回 −1。
- 头部相机仍是 55° 下俯、640×480；桌面 `rgba [0.03,0.03,0.03,1]`；左安装、home、瓶子几何与所有阈值沿用任务007。
- 右腕相机未被启用（任务单允许保留但不采集）；如需恢复，只在 scene 配置里加 `right_wrist` 并同步采集清单。

## 数据格式
- HDF5 `camera_names == ['head']`；只有 `observations/images/head`；仍保留三路录像文件，`observations.mp4` 为 640×480 单路。
- 索引 `cameras` 取自批次清单，`read_index`/`ACTDataset` 依索引取图，不再使用全局常量。

## 入口
- 配置 `configs/task9_{scene,motion,collect,act}.yaml`；入口 `scripts/task9.sh`；中心轨迹 `python -m r1_handover.task9`；黑桌预览 `scripts/preview_task9_scene.py`。
- 流程图：preview → center → preflight（9 点）→ collect（3 条先导 + 100 条）→ approve → train（冒烟 + 26000 更新）→ rollout（final.pt，一次 22 s）。
