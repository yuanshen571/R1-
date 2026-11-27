# R1 专业版 F + O6：MuJoCo 左手五指抓取与搬放

**当前任务二已修订：绿色瓶子放在机器人正前方中线，左手五指抓握、抬起，向机器人右侧移动约 5 cm，再放下。右手不参与。** 旧双手交接任务已取消，历史代码和结果保留。

用户已确认任务二录像可以使用。当前最新入口是 **[任务单 003：100 条无触觉示例](docs/EXECUTOR_TASK_003.md)**，数据格式见 [采集规格](docs/DATASET_SPEC.md)。沿用已通过动作，准备三路 RGB 25 fps、左侧 11 维状态/动作 50 Hz 的仿真示例；不加入触觉训练观测、不训练 ACT、不部署实机。服务器仍交给执行 AI 运行。

```bash
cd /home/yang/ACT/R1-
MUJOCO_GL=egl bash scripts/task3.sh
```

任务三每次新建 `/home/yang/ACT/outputs/r1-handover/phase3-vision/batch_<UTC时间戳>/`。目标 100 条物理、数据与录像检查通过的候选示例；整条划分 80/10/10，人工审核前不自动作为训练集。首批瓶子初始位置在基准点附近前后 ±3 mm、左右 ±5 mm 变化，手臂初始姿态固定；这是局部范围的学习基线，不声称覆盖厘米级摆放误差。较大范围的边界测试有不可达，结果保留。失败不计入 100 条，保留诊断；支持原批次断点续采。无需增加依赖或新建环境。

[任务单 002 修订版](docs/EXECUTOR_TASK_002.md)仍用于单次动作检查。动作、握法方向、坐标与暂定参数见 [新版设计说明](docs/TASK2_LEFT_FIVE_FINGER.md)。

```bash
cd /home/yang/ACT/R1-
bash scripts/setup.sh
MUJOCO_GL=egl bash scripts/task2.sh
```

已克隆的仓库先检查本地差异，干净时 `git pull --ff-only`，不要覆盖执行 AI 的已有修复。完整步骤以任务单为准。

输出到 `/home/yang/ACT/outputs/r1-handover/phase2-left-five-finger/run_<UTC时间戳>/`，每次新建目录。包含整体、五指抓握近景、相机/接触力观察三段 MP4，默认 25 fps；同时保留阶段检查、50 Hz 原始轨迹、实际配置与来源记录。失败运行也保留。

![新版左手五指抓握、抬起、右移与最终放下](docs/previews/task2_left/stages.png)

握法方向改成拇指/食指侧在上、小指侧在下，并验证五指实际接触与拇指对握。物理通过仍需用户观看录像确认，`human_accepted` 与 `dataset_eligible` 不自动置为 true。

## 本地与服务器

[新版本地检查](docs/LOCAL_VALIDATION_TASK2_LEFT.md)是在用户运行 Codex 的电脑上完成的，不是服务器 RTX 3090 或实体机器人验收。服务器仍由用户的执行 AI 独立复现。所有服务器代码、环境、缓存和输出继续放在 `/home/yang/ACT` 下。

## 共享 uv 环境

- Python 3.11；依赖由 `pyproject.toml` 和 `uv.lock` 统一管理。
- 服务器唯一共享环境：`/home/yang/ACT/envs/r1-shared`。兼容实验继续调用它，不为每个实验新建环境。
- `scripts/setup.sh` 对无项目标记的已有环境会停止，不清空目录；增量同步保留已有其他包。
- 新版不新增依赖。原有 `imageio-ffmpeg` 负责 MP4 编码，MuJoCo 版本仍为 3.3.7。
- 本机验证环境与服务器环境相互独立；不会把依赖安装到系统 Python。

## 模型和限制

R1 使用宇树官方单臂 5 自由度模型；O6 使用对应左右官方 URDF、六个主动通道和五个远端联动关系。版本与逐文件校验值见 `configs/models.lock.json`。当前任务只改变左臂、左手动作目标；右手模型是原场景保留的未来装配显示，本任务不要求实机安装右 O6。

安装偏移、腕部惯量、关节零位、控制映射与相机仍待实机校准。接触输出是 MuJoCo 法向力，不是真实 O6 触觉阵列。瓶子用等效圆柱碰撞体，没有复刻瓶盖、瓶肩或塑料形变；支架只由固定基座代表。不能把当前仿真轨迹直接作为实体动作指令。

## 历史场景与结果

- [任务单 001：环境搭建](docs/EXECUTOR_TASK_001.md)、[场景参数依据](docs/SCENE_SPEC.md)。`scripts/run.sh` 仍用于任务一的静态场景检查。
- [旧双手任务单（已停用）](docs/EXECUTOR_TASK_002_HANDOVER_ARCHIVED.md)、[旧交接本地结果](docs/LOCAL_VALIDATION_TASK2.md)。
- `configs/scene.yaml` 保留任务一旧左侧瓶位；新版执行时通过配置生成中线瓶位和新初始姿态，不能把旧预览图当成新版任务场景。

第三方来源与许可见 [THIRD_PARTY.md](THIRD_PARTY.md)。仓库不包含实体机器人连接代码或登录凭据。
