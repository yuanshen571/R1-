# R1 专业版 F + O6：MuJoCo 左手五指抓取与搬放

**最新任务：左手五指抓瓶、抬起，向机器人自身左侧移动约5cm，再放下。** 动作规划与独立评分同步改为世界+Y；原100条向右数据、模型和录像保留为历史，不直接作为新任务的正确示例。当前只修改与小规模检查，不批量采集/重训。见 [向左任务更新](docs/LEFTWARD_TASK_UPDATE.md)。

**当前场景：瓶子中心距近侧桌边12cm、机器人中线，头部相机俯视55°。** 用户已重新确定距离，旧基准是15cm/30°；见 [新距离与头部预览](docs/SCENE_12CM_HEAD_VIEW.md)。只完成预览与小规模物理检查，原100条数据和模型未改写，不自动重采/重训。

**最新：用户确认镜头位置可保留，但旧腕部光轴朝掌外不对，应由腕部看向手指。参考实拍来自右手。当前只修正方向、导出预览，不自动重新处理100条数据或重训。** 见 [腕部朝向更正](docs/WRIST_CAMERA_FORWARD.md)。

**当前任务二已修订：绿色瓶子放在机器人正前方中线，左手五指抓握、抬起，向机器人左侧移动约 5 cm，再放下。右手不参与。** 旧双手交接任务已取消，历史代码和结果保留。

**历史训练记录，当前不重复执行：** 用户曾确认旧向右任务100条示例的技术复核和人工审核通过。历史入口是 **[任务单 004：全部100条训练ACT，独立运行一次并留录像](docs/EXECUTOR_TASK_004.md)**，方案见 [ACT训练说明](docs/ACT_TRAINING.md)。输入仅头部、左腕两路RGB和左侧11维实际关节位置；不加入右腕图像或触觉。100条全部训练，不保留验证/测试集；这是一次效果检查，不是独立测试集成功率。服务器仍由执行AI运行，本机检查见 [任务四本机验证](docs/LOCAL_VALIDATION_TASK4.md)。

```bash
cd /home/yang/ACT/R1-
bash scripts/setup_training.sh cuda
bash scripts/task4.sh approve --help
bash scripts/task4.sh train --help
bash scripts/task4.sh rollout --help
```

用户已明确批准全部100条，任务四生成绑定SHA256的独立训练索引，不改写原始采集数据。正式模型602个512维token，动作块50步，每次执行2步后重新观察；默认10000次更新，完成后用final.pt在新建的同配置仿真实例运行一次，保留完整录像、曲线和失败结果。不连接实体机器人。

历史 **[任务单 003：100条采集](docs/EXECUTOR_TASK_003.md)**、[数据格式](docs/DATASET_SPEC.md)继续保留：

```bash
cd /home/yang/ACT/R1-
MUJOCO_GL=egl bash scripts/task3.sh
```

任务三每次新建 `/home/yang/ACT/outputs/r1-handover/phase3-vision/batch_<UTC时间戳>/`。历史采集按整条划分80/10/10；用户之后取消此划分，任务四全部训练。首批瓶子初始位置前后±3mm、左右±5mm变化，home固定，是局部学习基线。较大范围有不可达，结果保留。采集失败不计入100条，支持原版本断点续采；已完成批次不使用任务四新源码恢复采集。

[任务单 002 修订版](docs/EXECUTOR_TASK_002.md)仍用于单次动作检查。动作、握法方向、坐标与暂定参数见 [新版设计说明](docs/TASK2_LEFT_FIVE_FINGER.md)。

```bash
cd /home/yang/ACT/R1-
bash scripts/setup.sh
MUJOCO_GL=egl bash scripts/task2.sh
```

已克隆的仓库先检查本地差异，干净时 `git pull --ff-only`，不要覆盖执行 AI 的已有修复。完整步骤以任务单为准。

输出到 `/home/yang/ACT/outputs/r1-handover/phase2-left-five-finger/run_<UTC时间戳>/`，每次新建目录。包含整体、五指抓握近景、相机/接触力观察三段 MP4，默认 25 fps；同时保留阶段检查、50 Hz 原始轨迹、实际配置与来源记录。失败运行也保留。

新版向左任务中心场景检查（脚本教师动作）：

![左手五指抓握、抬起、向左搬放](docs/previews/leftward_task/stages.jpg)

握法方向改成拇指/食指侧在上、小指侧在下，并验证五指实际接触与拇指对握。物理通过仍需用户观看录像确认，`human_accepted` 与 `dataset_eligible` 不自动置为 true。

## 本地与服务器

[新版本地检查](docs/LOCAL_VALIDATION_TASK2_LEFT.md)是在用户运行 Codex 的电脑上完成的，不是服务器 RTX 3090 或实体机器人验收。服务器仍由用户的执行 AI 独立复现。所有服务器代码、环境、缓存和输出继续放在 `/home/yang/ACT` 下。

## 共享 uv 环境

- Python 3.11；依赖由 `pyproject.toml` 和 `uv.lock` 统一管理。
- 服务器唯一共享环境：`/home/yang/ACT/envs/r1-shared`。兼容实验继续调用它，不为每个实验新建环境。
- `scripts/setup.sh` 对无项目标记的已有环境会停止，不清空目录；增量同步保留已有其他包。
- 任务四增加锁定的PyTorch2.9.1/torchvision0.24.1配套依赖，服务器选择官方CUDA12.6源，本机CPU检查选择CPU源；两个extra不能同时选。仍复用同一共享环境，不改MuJoCo3.3.7。ResNet-18权重缓存在ACT目录内。
- 本机验证环境与服务器环境相互独立；不会把依赖安装到系统 Python。

## 模型和限制

R1 使用宇树官方单臂 5 自由度模型；O6 使用对应左右官方 URDF、六个主动通道和五个远端联动关系。版本与逐文件校验值见 `configs/models.lock.json`。当前任务只改变左臂、左手动作目标；右手模型是原场景保留的未来装配显示，本任务不要求实机安装右 O6。

安装偏移、腕部惯量、关节零位、控制映射与相机仍待实机校准。接触输出是 MuJoCo 法向力，不是真实 O6 触觉阵列。瓶子用等效圆柱碰撞体，没有复刻瓶盖、瓶肩或塑料形变；支架只由固定基座代表。不能把当前仿真轨迹直接作为实体动作指令。

## 历史场景与结果

- [任务单 001：环境搭建](docs/EXECUTOR_TASK_001.md)、[场景参数依据](docs/SCENE_SPEC.md)。`scripts/run.sh` 仍用于任务一的静态场景检查。
- [旧双手任务单（已停用）](docs/EXECUTOR_TASK_002_HANDOVER_ARCHIVED.md)、[旧交接本地结果](docs/LOCAL_VALIDATION_TASK2.md)。
- `configs/scene.yaml` 保留任务一旧左侧瓶位；新版执行时通过配置生成中线瓶位和新初始姿态，不能把旧预览图当成新版任务场景。

第三方来源与许可见 [THIRD_PARTY.md](THIRD_PARTY.md)。仓库不包含实体机器人连接代码或登录凭据。
