# R1 专业版 F + 双 O6：MuJoCo 双手交接环境

任务一提供可运行的 MuJoCo 场景；任务二加入脚本控制的三指抓取、交接、落桌、物理验收与完整录像。**尚未训练 ACT，也未完成实机部署。**

任务已确定为：**左手抓起瓶子 → 右手接稳 → 左手退出 → 右手就近放下**。不要求搬运 30 cm。真实机器人当前只装左手，用户后续会安装右手。

![第一版仿真场景：相机与安装位置仍待校准](docs/previews/overview.png)

本地准备阶段的检查记录见 [LOCAL_VALIDATION.md](docs/LOCAL_VALIDATION.md)，服务器仍需执行任务单复现检查。

## 给服务器执行 AI

环境已搭好时执行 **[任务单 002](docs/EXECUTOR_TASK_002.md)**。任务二按用户照片：左手抓上半部、右手抓下半部，均用拇指、食指、中指。代码与录像说明见 [任务二设计](docs/TASK2_DESIGN.md)。

```bash
cd /home/yang/ACT/R1-
bash scripts/setup.sh
MUJOCO_GL=egl bash scripts/task2.sh
```

输出：`/home/yang/ACT/outputs/r1-handover/phase2/run_<UTC时间戳>/`。包含整体、交接近景、头部/腕部观察三段 MP4，以及逐阶段检查与原始轨迹。失败运行也保留；物理通过后仍需用户看录像审核。

[任务二本地检查](docs/LOCAL_VALIDATION_TASK2.md)：固定场景全流程和 12 项阶段检查已通过，服务器仍需独立复现。

![任务二阶段画面：等待用户审核握法](docs/previews/task2/stages.png)

从头搭环境时执行 [任务单 001](docs/EXECUTOR_TASK_001.md)，并阅读 [场景与参数依据](docs/SCENE_SPEC.md)。所有服务器文件均放在 `/home/yang/ACT` 下。

```bash
cd /home/yang/ACT/R1-
bash scripts/setup.sh
bash scripts/run.sh check
bash scripts/run.sh motion-check
MUJOCO_GL=egl bash scripts/run.sh render
```

有桌面显示时：`bash scripts/run.sh view`。查看器的控制滑块是仿真关节目标；默认不会运行抓取动作。

输出目录：`/home/yang/ACT/outputs/r1-handover/phase1/`。应包含总览、左右手近景、三个**未标定的相机预览**、场景元信息、物理检查报告和接触预览记录。

## 共享 uv 环境

- Python 3.11；当前依赖锁在 `uv.lock`。
- 唯一共享环境：`/home/yang/ACT/envs/r1-shared`。
- 后续兼容实验使用该环境和本仓库依赖清单，不每个实验重建环境。
- 新增训练依赖时统一更新 `pyproject.toml` / `uv.lock`，再同步同一共享环境。第一阶段不预装尚未选定的 ACT 训练框架。
- `scripts/setup.sh` 对无项目标记的已有环境会停止；不清空目录。`--inexact` 保留共享环境中已有的其他包，准确环境仍以任务单的首次干净安装为准。
- 本地验证可设置 `R1_WORKSPACE=/tmp/r1-validation`；这不会改变服务器目录约定。

## 模型来源与限制

R1 使用宇树官方 5 自由度手臂模型；左右 O6 使用灵心巧手官方 URDF 和碰撞网格，保留六个主动通道及五个远端联动关节。版本与逐文件校验值见 `configs/models.lock.json`；运行时下载到 `vendor/`，不把第三方模型复制提交到本仓库。

O6 当前以官方碰撞网格显示，外观细节较简化。旧手所在的腕部几何改为简化腕部连接体，安装偏移和腕部惯量仍待实物/CAD 核验。支架以固定基座约束表示，尚未复刻支架杆件的碰撞外形。

仿真接触输出是牛顿单位的接触法向力，**不是 O6 的触觉阵列或压力读数**。相机是方便检查场景的暂定针孔相机，**不是对 R1 鱼眼光学、标定或图像流的复刻**。

第三方许可与文档来源见 [THIRD_PARTY.md](THIRD_PARTY.md)。仓库不含机器人连接代码或登录凭据。
