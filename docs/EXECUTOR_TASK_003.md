# 给服务器执行 AI：任务 003——100 条无触觉仿真示例

> 方向更新：用户现已改为左手抓瓶后向机器人左侧放（世界+Y，约5cm），见 [向左任务更新](LEFTWARD_TASK_UPDATE.md)。本文中的旧100条、右移动作和验收数字保留为历史；不得据此重启旧方向采集/训练或称为新方向结果。数据结构说明仍可复用。

用户已确认任务二录像可用，并要求先采集 100 条示例。本任务只做服务器 MuJoCo 数据采集，不训练 ACT、不连接实体机器人。所有工作仍在 `/home/yang/ACT`，复用唯一共享环境 `/home/yang/ACT/envs/r1-shared`。

本机已通过14项测试、最终配置3条完整导出及8个边界点物理检查，详见 `LOCAL_VALIDATION_TASK3.md`。这些不代表服务器已完成100条。

## 1. 更新与检查

阅读 `AGENTS.md`、`docs/DATASET_SPEC.md`。确认任务二已在服务器通过并由用户确认。检查工作区和 remote：

```bash
cd /home/yang/ACT/R1-
git status --short --branch
git remote -v
```

remote 应为 `https://github.com/yuanshen571/R1-.git`。工作区干净且没有未处理的本地提交时才更新：

```bash
git pull --ff-only
bash scripts/setup.sh
```

有本地修改或提交时先保留、查看差异并处理合并，不强制重置、不删除旧输出。没有新增依赖；不创建新环境，不把包装到系统 Python。确认磁盘空间可写，建议先留至少 30 GB；若一条的实测体积显示不足以完成目标，报告实际需求，不静默降低画质或分辨率。

## 2. 先导出一条检查

```bash
MUJOCO_GL=egl bash scripts/task3.sh --count 1
```

它新建一个独立 pilot 批次，不纳入之后正式 100 条的数量。检查 manifest 状态为 `complete_pending_human_review`；episode 中 physics、data、videos 三项都通过，数据完整，三路 JPEG 清晰且未叠字。确认日志与 HDF5 没有触觉训练字段。回报该条实际大小、耗时和图像样例，不能继续使用每条150 MB的假设代替测量。

原始图像始终 25 fps；50 Hz 左侧状态与动作对齐；默认审核视频也是25 fps。本机文档中的5 fps只是审核视频预览，不代表原始训练图像降帧。

## 3. 正式采集100条

pilot 的技术检查通过即可按用户已授权目标继续，无需再次征求运行许可：

```bash
MUJOCO_GL=egl bash scripts/task3.sh
```

默认配置 `configs/task3_vision.yaml`，新输出目录：

```text
/home/yang/ACT/outputs/r1-handover/phase3-vision/batch_<UTC时间戳>/
```

使用命令打印的实际路径。不要运行 task2 一百次再把审核视频当数据集。采集器会先覆盖中心和范围边界，再随机变化瓶位；固定初始手臂姿态，逐条重新规划。首批X前后±3mm、Y左右±5mm，物体尺寸/质量/摩擦/相机等保持基线。原有5自由度、9项检查和穿透阈值不变。较大范围的本机边界试验有不可达，首批是小范围学习基线，不承诺厘米级泛化；不能自行用更大范围冒充已验收配置。

程序目标是100条物理检查、HDF5校验与三段视频都通过的候选示例。失败尝试保留、不会计入100条，最多300次。若未凑齐返回非零，报告不足数量、主要原因和位置分布；不能复制轨迹、改检查阈值、焊接瓶子或缩窄配置而不说明。

## 4. 中断恢复

源码和配置不变时，用实际目录恢复：

```bash
MUJOCO_GL=egl bash scripts/task3.sh --resume /home/yang/ACT/outputs/r1-handover/phase3-vision/batch_<UTC时间戳>
```

不与 `--count` 或其他覆盖参数一起使用。完整条目继续保留；中断/半成品保留诊断且不计数。若源码/配置哈希变化，原批次不会继续写入，应先说明原因并新建批次。并发写入被进程锁拒绝。

## 5. 验收与交付

交付以下信息：

- Git提交号、共享环境版本、批次绝对路径、总耗时、总大小、单条大小分布。
- `manifest.json`：100条成功候选、尝试总数和失败原因；status为`complete_pending_human_review`。
- 所有 `episode.hdf5`、`data_validation.json`、`result.json`、实际配置、无触觉序列的回放轨迹和三段完整录像。
- `splits.json`：按整条示例划分80/10/10；不存在同一条示例的帧跨集合。
- 4张 `review_sheet_*.jpg`、`review.csv`，以及瓶位分布、共同home一致性说明，方便用户点选录像检查。
- 明确报告相机/安装仍未实测标定、右腕仅为未来装配假设，以及原始数据是否全部解码、维度和时间对齐通过。

只将物理成功、数据校验、视频完成的目录列入 episodes。人工审核前 `human_accepted` 和 `dataset_eligible` 保持false，不能把“100条技术检查通过”写成“100条已获人工批准”。执行 AI 不填 accept 代替用户审核，不开始训练。

若需要代码检查：

```bash
source scripts/common.sh
MUJOCO_GL=egl uv run --project "$R1_REPO" --frozen --inexact --group dev python -m pytest -q
```

检查会覆盖动作与观测对齐、图像不取未来帧、动作块尾部mask、无触觉序列、故障恢复、整条划分和现有物理任务。
