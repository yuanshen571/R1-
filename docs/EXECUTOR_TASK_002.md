# 给服务器执行 AI：任务 002 修订版——左手五指抓瓶、左移约 5 cm、放下

**以本修订版为准。旧的“三指上下抓握、双手交接”已由用户取消，不再作为本次执行目标。** 历史说明保存在 `EXECUTOR_TASK_002_HANDOVER_ARCHIVED.md`，旧输出不要删除。

> 最新方向修改：左手抓住后向机器人左侧放，沿用约5cm。旧100条向右示例与旧录像保留，不能当作新版示例；当前不启动重采或重训。详见 `LEFTWARD_TASK_UPDATE.md`。

## 当前任务

将绿色药瓶竖直放在机器人正前方中线，左手用拇指、食指、中指、无名指、小指共同抓握，抬起后向机器人左侧移动约 5 cm，再放下、松开、撤手。右臂与右手不参与。

握法方向应为拇指/食指侧在上、小指侧在下，掌面对着瓶子，拇指与四指对握。需要保存完整录像供用户确认，不能仅凭程序通过就确认握法正确。

所有服务器工作放在 `/home/yang/ACT`：仓库 `/home/yang/ACT/R1-`，共享 uv 环境 `/home/yang/ACT/envs/r1-shared`。这次仍由服务器执行 AI 运行；仓库中的本地检查发生在用户运行 Codex 的电脑上，不代表服务器已验收。

## 1. 更新并复用共享环境

先读 `AGENTS.md` 和 `docs/TASK2_LEFT_FIVE_FINGER.md`，确认任务一环境验收通过。检查仓库状态与 remote：

```bash
cd /home/yang/ACT/R1-
git status --short --branch
git remote -v
```

remote 应为用户仓库 `https://github.com/yuanshen571/R1-.git`。工作区干净且没有未处理的本地提交时：

```bash
git pull --ff-only
bash scripts/setup.sh
```

若存在执行 AI 的未提交修复或本地提交，先保留并报告差异，再作合并；不能强制重置、清空或覆盖。继续使用同一共享环境和冻结锁文件，不新建任务环境，不安装到系统 Python。新任务不增加额外依赖。

## 2. 场景与方向核对

**相机与瓶位：** 腕相机位置不变，光轴由腕部看向手指，见 `docs/WRIST_CAMERA_FORWARD.md`；头部虚拟相机俯视55°，瓶中心距近侧桌边12cm。均为未标定仿真预览。新运行使用新保存场景；`--replay` 旧目录仍显示旧场景与旧动作，不能冒充更新后的任务。

- 桌面高 0.79 m，桌子 1×1 m，机器人机身固定，双臂可动但本任务只用左臂。
- 瓶高 0.12 m、周长 0.20 m，质量 0.12 kg 是原来的暂定值。
- 瓶子初始 `y=0`，位于机器人中线前；瓶中心距靠机器人一侧桌边 0.12 m。
- 世界 `+Y` 是机器人左，**向机器人左侧移动为 Y 增加 0.05 m**，不按屏幕左右判断。
- 默认抬升目标 4 cm，属于可调整动作初值。实际提起高度、瓶底离桌高度、空中横移与最终净位移均需报告。
- 原场景中的右 O6 是未来装配模型，保持待机、不参与；真实机器人当前只装左 O6，不需要为本任务安装右手。

不要修改手部安装外参来绕过姿态问题。先用左手官方模型和真实存在的五个手臂关节调整姿态；若安装假设有疑点，返回图像与参数证据。

## 3. 执行并录像

```bash
MUJOCO_GL=egl bash scripts/task2.sh
```

该入口现在默认运行 `r1_handover.pick_place`，使用 `configs/task2_left_five_finger.yaml`。不要运行旧的 `r1_handover.handover` 来代替本任务。

完成后确认 `result.json` 的 `task` 为 `002_revised_left_five_finger_pick_place`，避免误拿旧交接报告。

输出目录：

```text
/home/yang/ACT/outputs/r1-handover/phase2-left-five-finger/run_<UTC时间戳>/
```

每次新建目录，成功与失败都保留。默认 25 fps，包含：

- `overview.mp4`：整体动作。
- `grasp_closeup.mp4`：抓握近景，重点检查掌面/手背、拇指与四指方向及五指接触。
- `observations.mp4`：头部、左腕、右腕和状态四格画面，不保存触觉序列。
- `video_manifest.json`、`stills/`：录像完成情况与阶段图片。
- `result.json`、`trajectory.npz`、`ik_targets.json`：物理验收汇总、50 Hz 回放状态/动作和规划点；不保存接触力或触觉序列。
- `resolved_scene.yaml`、`task_config.yaml`、`generated/scene.xml`、`generated/scene_metadata.json`、`provenance.json`：实际参数、模型、提交号与来源。
- `head_preview_before.png`、`head_preview.png`、`visibility_before.json`、`visibility_after.json`：新中线场景下初始手臂调整前后的可见性。

返回码 0 表示物理检查通过；返回码 1 表示失败。失败请查看 `result.json` 和 `failure.txt`，保留此前动作的录像，不能把掉落后恰好留在桌上的瓶子算成功。

## 4. 验收要求

程序应完成以下 9 项检查：

1. `initial_head_visibility`：初始瓶子可见轮廓至少 60%。相机仍未标定。
2. `left_five_finger_grip`：左五指分别有超过 0.15 N 的瓶子法向接触力；食指接触高于小指，拇指与四指径向相对。
3. `left_lift_free_of_table`：瓶中心上升至少 2.5 cm，瓶底离桌至少 1.5 cm，桌面反力消失，短暂保持时不明显滑落。
4. `five_fingers_support_lifted_bottle`：提起后仍是五指抓握。
5. `robot_leftward_motion`：空中向世界 +Y 移动约 5 cm，容许误差 1.2 cm，瓶底仍离桌。
6. `five_fingers_support_leftward_bottle`：横移后五指仍参与。
7. `table_support_before_release`：瓶子已有真实桌面支撑并接近直立，连续维持0.3秒后才松手。
8. `final_upright_placement_without_hand_support`：手撤离后瓶子直立、完全落在桌面范围内，稳定 2 秒、无手部支撑，末段漂移低于 5 mm。
9. `right_arm_and_hand_unused`：右臂和右手目标全程不变，右手没有接触瓶子。

全过程还需无 MuJoCo 数值警告，逐物理步穿透不超过 2 mm，手指联动误差不超过 0.03 rad。`physics_passed=true` 且所有检查通过，才算脚本物理验收通过。

注意：5 cm 是空中横移动作目标，不是承诺最终放置精确 5 cm；程序另报最终位移和目标误差。松手后漂移仍需满足稳定性要求。瓶子碰撞体简化为圆柱，不包含真实瓶盖、瓶肩与软塑料形变。

集成检查使用同一共享环境，包含“仅四指闭合不得标成五指抓握”的反例：

```bash
source scripts/common.sh
MUJOCO_GL=egl uv run --project "$R1_REPO" --frozen --inexact --group dev python -m pytest -q
```

历史交接测试默认排除。当前不运行双手交接任务、不训练 ACT、不批量采集训练集、不连接实体机器人。物理通过后 `human_accepted` 和 `dataset_eligible` 仍为 false，交给用户观看录像确认握法。

## 5. 录像导出失败时

保留 `video_error.txt`；物理轨迹已经保存，不必重跑动作。修复 EGL 或编码问题后，用实际目录替换占位路径：

```bash
MUJOCO_GL=egl bash scripts/task2.sh --replay /home/yang/ACT/outputs/r1-handover/phase2-left-five-finger/run_<UTC时间戳>
```

录像重导出放入该次运行的 `replays/<新UTC时间戳>/`，不覆盖原录像。`--physics-only` 仅用于诊断，不能替代录像交付；本机低帧率预览也不能冒充服务器正式 25 fps 录像。

## 6. 允许修复与必须反馈

可以调整暂定的初始手臂姿态、预抓取间距、五指闭合程度、抬升高度、路径点和松手速度，并保留各次参数与结果。不得改用户实测尺寸、增加不存在的自由度、固定/传送瓶子、关闭重力或接触、放宽五指验收来伪造通过。若正确握法无法到达，明确报告不可达、碰撞或安装方向疑点。

最终向用户提供：实际提交号、系统/依赖版本、运行目录、9 项检查结果、三段完整录像、五指抓握和最终落桌截图、实际抬升/空中左移/最终净位移、与默认配置的差异。明确区分本地、服务器和实体机器人验证。
