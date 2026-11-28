# 给服务器执行 AI：任务007——新左手安装下重采100条、训练ACT、闭环测试并录像

本任务在 MuJoCo 中执行完整流程：验证新安装下的轨迹，重新生成100条示例，全部用于新模型训练，最后让训练好的策略在新物理场景中独立运行一次并保留完整录像。用户已授权此流程，技术检查通过后继续，不重复询问训练许可。服务器执行由你负责；本机检查不替代服务器验收。

仅使用服务器 `/home/yang/ACT`，仓库 `/home/yang/ACT/R1-`，共享 uv 环境 `/home/yang/ACT/envs/r1-shared`。不连接实体机器人，不下发硬件动作，不修改 PC2、DDS、CAN、服务或固件。保留任务六成功模型、旧数据、所有失败输出及执行 AI 已有修复；不 reset、不覆盖旧会话。

## 1．本次固定约定

| 项目 | 任务007约定 |
| --- | --- |
| 操作 | 左手五指抓绿瓶，抬起约4cm，向机器人自身左侧（世界+Y）约5cm，落桌放稳、松手撤离 |
| 初始位置 | 瓶中心在机器人中线前，距靠近机器人一侧桌边12cm |
| 随机范围 | 半径2cm圆盘，dx²+dy²≤0.02²；随机部分按面积均匀采样；瓶中心距桌边10～14cm |
| 桌子与瓶子 | 桌面高79cm、长宽各1m；瓶高12cm、周长20cm、质量暂定0.12kg |
| 左手安装 | 父腕坐标系X轴旋转−90°后的固定装配，xyz欧拉角 `[-π/2,0,-π/2]`；不是改变腕关节零点 |
| 起始状态 | 固定使用下述左臂home，左手六路全开，不能为每个瓶位分别求home |
| 相机 | 头部下俯55°；左腕位置不变、光轴沿手指方向；相机随左手装配一起旋转 |
| 策略输入 | head、left_wrist两路640×480 RGB（25fps）和左臂5维＋O6主动6维实际关节位置（50Hz） |
| 策略输出 | 左侧11维动作；右侧目标固定，不参与任务 |
| 数据 | 新采100条，100/0/0全部训练；先导和预检不计入100条；不混任何旧数据 |
| 训练 | 沿用任务六成功的ACT设置；仅ImageNet骨干初始化，重新训练，不加载任务六权重 |

共同左臂home，单位rad、顺序沿用现有模型五关节顺序：

```text
[0.07024459990097016, -0.13690956247487104, 0.3096396694507102,
 -0.10670696119567832, -1.4621298005810768]
```

配置为 `configs/task7_scene.yaml`、`configs/task7_motion.yaml`、`configs/task7_collect.yaml`、`configs/task7_act.yaml`，入口为 `scripts/task7.sh`。数据/训练/测试共同使用 `leftward_12cm_left_mount_rx_minus90_v2` 标识；旧任务索引或checkpoint会被拒绝。

本次新规划增加约2秒“开手在侧方转向”阶段：从掌心向上的共同home，以连续关节目标到达侧方预抓取姿态，然后接近瓶子。它是仿真教师轨迹，物理仿真每子步照常执行；不是改初始home或瞬移。保留此前carry下降6mm和携带倾角修复。

照片辅助的安装朝向尚不等于实机外参标定；本任务交付仿真结果，不声称已具备直接实机运行条件。

## 2．同步、检查与独立会话

先读仓库 `AGENTS.md` 中最新任务007范围。同步GitHub时保留服务器已有修改/提交，仅在可安全快进时更新，必要时正常整合，不能强制覆盖。复用共享环境及已安装的训练依赖，不另建环境、不换驱动。

```bash
set -euo pipefail
cd /home/yang/ACT/R1-
source scripts/common.sh
export MUJOCO_GL=egl
export TASK7_OUTPUT_ROOT="/home/yang/ACT/outputs/r1-handover/phase7-left-mount90/session_$(date -u +%Y%m%dT%H%M%S_%NZ)"
mkdir -p "$TASK7_OUTPUT_ROOT"
"$UV_PROJECT_ENVIRONMENT/bin/python" -m pytest -q 2>&1 | tee "$TASK7_OUTPUT_ROOT/tests.log"
```

执行AI需启用 `set -euo pipefail`，保证失败不会被日志管道吞掉。记录实际会话绝对路径、Git版本、工作区差异、依赖版本、GPU信息和配置。检查工作区没有意外硬件服务启动。正式预检前完成全部源代码/配置修正并冻结；采集到最终测试之间不能悄悄修改源码/配置，否则哈希检查会拒绝。脚本使用共享环境，不用系统Python。

## 3．安装检查、中心轨迹与圆周八点

```bash
bash scripts/task7.sh mount-preview 2>&1 | tee "$TASK7_OUTPUT_ROOT/mount-preview.log"
bash scripts/task7.sh center 2>&1 | tee "$TASK7_OUTPUT_ROOT/center.log"
bash scripts/task7.sh preflight 2>&1 | tee "$TASK7_OUTPUT_ROOT/preflight.log"
```

安装检查需通过，确认同一home下掌心朝上、手指方向保持、腕关节定义未变、左腕光轴朝向手指。中心轨迹需完整成功并完成图像/录像校验。

正式preflight为中心＋半径2cm圆周8点，共9个位置，使用同一个home。每点需完整抓取、抬起、左移、放稳、撤离，保留三段MP4、阶段图、HDF5及解码报告；9/9物理、数据和录像均通过才能采集。新预检报告必须由当前源码产生，不能复用或重签任务五/六的报告。`center --physics-only` 仅为本机诊断，不能代替这里的录像与数据检查。

所有物理门槛不变：2ms子步，穿透≤2mm，联动误差≤0.03rad，无数值警告，五指接触/拇指对握、瓶子直立、最终无手支撑；松手前桌面支撑持续至少0.3秒。不关闭重力/接触，不固定瓶子或瞬移，不增加腕自由度，不降低标准或缩小圆盘来凑通过数。

若新安装下轨迹失败，保留失败与录像、定位原因，可在任务七中修正可达的接近/携带/下降路径，再用新会话重跑中心和9点；不能悄悄退回旧安装或改变home。源配置一旦变化，先前preflight不得沿用。无法在既定条件下通过时如实报告阻塞，不进入无效采集/训练。

## 4．三条先导，然后独立新采100条

```bash
PREFLIGHT="$TASK7_OUTPUT_ROOT/preflight/preflight.json"
bash scripts/task7.sh collect --output "$TASK7_OUTPUT_ROOT/pilot" --count 3 --preflight "$PREFLIGHT" 2>&1 | tee "$TASK7_OUTPUT_ROOT/pilot.log"
```

逐帧解码先导图像与三段录像，确认左腕画面朝手指、头部画面能看见瓶子；确认标签对应下一个控制动作、50Hz状态与25fps图像因果对齐、共同初始11维状态完全一致。先导完整通过后继续：

```bash
bash scripts/task7.sh collect --preflight "$PREFLIGHT" 2>&1 | tee "$TASK7_OUTPUT_ROOT/collection.log"
```

此命令单独创建formal data下的新batch。记录它打印的实际BATCH路径，不用全局“最新目录”猜测；后续所有动作只针对这一批。

成功数必须恰好100，最多300次尝试，失败保留且不计成功。前9个尝试覆盖中心和圆周8点，其余面积均匀随机；每条必须独立运行物理仿真，不能复制旧轨迹/旧JPEG凑数。中断仅恢复此次对应batch，且源码/配置/预检未变：`bash scripts/task7.sh collect --resume "$BATCH"`。

HDF5保存 `time`、`action`、`observations/qpos`、图像时间及索引、JPEG。沿用三路原始RGB存储格式兼容既有导出器；训练只读head/left_wrist，右腕不进网络。无触觉/接触力观测、瓶位、阶段或ctrl字段进入策略；完整仿真qpos仅在trajectory.npz供离线回放。教师可在内存中使用接触和瓶位生成/验收，不把它们作为训练输入。

## 5．全量复核与新训练索引

将 `BATCH` 设为本次正式100条打印的绝对路径；不能指向pilot或旧phase5/6：

```bash
bash scripts/task7.sh approve --batch "$BATCH" --output "$TASK7_OUTPUT_ROOT/approved_new_data" 2>&1 | tee "$TASK7_OUTPUT_ROOT/data-audit.log"
export INDEX="$TASK7_OUTPUT_ROOT/approved_new_data/training_index.json"
```

该步骤重新解码全部JPEG与每条三段MP4，核对100条物理结果、关节顺序/单位、共同home、圆盘范围、安装/相机/任务一致性并绑定SHA。报告实际时长、帧数、图像年龄、数据总大小、失败数和最大物理误差，不能沿用旧910帧的固定数字。

用户授权的是新采集→技术验收→训练流程，并未逐条看过新录像。索引必须如实记录 `user_authorized_training=true`、任务007授权来源、`human_accepted=false`、`human_review_completed=false`；原review.csv保持pending，不冒充人工审核。若存在reject、文件缺失或校验失败，先处理，不能绕过资格检查。

## 6．完整CUDA冒烟与新模型训练

```bash
bash scripts/task7.sh train --index "$INDEX" --smoke-steps 2 --device cuda 2>&1 | tee "$TASK7_OUTPUT_ROOT/cuda-smoke.log"
bash scripts/task7.sh train --index "$INDEX" --device cuda 2>&1 | tee "$TASK7_OUTPUT_ROOT/training.log"
```

冒烟必须使用完整网络、640×480两路、batch8，完成前后向和checkpoint保存。OOM时保留日志/显存证据并报告，不静默降batch、改图像、换小网络或CPU。

新建模型，仅初始化ImageNet ResNet18骨干；不从任何旧任务策略或smoke权重续训。smoke和正式训练自动分目录。完整设置如下：

- 602×512源token，100×11动作块，z32；4层编码器、7层解码器、8头、FFN3200、dropout0.1。
- batch8，主网络/骨干学习率均1e-5，AdamW weight_decay1e-4，无调度和梯度裁剪。
- 每轮打乱100条episode，每条一个随机起点；2000轮，每轮13批（末批4条），共26000次更新。
- L1对尾部补齐位置置零后按全张量mean，KL权重10；统计ddof=1；不加入触觉、残差或额外输入。

记录实际 `TRAIN_DIR`（正式train目录，不是smoke）；中断只允许同一次任务七、同源码/配置/索引的 `--resume "$TRAIN_DIR"`。完成时status.json需为training_complete且step=26000，保留final.pt/latest.pt、优化器/RNG、归一化参数、实际配置、索引、指纹、metrics和曲线。预先选定final.pt，不按测试录像挑checkpoint。

## 7．最终策略独立运行一次并完整录像

```bash
bash scripts/task7.sh rollout --checkpoint "$TRAIN_DIR/final.pt" --device cuda 2>&1 | tee "$TASK7_OUTPUT_ROOT/rollout.log"
```

新MuJoCo实例使用新索引绑定的场景/安装/共同home；预定seed20261129，在同半径2cm圆盘选取未用于训练的新瓶位。运行22秒；只有实际关节和最新因果RGB进策略，z=0，50Hz每步预测100步并按同一绝对控制时刻做时间集成，系数0.01、权重最早→最新exp(-0.01*i)。25fps图像每两控制步更新，图像年龄0或20ms（允许浮点容差）。不退回每次只执行2步，不过滤合法零目标。

严禁教师、IK、瓶位或阶段反馈替策略纠正动作，不能用示例回放冒充推理。物理违规提前停止也要导出已有全过程录像。失败返回非零时仍收集交付材料，不更换种子反复试到成功。

## 8．交付给用户

给出本次会话、正式BATCH、INDEX、TRAIN_DIR、final.pt和最终rollout的绝对路径及哈希。提供：

- 安装前后正面/左腕预览、中心与9点预检结果和录像；三条先导、100条新示例及失败记录、全量JPEG/视频解码报告、review联络表。
- 训练配置/源码版本、新索引与模型指纹、2000轮/26000更新证据、耗时/显存峰值、训练曲线。
- 最终 `overview.mp4`、`grasp_closeup.mp4`、`observations.mp4`（头部＋左腕）、`video_decode_validation.json`、result.json、provenance、policy_observations.hdf5、policy_queries.npz和trajectory.npz；失败也保留。

分别说明physics_passed、task_success、videos_completed；一次测试不能称成功率，100条全训练没有验证集，不能声称完成泛化评估。明确哪些是本机、服务器仿真、实体机器人结果。本任务不启动实体机器人策略。
