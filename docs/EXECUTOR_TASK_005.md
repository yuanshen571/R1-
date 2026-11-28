# 给服务器执行AI：任务005——新100条向左搬放示例、ACT训练和最终策略录像

> **已完成流程的历史任务单。** 2026-11-28用户要求算法沿用论文；后续使用[任务006](EXECUTOR_TASK_006.md)，复用本任务已生成的新版100条。下文的50步/执行2步/batch4/10000步不再适用，也不据此重采或覆盖旧输出。服务器c94cbdd携带路径修复已经合入，原8/9阻碍已在服务器修正并9/9通过。

## 授权与最终交付

用户已明确要求“重新做100条新数据，然后重新投入训练，并最后测试策略，并保留录像”。请按本任务单从新批次开始完成整条流程：**依赖检查→中心＋圆周8点预检→3条先导与画面核对→独立采集100条→完整技术复核与授权索引→CUDA冒烟→10000步正式训练→final.pt独立闭环一次→交付录像与报告**。各项技术条件通过即可继续，无需再询问已授权的启动许可。

这次授权是采集后训练，不是用户已观看新100条录像。新数据人审状态必须如实保留，不能套用旧100条的人工批准。用户最终观看交付录像后决定后续工作。

本任务单在本机准备；**服务器的采集、正式训练和策略测试由你执行**。不连接实体机器人、不SSH机载电脑、不使用ROS/DDS/CAN，不运行实体动作。旧数据、旧模型、旧失败输出都保留；不从旧向右模型续训，不通过镜像/改标签伪造新方向。

## 固定方案

| 项目 | 本轮设置 |
|---|---|
| 任务 | 左手五指抓瓶、抬升、向机器人自身左侧约5cm、落桌、张手撤离、放稳 |
| 方向 | 世界+X向前、+Y向机器人左、+Z向上；不能按屏幕左右判断 |
| 实物依据 | R1专业版F、每臂5自由度，O6；桌面79cm、1×1m；瓶高12cm、周长20cm，质量暂定120g |
| 初始瓶位 | 中线Y=0，瓶中心距近侧桌边12cm |
| 随机范围 | 以原瓶位为中心、半径2cm的圆盘：dx²+dy²≤0.02²，按面积均匀采样，范围内每条独立物理运行，共同home不随瓶位变化 |
| 相机 | 头部俯视55°；左腕镜头位置不变，光轴从腕部朝手指；均为未标定仿真预览 |
| 采集 | 新100条，50Hz状态/动作、25fps JPEG95、640×480；原三路保存格式，训练只用头部/左腕 |
| 策略输入/动作 | 两路RGB＋左侧11维实际关节；预测50×11，执行前2步后重新观察；无触觉/瓶位/阶段/时间输入 |
| ACT | 602×512 token，ResNet18，batch4，10000次更新，其余见task5_act.yaml |
| 数据使用 | 全部100条训练，100/0/0，不保留验证/测试集 |
| 独立运行 | 预定final.pt，新场景、新瓶位，固定种子20261129，22秒上限，z=0，只运行一次 |
| 保留材料 | 100条各三段审阅MP4、全部失败尝试、最终策略三段MP4、实际策略输入、轨迹、曲线、配置及检查报告 |

前9个采集候选先覆盖中心和圆周8点，此后按面积均匀随机采样；每条独立运行物理过程。用户已明确选择半径2cm的圆形区域，前后和左右的最大偏移均为2cm，但(±2cm,±2cm)四个正方形角点不在区域内；瓶中心距近侧桌边覆盖10～14cm。不要沿用原±3mm/±5mm的小范围记录，也不自行缩回小范围。单次新场景效果不能称成功率，也不能代表实机可部署。

## 当前圆形范围的已知阻碍

本机采用半径2cm、中心＋圆周8点检查，8/9通过；offset=[0,+0.02]（机器人左侧最远端）在抓握、提起后向左携带时，当前规划姿态IK不可达。记录见 `previews/task5/preflight_disk2cm_results.json`。不能把它写成9/9，也不能沿用历史小范围成功记录启动100条。

执行AI先在真实5自由度和原阈值下检查/调整携带姿态或路径点，保持半径2cm、左手五指握法、约5cm向左任务和用户尺寸不变，保留失败与修改证据，完成相关回归后用修正后的同一源码重新建立9点preflight。全部通过后继续本任务单的先导、100条、训练和最终策略测试。不能靠缩小半径、排除左侧边界、增加自由度或放宽IK/接触验收绕过失败。

## 1．更新仓库与共享环境

所有服务器工作都在 `/home/yang/ACT`。仓库应为 `/home/yang/ACT/R1-`，remote为用户的 `https://github.com/yuanshen571/R1-.git`。

```bash
cd /home/yang/ACT/R1-
git status --short --branch
git remote -v
```

存在执行AI本地修改或本地提交时，先保留并审查合并，不使用reset --hard覆盖。干净且无未合并提交时：

```bash
git pull --ff-only
bash scripts/setup_training.sh cuda
df -h /home/yang/ACT
source scripts/common.sh
MUJOCO_GL=egl "$UV_PROJECT_ENVIRONMENT/bin/python" -m pytest -q
```

仍使用 `/home/yang/ACT/envs/r1-shared`；若最初基础环境尚未建立，先检查来源并按 `scripts/setup.sh` 建立项目标记，再增量安装训练依赖。依赖冻结，不静默转CPU，不自行升级驱动。现有环境没有标记时不覆盖、不另建第二套环境。建议至少50GB可用空间；检查3090、驱动、torch/torchvision、CUDA矩阵运算，保留实际版本与日志。

本轮配置是 `configs/task5_collect.yaml`、`configs/task5_act.yaml`。先读 `AGENTS.md`；不要调用旧任务三/四的默认配置来代替。

在同一终端设置新的会话根目录：

```bash
TASK5_ROOT=/home/yang/ACT/outputs/r1-handover/phase5-leftward
TASK5_SESSION="$TASK5_ROOT/session_$(date -u +%Y%m%dT%H%M%S_%NZ)"
mkdir -p "$TASK5_SESSION"
export TASK5_OUTPUT_ROOT="$TASK5_SESSION"
```

记录此绝对路径和git提交号。重连终端后恢复同一个已记录的TASK5_SESSION，不重新猜路径。使用服务器已有持久会话方式并保留完整日志，避免SSH断开中止。后续打印的PILOT_BATCH、BATCH、TRAIN_DIR等路径都须记录在本会话的 `paths.json` 中。

## 2．九点物理预检

```bash
bash scripts/task5.sh preflight --output "$TASK5_SESSION/preflight"
PREFLIGHT="$TASK5_SESSION/preflight/preflight.json"
```

程序用同一home依次检查中心及圆周8个点（前后左右4点和4个45°方向点），圆半径2cm；斜向点的X/Y分量各约1.414cm。每次保留真实成功/失败轨迹；不导出示例HDF5，不当成ACT效果。服务器9/9全部通过才继续；配置、源码或范围变化后旧preflight会被拒绝。新正式采集必须绑定它的路径与SHA256。

任一点失败就保留并报告，不降低阈值或跳过失败点继续正式100条；必要修复先记录原因并完成相关检查，再建立新的preflight。不能边采集边改代码或依赖。当前本机9/9只是参考，不能替代服务器这一步。

## 3．三条先导与真实策略图像核对

```bash
bash scripts/task5.sh collect --preflight "$PREFLIGHT" --count 3 --output "$TASK5_SESSION/pilot"
```

把程序打印的 `Batch:` **实际完整路径**记作PILOT_BATCH。先导不计入后面的100条，不将count=3批次送入正式训练。保留其全部HDF5和25fps录像，三条均须完成9项物理检查、全部JPEG解码和三段MP4完整解码。

导出真正存入HDF5的两路策略画面，检查相机而不是只看旁观近景：

```bash
"$UV_PROJECT_ENVIRONMENT/bin/python" scripts/review_episode_views.py --episode "$PILOT_BATCH/episodes/episode_0000" --output "$TASK5_SESSION/pilot_views_0000.jpg"
"$UV_PROJECT_ENVIRONMENT/bin/python" scripts/review_episode_views.py --episode "$PILOT_BATCH/episodes/episode_0001" --output "$TASK5_SESSION/pilot_views_0001.jpg"
"$UV_PROJECT_ENVIRONMENT/bin/python" scripts/review_episode_views.py --episode "$PILOT_BATCH/episodes/episode_0002" --output "$TASK5_SESSION/pilot_views_0002.jpg"
```

执行AI需打开这些图和三条完整近景录像，核对：

- 初始头部能看到瓶子，手和瓶子进入合理画面区域；不是仍在旧30°视场底边。初始可见轮廓门槛仍为60%。
- 左腕由掌侧腕座沿手指方向取景，能看到手指与操作区域；不能把掌外方向旧相机当作新版。用户此前参考实拍来自右手，左腕画面旋转仍是暂定值。
- 动作为机器人自身左侧约5cm，拇指/食指侧在上，五指对握；最后真实落桌并张手撤离。
- 画面阶段、瓶位、配置与轨迹一致；不能用旧MP4、旁观镜头或人工叠字画面作为训练图像。抓握时局部遮挡正常，不要求每时每刻完整看见瓶子。

这些核对通过后直接继续已授权的采集与训练，不伪称用户已经逐条人工看过。若画面方向或装配假设明显不符，保留证据并报告，不先做完100条和长时间训练再提出。

## 4．独立采集100条新数据

```bash
bash scripts/task5.sh collect --preflight "$PREFLIGHT" --output "$TASK5_SESSION/data"
```

将打印的实际 `Batch:` 路径记作BATCH。该命令每次新建 `batch_<UTC>/`，不能选择旧phase3或先导批次。正式要求100条成功且各自独立运行；最多300次尝试。失败放在attempts中保留，不计入100条，不复制成功轨迹填数。达到上限仍不足时报告，不自动放宽范围、五指、稳定性或穿透条件。

确认 `manifest.json`：task_profile为 `leftward_12cm_forward_wrist_v1`，count=100、实际episodes=100、source_hashes一致、preflight绑定正确、状态为complete_pending_human_review。当前pending表示尚无用户逐条观看记录，不阻止本轮明确授权的技术合格数据训练。

每条 `result.json` 必须标明robot_left，并有9项通过；不得出现robot_rightward_motion。原始数据仍只含时间、11维action、11维实际qpos、稀疏JPEG时间/索引及三路图像；不增加触觉、接触力、瓶位或阶段训练字段。完整仿真qpos仅在单独回放轨迹，不输入策略。

中断时配置、代码、依赖未变才使用实际BATCH恢复：

```bash
bash scripts/task5.sh collect --resume "$BATCH"
```

不要在恢复命令中传count、FPS覆盖或换preflight；程序读取原批次绑定的配置。保留未完成文件与失败尝试，不能用新源码恢复旧批次。

## 5．完整复核并建立新训练授权索引

```bash
APPROVAL_DIR="$TASK5_SESSION/approved_new_data"
bash scripts/task5.sh approve --batch "$BATCH" --output "$APPROVAL_DIR"
INDEX="$APPROVAL_DIR/training_index.json"
```

此入口使用 `--authorized-new-leftward-pipeline`，依据本轮明确授权：检查所有episode方向、相机、home、范围和配置一致；逐条完整解码所有JPEG和三段MP4；核对9项物理检查、数值警告与SHA256。原HDF5和pending审核表不改写；已有reject冲突则停止调查。

确认：100条全部训练、无重复ID、home相同、任务身份正确、两路训练相机、`user_authorized_training=true`、`human_accepted=false`、`human_review_completed=false`、split_policy为all_train_no_validation_no_test。不能使用旧 `--user-approved-all` 冒称用户已看过新录像。正式流程不使用 `--local-check`。

记录采集总尝试/失败数、时长范围、最大穿透/联动误差、图像最大年龄、每条状态及帧数、全量解码结果；不要硬编码旧的910状态/455帧，新动作的支撑等待时间会变化。新splits.json本身也是100/0/0；原文件training资格仍由独立索引管理。

## 6．完整模型CUDA冒烟与正式训练

```bash
bash scripts/task5.sh train --index "$INDEX" --smoke-steps 2
```

冒烟使用完整602×512模型、batch4、50×11动作块、真实预训练骨干，确认两路图像读取、前后向、有限损失/梯度、CUDA显存和checkpoint写入。它使用单独smoke目录，不计入正式步数，不作为正式策略。服务器不用tiny-model，不静默转CPU。

仅当batch4确实OOM，可保留日志、将task5_act.yaml复制到本会话新文件，仅把batch_size改成2，并记录这一改变；冒烟、正式与恢复均传同一 `--config 实际绝对路径`。不自动改变分辨率、相机、网络、chunk、10000步或随机范围。

冒烟通过后新建正式训练：

```bash
bash scripts/task5.sh train --index "$INDEX"
```

记录实际 `Training output:` 为TRAIN_DIR。由新模型开始，仅初始化ImageNet骨干，不载入旧向右权重或旧normalization；100条全部进入样本池，统计也只来自新100条。默认batch4、10000次更新、每1000步保存，最终使用预先指定的final.pt。只有训练曲线与同训练数据的z=0诊断，不将它们称验证/测试误差。

检查status.json为training_complete、step=10000，以及final.pt、normalization.json、training_curve.png、metrics.jsonl。保留显存峰值、实测速率和耗时；不要根据本机CPU耗时臆测3090。损失非有限、数据损坏等错误应停止并保留，不继续交付无效模型。

中断后配置、代码、INDEX不变且latest.pt可用时：

```bash
bash scripts/task5.sh train --index "$INDEX" --resume "$TRAIN_DIR"
```

无持久checkpoint时保留原失败目录，新建正式训练。不要修改源码后绕过来源检查；不能把smoke或partial文件当正式final。

## 7．最终模型只做一次独立闭环测试

```bash
bash scripts/task5.sh rollout --checkpoint "$TRAIN_DIR/final.pt"
```

22秒上限覆盖新版支撑等待、放下、撤手和最后稳定检查；旧18.2秒不再使用。新物理实例使用相同几何、相机与共同home，按预定种子20261129在同一半径2cm圆内按面积均匀选择不同于100条的新瓶位。运行时只有两路RGB＋实际11维关节送入模型；不用教师、IK规划、瓶位纠正或轨迹回放，不加残差/触觉/时序集成兜底。

每40ms取新图像/状态，z=0，执行新预测块前2步（50Hz）。瓶位和接触只用于初始化、评分，不能用于修正动作。右侧目标保持固定。物理步2ms，穿透2mm、联动0.03rad和数值警告限制保持原值；违规提前停止并保存当时轨迹，不能为了凑22秒继续非法动作。

如果task_success=false，命令返回非零，这是有效的首次测试结果。请进入结果交付，不自动换种子、挑中间checkpoint或反复调参重跑直到成功。若仅录像导出失败，可以由同一已保存轨迹补导出并校验，不重跑策略；保留原错误。真正运行前的环境/文件错误可修复后启动，但已经执行过动作的尝试都必须记录。

## 8．交付与结束条件

向用户提交 `paths.json`、最终简明报告及可直接打开的录像，至少包括：

1. Git提交号、服务器系统/3090/驱动/库版本，实际配置与共享环境路径；任何允许的batch调整。
2. preflight.json、9点结果和共同home；三条先导、两路原始画面核对图；实际PILOT_BATCH、BATCH、APPROVAL_DIR。
3. 100条成功数据、新索引SHA256、全部技术检查汇总、100/0/0，失败尝试数量/原因；review_sheet_01..04.jpg和保留的人审状态。
4. TRAIN_DIR、训练完整状态、实际10000步/耗时/显存、final.pt、normalization、曲线与日志。明确训练数据均为新版向左，旧100条未改未混入。
5. 本次独立策略目录、final.pt SHA、initial_condition.json、result.json；分别报告physics_passed与task_success、完成哪些动作、失败原因。
6. **最终策略overview.mp4、grasp_closeup.mp4、observations.mp4**，默认25fps，最后一段仅头部/左腕两路；附video_manifest.json、逐帧完整解码报告和关键截图。成功失败都交付，不只给文字结论。
7. 策略实际输入policy_observations.hdf5、policy_queries.npz、回放trajectory.npz；每次推理耗时、限幅次数/幅度、穿透/联动/警告、实际结束时刻。无触觉序列或瓶位策略输入。

100条每条的三段录像也须留在服务器，最终策略三段另打包便于用户观看。一次测试不构成稳定成功率，不自行继续实机部署。若卡在某个技术条件，报告已完成部分与具体阻碍，保留所有输出，不把未执行步骤写成完成。
