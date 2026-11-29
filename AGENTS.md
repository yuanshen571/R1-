# 当前任务009：黑桌、移除左腕相机、仅头部输入、重采100条与一次闭环（2026-11-29）

用户最新明确要求按 `docs/EXECUTOR_TASK_009.md` 执行：在任务七成功的场景、安装和动作基础上使用黑色桌面，**取消左腕虚拟相机**，策略只用头部图像；独立新采100条、全部训练一个新模型，最后在新物理实例中测试一次并保留完整录像。服务器工作区 `/home/yang/ACT`、仓库 `/home/yang/ACT/R1-`、共享环境 `envs/r1-shared` 不变；本机负责代码与检查，正式流程由服务器执行 AI 运行。

- 新任务标识 `leftward_12cm_left_mount_rx_minus90_black_table_head_only_v1`；配置 `configs/task9_{scene,motion,collect,act}.yaml`；入口 `scripts/task9.sh`（preview/center/preflight/collect/approve/train/rollout）；中心轨迹 `r1_handover.task9`；预览 `scripts/preview_task9_scene.py`；证据目录 `outputs/r1-handover/phase9-black-table-head-only/session_<UTC>/`。
- 相机逐侧启用：`scene.py` 按 `cameras.enabled` 编译，任务009为 `['head']` 且删除 `wrist_mounts`，生成 MJCF 与编译模型都不含 `left_wrist_preview`；`mj_name2id` 必须返回 −1。任务007/008 未改，仍编译双腕相机。
- 策略输入 `['head']`：源 token 302×512，动作 100×11；任务007/008 仍 602×512。`act_data`/`ACTDataset`/`act_model`/`act_rollout`/`recording`/`pipeline_checks` 都从配置或索引取相机清单，不再以全局常量假设双路。
- 采集 HDF5 只保存 head RGB（`camera_names == ['head']`），仿真验证三路录像仍保留；`observations.mp4` 为单路 640×480、25fps，无黑图或左右拼接；策略不读取右腕图像。
- 黑桌 `table.rgba [0.03,0.03,0.03,1]`、瓶子几何/质量、左安装 `[0.075,0,0]`+`[-π/2,0,-π/2]`、共同 home、圆盘半径2cm、圆盘中心距桌边12cm全部沿用任务007；不改物理阈值，失败仍保留证据。
- 种子：采集20261129、训练20261129、最终测试20261130；同采样算法但不得复制任务008的轨迹/JPEG。ACT：仅ImageNet骨干、batch8、26000更新、100步块、每50Hz步查询与时间集成、2000轮。
- 交付：三段 mp4（observations 仅 head）、policy_observations.hdf5（仅 head）、policy_queries.npz、trajectory.npz、result.json、provenance.json、MJCF 无左腕相机证明、302token 前反向记录、9点预检、100条审计、训练曲线与全部 SHA；分别报告 physics_passed/task_success/videos_completed，不称成功率。
- 人审保持 `human_accepted=false`、`human_review_completed=false`；训练资格来自本次明确授权。不连接实体机器人，不自动实机运行。

# 当前任务008：黑桌、双路图像、重采100条与一次闭环（2026-11-29）

用户最新明确要求按 `docs/EXECUTOR_TASK_008.md` 执行：在任务七成功的场景、安装和动作基础上只把桌面改成黑色，重新采100条、全部训练一个新 ACT 模型，最后在新物理实例中测试一次并保留完整录像。服务器工作区 `/home/yang/ACT`、仓库 `/home/yang/ACT/R1-`、共享环境 `envs/r1-shared` 不变；本机负责代码与检查，正式流程由服务器执行 AI 运行。

- 新任务标识 `leftward_12cm_left_mount_rx_minus90_black_table_v1`，配置 `configs/task8_{scene,motion,collect,act}.yaml`，入口 `scripts/task8.sh`（preview/center/preflight/collect/approve/train/rollout），中心轨迹入口 `r1_handover.task8`。任务007/009的索引与 checkpoint 不可混用。
- 桌面颜色改为配置项 `table.rgba`，缺省仍是历史棕色；任务008显式 `[0.03,0.03,0.03,1]`，并从生成的 MJCF 与编译后的 `geom_rgba` 复核。`check_profile` 拒绝把黑桌用于任务007、棕色桌面用于任务008。
- 左手安装、home、相机、圆盘采样区、瓶子几何与物理阈值全部沿用任务007，不因黑桌改动。策略仍是 `['head','left_wrist']` 两路、602×512；三路 RGB 存储格式保留，右腕不进网络。
- 种子：采集20261129、训练20261129、最终测试20261130。先黑桌预览→中心完整录像→9点预检→3条先导→独立100条→全部训练→一次22秒闭环；证据目录 `outputs/r1-handover/phase8-black-table-dual/session_<UTC>/`。
- 不得用任务七数据/权重凑数，不降低阈值、不改home；失败保留原录像并报告，不换种子重试。人审 `human_accepted=false`、`human_review_completed=false`，训练资格来自本次明确授权。

# 当前任务007：新安装重新采集、训练和测试（2026-11-28）

用户最新明确要求：直接编写任务七，使用新左手固定安装重新做100条数据，全部用于新模型训练，最后独立测试策略并保留录像。当前入口为 `docs/EXECUTOR_TASK_007.md`；本轮本机负责程序、任务单、检查和GitHub交付，服务器正式流程由用户的执行AI运行。本次不连接实体机器人，不启动服务器长训练。

- 新场景/路径/采集/ACT配置为 `configs/task7_{scene,motion,collect,act}.yaml`，入口 `scripts/task7.sh`。任务标识 `leftward_12cm_left_mount_rx_minus90_v2`，旧任务索引与checkpoint不可混用。
- 左固定安装采用父腕X轴−90°后的 `Rx(-π/2) @ Ry(π/2)`，xyz欧拉角 `[-π/2,0,-π/2]`。这是照片辅助的方向修正，不是实机外参标定；腕关节轴、零点和自由度不改。左腕相机跟随新装配，光轴朝手指。
- 使用成功仿真的共同左臂home和全开左手，新轨迹先开手在侧方转向，再抓瓶。瓶中心距桌边12cm，半径2cm圆盘，五指抓握、抬起、向机器人左侧+Y约5cm、放稳撤离；右侧目标固定。
- 本次重新采100条，不能复用任务六旧100条或旧策略权重。这覆盖下方任务006的“不重采、复用原索引”。保留旧成功模型/数据、携带下降6mm修复和所有失败输出，不reset。
- 先安装预览、中心完整录像、当前源码9点物理/数据/录像全通过，再做3条先导与独立100条。全部100条训练，最多300次尝试，范围/物理阈值不降低。源代码/配置变动须重新预检，不重签旧报告。
- 两路640×480 RGB25fps＋11维实际关节50Hz，602token，不加触觉或特权输入；HDF5保留三路原始RGB兼容格式，右腕不进策略。人审状态保持false/pending，训练资格使用本次明确授权，不伪称用户看过新100条。
- ACT沿用任务六成功的100步、每50Hz步时间集成、batch8、主/骨干lr1e-5、2000episode轮/26000更新等配置，重新初始化策略、仅加载ImageNet骨干。最终预定final.pt，seed20261129，新物理实例一次22秒，成功失败均留三段录像；不以教师/IK兜底，不自动实机运行。
- 服务器仍用 `/home/yang/ACT/R1-` 和 `/home/yang/ACT/envs/r1-shared`；新会话在 `outputs/r1-handover/phase7-left-mount90/`。本机诊断不当作服务器正式采集、训练或ACT效果。

# 当前执行范围：ACT论文对齐（任务006）

用户于2026-11-28明确要求100步动作块和时间集成沿用论文，并核对其余差异。当前入口为 `docs/EXECUTOR_TASK_006.md`，核对表为 `docs/ACT_PAPER_AUDIT.md`。**以下历史005规则中的50步、执行2步、batch4、10000更新和无时间集成已经被覆盖。** 本机负责代码、测试与GitHub交付，本轮不自动启动服务器重训。

- 保留服务器执行AI的c94cbdd携带点下降6mm修复，保留已有新100条/索引/模型/失败录像。复用已批准的新100条，不重采、不改写旧数据来源或为了新ACT源码哈希重签旧preflight；旧向右100条继续排除。
- 当前配置 `configs/task5_act.yaml`：model_revision=act_paper_v2，100×11动作块，602×512源token，4/7层、8头、FFN3200、dropout0.1、z32、mask后全张量mean L1＋10×KL；无额外相机ID向量，策略/后验初始化对齐作者。保留论文完整7层最后输出，不复制作者固定源码取第一个中间层的特例。
- batch8、主/骨干lr均1e-5、AdamW weight_decay1e-4、无梯度裁剪/调度；每轮打乱episode、每条一个随机起点，2000轮。100条全训练时每轮13批，共26000更新。OOM报告，不静默降batch。仅ImageNet骨干初始化新模型，不能续训旧50步模型或改标签。
- 50Hz每步输入最新实际11维关节，预测100步，z=0；时间集成按同一绝对控制时刻合并历史预测，权重按最早→最新exp(-0.01*i)归一化。保留合法零命令，不用零判断缓存为空，不恢复每2步丢弃余下预测。
- 现有RGB仍为25fps，50Hz推理复用最近帧，记录image_time，年龄0或20ms；不冒称论文50fps图像。两路/11维、25fps、全部100条训练/预定final.pt、一次22秒录像是明确保留的任务约定，与论文实验条件的差异须报告。
- 新训练/录像放 `/home/yang/ACT/outputs/r1-handover/phase6-paper-aligned/session_<UTC>/`，复用原共享环境。新checkpoint绑定原索引哈希和新源码，原数据不改；保留所有旧输出和执行AI修改，不reset。
- 本轮仅本机验证和交付；服务器正式训练由用户执行AI操作。既有服务器只读审计授权不等于启动本轮长训练。不连接实体机器人、机载电脑或ROS/DDS/CAN。场景/方向/圆盘/相机、输入禁用字段、原物理限值仍沿用下方历史中相关规则。
- 新版须完成相关回归、固定作者源码组件数值核对和明确标记的本机CPU冒烟；服务器另做完整batch8 CUDA冒烟。区分本机、服务器与实体机器人结果。

## 历史任务005（已完成；与上述冲突者不再适用）

用户已明确要求：重新制定任务单，重新采集100条向左搬放的新数据，全部投入训练，最后独立测试策略并保留录像。依据是本轮明确授权，不是旧100条的人工审核。当前入口为 `docs/EXECUTOR_TASK_005.md`；方向设计见 `docs/LEFTWARD_TASK_UPDATE.md`。服务器仍由另一个执行AI操作，本机负责代码、检查与GitHub交付。

- 服务器所有工作都在 `/home/yang/ACT`；仓库 `/home/yang/ACT/R1-`，唯一共享环境 `/home/yang/ACT/envs/r1-shared`。新输出放到 `outputs/r1-handover/phase5-leftward/session_<UTC>/`。保留旧数据、旧模型、失败输出和执行AI已有修复，不强制重置仓库或覆盖已有目录。
- 任务：绿色瓶子初始位于机器人中线，中心距近侧桌边12cm；左手五指抓握，抬起，向机器人自身左侧（世界+Y）移动约5cm，放下、松手撤离。右臂和右手目标固定，不参与。R1专业版F每臂5自由度，O6为6个主动通道与5个联动关系。
- 新相机沿用掌侧腕座位置、腕部沿手指方向的光轴；头部虚拟相机俯视55°。左腕画面旋转、真实外参和FOV仍未标定。旧100条为15cm/旧相机/向右搬放，不能混进新批次或改标签冒充新任务。
- 先运行新源码下中心与圆周8点的9点物理检查，使用同一个home；用户已进一步确认采用以原瓶位为中心、半径2cm的圆盘，满足dx²+dy²≤0.02²，按面积均匀采样；瓶中心距近侧桌边覆盖10～14cm。正方形四角不在采集区。本机圆形9点8/9通过，offset=[0,+0.02]在向左携带时当前姿态IK不可达；先修正该处路径/姿态并重新验收。历史±3mm/±5mm的9/9结果不代表新范围。服务器也须全部通过并绑定preflight记录，然后做3条先导，检查实际两路图像与完整录像，再采集独立100条。技术检查通过即可继续，不重复询问已授权的训练许可。
- 使用 `configs/task5_collect.yaml` 与 `configs/task5_act.yaml`、`scripts/task5.sh`；新批次100/0/0，100条全部训练。失败条目保留、不计入100条，不复制轨迹凑数。最多300次尝试；不自行缩范围、降阈值或混旧数据填满。
- 新数据的人审状态保持真实：不能宣称用户已逐条看过。训练索引记录 `user_authorized_training=true`、明确的新流水线授权来源，`human_accepted=false`、`human_review_completed=false`；原HDF5/review.csv不改写。技术不完整或存在reject冲突时停止并报告。
- 不加入触觉输入、不保存触觉/接触力序列。保留物理接触、摩擦和重力；接触可在内存中用于教师验收和独立评分。HDF5沿用三路RGB保存格式，ACT只读取head/left_wrist两路25fps RGB与左侧11维实际关节位置，动作50Hz。不得将右腕、完整qpos、瓶位、阶段、时间或未来图像送入策略。
- ACT仍为ResNet18空间特征、602×512 token、50×11动作块，z内部32维；batch4、10000次更新。新建模型，仅初始化ImageNet骨干，不从旧向右模型续训；完整CUDA冒烟后正式训练。显存不足时仅允许将batch4改为2并记录；不静默改CPU、降分辨率或改模型。
- 预先指定最后10000步的final.pt，训练结束后只做一次22秒独立仿真：新物理实例、共同home、范围内未用于训练的新瓶位；z=0、每40ms重新观察，仅执行前2个50Hz动作。不加残差、触觉、教师或IK兜底，不用示例回放替代策略。数值/穿透异常可提前停止，失败也导出录像。一次运行不称成功率。
- 不通过固定瓶子、瞬移、关闭重力/接触、增加腕部自由度来伪造成功。每物理步穿透≤2mm，联动误差≤0.03rad；五指抓握与最终放稳要求不降低。新版松手前需原阈值下连续0.3秒桌面支撑。
- 此任务不连接真实机器人、不SSH机载电脑、不调用ROS/DDS/CAN、不调整服务或固件。不能把仿真直接当实体动作部署。
- 修改后完成相关检查，报告代码版本、实际范围、配置、数据/训练/策略输出路径、录像与失败原因；明确本机、服务器、实体机器人验证的区别。原任务001—004保留为历史，不作为本轮执行入口。
