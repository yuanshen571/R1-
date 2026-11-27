# 给服务器执行 AI：任务 004——100条全部训练ACT，独立运行一次并留录像

> 方向更新：用户现已改为左手抓瓶后向机器人左侧放（世界+Y，约5cm），见 [向左任务更新](LEFTWARD_TASK_UPDATE.md)。本文中的旧100条、右移动作和验收数字保留为历史；不得据此重启旧方向采集/训练或称为新方向结果。数据结构说明仍可复用。

> 当前状态：这份记录首版训练任务，用户已反馈策略较差。随后明确更正腕部光轴，并将瓶子中心到桌边距离改为12cm、头部俯视改为55°预览。当前只做场景核对，**不要依据本文旧授权自行重复训练/独立运行**；旧100条仍是原15cm和旧相机图像。先看 `SCENE_12CM_HEAD_VIEW.md`、`WRIST_CAMERA_FORWARD.md`，数据更新与重训另行安排。

## 授权与交付目标

用户已明确表示100条示例“都可以”，改为**100条全部训练，不留验证/测试集**；当前输入只用头部、左腕图像及左侧11维实际关节位置。已授权现在开始。

请完成：批准索引→共享环境增量安装→完整模型短冒烟→正式10000次更新→预定final.pt独立运行一次→保留全部录像并报告。各步技术检查通过即可继续，无需再问启动训练/运行许可。仅仿真，不SSH机器人、不调用ROS/DDS/CAN、不连接实体硬件。保留所有旧数据和失败输出。

先读 `AGENTS.md`、`ACT_TRAINING.md`、`LOCAL_VALIDATION_TASK4.md`。本机短检查不代表服务器已训练，也不保证策略一次成功。

## 1. 更新、定位数据与磁盘检查

所有工作仍在 `/home/yang/ACT`，仓库 `/home/yang/ACT/R1-`，唯一共享环境 `/home/yang/ACT/envs/r1-shared`。检查git状态/remote，有本地修改或提交先保留并审查合并；不得reset --hard覆盖执行AI自己的修复。干净且无未合并提交时：

```bash
cd /home/yang/ACT/R1-
git status --short --branch
git remote -v
git pull --ff-only
df -h /home/yang/ACT
```

remote应为 `https://github.com/yuanshen571/R1-.git`。至少建议50GB空余，包含约12GB正式checkpoint和额外缓存/冒烟/录像。查找任务三正式完成的100条批次；确认是用户刚才独立复核和人工批准的那批，不是count=1/3的pilot。不要盲选最近目录。若有多个不同的正式100条批次而无法从记录区分，报告路径再请用户指定；除此无需重复征求已给出的人工批准。

以下 `BATCH` 要填已经确认的实际绝对路径，其余变量可直接使用：

```bash
BATCH=/home/yang/ACT/outputs/r1-handover/phase3-vision/batch_实际批次时间
TASK4_ROOT=/home/yang/ACT/outputs/r1-handover/phase4-act
APPROVAL_DIR="$TASK4_ROOT/approved_$(date -u +%Y%m%dT%H%M%SZ)"
```

## 2. 在同一个共享环境安装训练依赖

```bash
bash scripts/setup_training.sh cuda
```

锁定torch2.9.1＋torchvision0.24.1，官方cu126轮子，Linux x86_64；不要求另装系统CUDA toolkit，实际兼容以驱动和CUDA运算检查为准。脚本打印nvidia-smi、GPU、运行时版本并执行CUDA矩阵运算。需要联网下载依赖及首次ResNet-18权重，缓存仍在ACT内。CPU extra只用于本机检查，服务器3090不得静默改用CPU。驱动不兼容时保留报告，不自行升级驱动/固件。

若共享环境已存在但没有项目标记，先检查来源，不覆盖或新建第二套环境。使用 `--frozen --inexact` 统一锁依赖并保留其他实验包，不把包安装到系统Python。

## 3. 记录用户批准并复核训练索引

```bash
bash scripts/task4.sh approve --batch "$BATCH" --output "$APPROVAL_DIR" --user-approved-all
INDEX="$APPROVAL_DIR/training_index.json"
```

用户本次已明确批准全部100条，执行AI可据此生成accept记录，无需让用户再次逐行填CSV。此命令逐条解码全部JPEG并绑定SHA256，再输出独立训练索引。原始HDF5、review.csv、历史splits.json不改；不能把旧80/10/10继续作为训练划分。已有reject冲突会停止，报告原因。正式任务不使用 `--local-check`。

确认新索引100条human_accepted、usable_for_training为true，split_policy为all_train_no_validation_no_test，cameras只有head/left_wrist。保留这一批准目录，不重复覆盖。

## 4. 检查与完整模型短冒烟

```bash
source scripts/common.sh
MUJOCO_GL=egl "$UV_PROJECT_ENVIRONMENT/bin/python" -m pytest -q
bash scripts/task4.sh train --index "$INDEX" --smoke-steps 2
```

冒烟使用完整生产结构：batch4、602×512、50×11输出、真实预训练骨干和Adam更新；检查全部损失/梯度有限、图像读取无误、CUDA显存够用、checkpoint可写。它在单独smoke目录，不计入正式10000步，不用于交付任务表现。服务器不得加 `--tiny-model`，也不把smoke模型作正式rollout。

若batch4确实OOM，保留失败日志，可将配置复制到TASK4_ROOT的新文件，仅将batch_size改成2并记录原因；冒烟与正式训练都使用该文件 `--config 实际配置路径`。这是显存检查后的允许调整，会改变每次更新的样本数，必须报告，不能声称等价于batch4。先前默认10000步、两路分辨率、602token、模型深度、动作块和物理阈值不自行改动。无法解决时报告实际错误，不降低画质或移除相机蒙混通过。

## 5. 正式训练

冒烟通过后直接继续：

```bash
bash scripts/task4.sh train --index "$INDEX"
```

打印 `Training output:` 后的实际路径记作 `TRAIN_DIR`。需长时间运行时使用服务器已有的持久会话方式并保留控制台日志，避免SSH断开中止；不要改用另一个环境。

默认10000次更新，batch4，100条全部进入样本池。训练曲线只有训练误差，不能称验证/测试曲线。每1000步保存，末步生成final.pt与training_complete状态。记录首段实测速度、峰值显存，再估算余下时间，不引用本机CPU耗时估算3090。训练失败保留目录及status.json；损失非有限时停止诊断，不继续把无效模型当已训练。

中断后，配置、代码和INDEX不变且latest.pt存在时：

```bash
bash scripts/task4.sh train --index "$INDEX" --resume "$TRAIN_DIR"
```

若原先用了外部 `--config`，恢复时也传同一路径。若无latest.pt（尚未到1000步），原失败目录保留，新建正式训练；不能把不完整partial.pt当checkpoint。程序核对数据/源码/配置并防并发。不要训练中修改源码或依赖，否则需明确新实验。

## 6. 最终一次独立仿真与录像

确认训练完整结束，按实际路径设置TRAIN_DIR，然后：

```bash
bash scripts/task4.sh rollout --checkpoint "$TRAIN_DIR/final.pt"
```

默认CUDA，25fps录像，单次18.2秒仿真；新实例、共同home、新种子范围内新瓶位。不是播放示范，也不调用教师或IK帮策略。保持左侧11通道控制与原执行器bias补偿；右侧固定；z=0。每40ms用当前两路图像和状态重算，只执行动作块前2步。

物体真值/接触只供初始化和评分，不用于纠正策略。无教师兜底，不放宽2mm穿透等阈值。达到数值/碰撞终止条件会提前结束并留失败录像；不能为了凑18.2秒继续非法仿真。若任务未完成，命令返回非零，这是有效的首次效果检查结果，应完整交付，而非自动换种子、改参数重试直到成功。

## 7. 交付清单

请给用户：

1. Git提交号、批准索引绝对路径、100条/全部训练/两路输入确认、原数据未改动说明。
2. 服务器系统、3090/驱动、torch/torchvision/CUDA版本、实际训练配置、总更新时间、显存峰值和实际耗时。
3. TRAIN_DIR、training_complete状态、final.pt、normalization.json、training_curve.png、metrics.jsonl、各checkpoint。
4. 本次唯一rollout目录、initial_condition.json、result.json、checkpoint SHA；分别报告physics_passed、task_success与失败原因，不把物理稳定当完成抓放。
5. **overview.mp4、grasp_closeup.mp4、observations.mp4**（最后一段只含头部/左腕两路）、stills截图、video_manifest.json和完整逐帧解码结果。成功或失败都交付。
6. policy_observations.hdf5、policy_queries.npz、trajectory.npz；前者仅两路JPEG与11维实际状态，后者完整qpos只供回放。无触觉/力序列作为输入或保存。
7. 每次推理耗时、限幅次数/最大幅度、穿透/联动/数值警告、阶段完成情况。推理按仿真步进行，不代表已满足实机实时性。

明确说明：100条只覆盖毫米级瓶位变化，本轮无独立验证/测试集，一次运行不构成稳定成功率或实机部署结论。交付后由用户看录像决定下一步，不自行开始实机部署。
