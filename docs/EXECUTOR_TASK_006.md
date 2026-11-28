# 给服务器执行AI：任务006——ACT论文对齐后的训练与录像

## 当前状态与授权边界

用户已要求动作块100步及时间集成沿用论文，并核对其余部分。本任务单准备后续执行材料；本次本机代码修改不自动启动服务器正式重训。开始执行本任务单后，使用新版代码和新输出目录，保留旧模型/失败录像，不连接实体机器人。

先读 `AGENTS.md` 与 `docs/ACT_PAPER_AUDIT.md`。这次**不重采100条**；复用已完成的新版左移任务数据，旧向右100条继续排除。服务器路径修复c94cbdd已保留，不能reset丢弃。

## 1．同步并核验原数据

在 `/home/yang/ACT/R1-` 检查git状态，保留执行AI任何新增提交/修改，干净且可快进时更新。仍使用 `/home/yang/ACT/envs/r1-shared`，不另建环境、换驱动或依赖。执行相关回归并保存日志。

已审计的数据索引：

```text
/home/yang/ACT/outputs/r1-handover/phase5-leftward/session_20261127T131759_497175865Z/approved_new_data/training_index.json
```

读取原索引并使用 `act_data.read_index` 重核100个HDF5的SHA、数据资格；保持 `human_review_completed=false` 等原记录，不改原HDF5、review.csv或索引。核对圆盘半径2cm、相机、固定home、robot_left方向、原9/9预检与100条技术报告。数据文件确有变动或索引不符就报告，不绕过哈希。

重新训练使用原已批准索引即可。仅ACT算法变化不会使已生成的示例物理事实失效，不重新执行旧 `approve` 来伪造“新源码下采集”的来源，也不为了新的全源码哈希去重签旧preflight。训练checkpoint会同时绑定原索引哈希和本次新源码哈希。

## 2．新会话与完整CUDA冒烟

```bash
cd /home/yang/ACT/R1-
source scripts/common.sh
TASK6_SESSION="/home/yang/ACT/outputs/r1-handover/phase6-paper-aligned/session_$(date -u +%Y%m%dT%H%M%S_%NZ)"
mkdir -p "$TASK6_SESSION"
export TASK5_OUTPUT_ROOT="$TASK6_SESSION"
INDEX=/home/yang/ACT/outputs/r1-handover/phase5-leftward/session_20261127T131759_497175865Z/approved_new_data/training_index.json
MUJOCO_GL=egl "$UV_PROJECT_ENVIRONMENT/bin/python" -m pytest -q
"$UV_PROJECT_ENVIRONMENT/bin/python" -c 'import sys; from r1_handover.act_data import read_index; print(len(read_index(sys.argv[1])["episodes"]))' "$INDEX"
bash scripts/task5.sh train --index "$INDEX" --smoke-steps 2
```

完整配置为 `configs/task5_act.yaml`：model_revision=act_paper_v2，602×512输入、100×11输出，batch8，4/7层，lr1e-5，KL10、mask后全张量mean，无梯度裁剪。服务器必须实际完成batch8前后向和checkpoint保存，不以本机小batch检查代替。OOM保留日志/显存证据并报告，不静默改batch/图像/网络。smoke输出和正式输出不同目录。

## 3．新模型训练

```bash
bash scripts/task5.sh train --index "$INDEX"
```

全部100条训练；每轮打乱episode，每条取一个随机起点，2000轮。batch8且末批4条，所以每轮13次更新，最终26000次更新。每1000步及末步保存；最终使用final.pt，不按策略录像挑checkpoint。

必须新建训练目录，仅加载ImageNet骨干，不能续训旧50步final.pt，也不能把其query/后验位置张量补零改成100步。正式模型和smoke都记录源码、配置、原索引SHA、归一化参数ddof=1、库版本、显存峰值和耗时。2000轮是作者仿真示例预算，不承诺必然成功，也不是把所有93000多个时间点遍历2000遍。

同配置/源码/索引中断恢复可传 `--resume` 指定此次真实TRAIN_DIR。不要恢复phase5的训练目录。完成时确认status.json为training_complete、step=26000，保存曲线/日志以及实际配置。

## 4．最终模型一次22秒闭环与完整录像

```bash
bash scripts/task5.sh rollout --checkpoint "$TRAIN_DIR/final.pt"
```

TRAIN_DIR必须来自此次打印的实际训练路径并记录，不能用“最近目录”猜测。原home/几何与相机不变，新物理实例、预定seed20261129、半径2cm圆内未出现过的新瓶位；右侧目标固定，只有两路RGB和左侧实际11维关节进入策略。

控制与推理50Hz，每步预测100步，z=0。图像来自原25fps时钟，另一控制步复用最近帧；每步关节状态是最新实际值。时间集成将历史预测按**同一绝对控制步**对齐，按最早→最新exp(-0.01*i)加权。不得退回仅执行前2步、丢弃剩余预测，不能把未来不同时间的动作直接平均。合法零目标不得被当成空缓存。

记录 `provenance.json` 中chunk_size=100、temporal_ensemble=true、query_every_control_steps=1、control_hz=50、image_hz=25。每次查询的预测维度为100×11，`ensemble_count`由1递增到100后保持100；实际动作是加权后再做机械范围限幅。`policy_queries.npz`保存预测、requested_action、clipped_action、ensemble_count和image_time；HDF5保存每次实际输入与图像时间，因果年龄不得超过20ms（允许浮点容差）。

物理2ms子步、2mm穿透、0.03rad联动和数值警告限制不变；有违规立即停止并保留。不加入教师/IK兜底、触觉、瓶位或阶段输入，不瞬移、不固定瓶子，不降低五指/放稳验收。失败返回非零也要进入交付，不换种子重复到成功。

## 5．交付

提交本会话绝对路径、git版本、原数据索引/哈希、新训练配置与26000更新证据、训练曲线和CUDA容量实测。最后保留并提供 `overview.mp4`、`grasp_closeup.mp4`、`observations.mp4`及逐帧解码报告，无论成功失败；附result.json、实际输入、预测/集成/执行指令、完整回放轨迹和全部失败记录。

分别报告physics_passed与task_success，一次运行不称成功率；本任务无验证集，不能宣称达到论文的验证选模协议。现有25fps RGB、两路/11维、全部100条训练/末模型是明确保留的适配，不称所有实验条件完全复制论文。
