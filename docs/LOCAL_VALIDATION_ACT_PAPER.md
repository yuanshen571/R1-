# ACT论文对齐版本本机验证（2026-11-28）

本机目录 `/home/yang/Chatgpt/灵巧手/R1-`，独立CPU测试环境 `outputs/local-env`。本轮没有在服务器启动新训练、修改原100条或操作实体机器人。服务器执行AI的c94cbdd路径修复已快进合入保留。

## 自动回归

`MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 outputs/local-env/bin/python -m pytest -q`：**51 passed, 3 deselected，43.21s**。`git diff --check`通过。

新检查覆盖：历史预测按绝对控制步取未来动作、合法零命令保留、缓存过期与数量边界、权重顺序；episode无长度偏置地逐轮覆盖/末批保留/断点采样；masked L1全张量mean；无额外相机ID、所有解码层梯度；论文profile拒绝50步、batch4、旧学习率/损失/裁剪及每2步执行等静默变化。原数据因果读取、无右腕输入、z=0确定性、恢复及任务/物理检查同时通过。

## 固定作者源码组件核对

参考提交 `742c753c0d4a5d87076c8f69e5628c79a8cc5488`，下载的原文件保留在本机 `outputs/act-reference/<commit>/`，逐文件SHA见其中manifest。运行：

```bash
outputs/local-env/bin/python scripts/check_act_reference.py \
  --reference outputs/act-reference/742c753c0d4a5d87076c8f69e5628c79a8cc5488 \
  --output outputs/act-paper-audit/reference_check.json
```

同权重同输入CPU比较：编码器max_abs=4.7684e-7，三层解码最后输出8.3447e-7，位置编码0，L1/KL损失0，时间集成5.1020e-8。阈值1e-5全部通过。小报告见[参考核对JSON](validation/act_paper_reference_check.json)。仅验证组件计算，未加载ALOHA完整checkpoint或验证策略成功率。

## 完整架构CPU冒烟

使用真实640×480两路JPEG、602×512输入、100×11输出、4层策略/后验编码器、7层解码器、ImageNet预训练骨干、mask后全张量mean＋10×KL、lr1e-5，完成2次前后向及AdamW/checkpoint保存。

fixture是已有**一条窄范围本机示例**，不是服务器正式100条。为保持来源真实，没有把该索引的窄范围改标签成2cm圆盘；单独本机smoke配置仅去掉预期圆盘资格字段。配置batch8，但本机fixture只有一条，episode loader实际batch=1；**这不是服务器batch8显存容量测试**。模型没有缩小。七个解码层均有非零Adam一阶矩，证明最后输出的梯度覆盖全部7层。

输出：`outputs/act-paper-audit/training/smoke_20261128T014540_731251Z/`，小报告见[完整模型冒烟JSON](validation/act_paper_full_model_smoke_check.json)。这些权重只训练2步、标记smoke，不是正式策略，不得用于成功交付。

## 短时自主运行与记录一致性

上述smoke模型在新物理实例运行0.12秒，**显式diagnostic_smoke=true**。这只检查推理/控制/记录路径，未尝试完成任务。

- 6次50Hz查询，每次100×11预测；ensemble_count=[1,2,3,4,5,6]。
- 独立从保存预测重新计算时间集成，和requested_action最大差5.2681e-8。
- clipped_action与保存物理轨迹内实际下发的左侧命令逐值一致。
- 两路JPEG按25fps更新，间隔步复用相同字节；图像年龄依次[0,20,0,20,0,20]ms，关节每步更新。
- 物理稳定，三段MP4均导出并逐帧解码，每段4帧/25fps；task_success=false，不解释成策略学会。

输出：`outputs/act-paper-audit/diagnostic_rollouts/rollout_20261128T014632_832166Z/`，小报告见[运行核对JSON](validation/act_paper_rollout_check.json)。未运行正式22秒策略测试。

## 仍待服务器执行的检查

完整batch8 CUDA冒烟、原新版100条上的2000轮/26000更新正式训练、预定final.pt的一次22秒策略运行和三段完整录像，均由[任务006](EXECUTOR_TASK_006.md)描述。已有数据保留可复用，旧50步模型保留但不能直接当100步模型加载；未声称本次参数调整已经解决抓取失败。
