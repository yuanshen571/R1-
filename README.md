# R1专业版F＋O6：左手五指抓瓶、向左搬放与ACT

当前任务是 **[任务007：新左手安装下重采100条、训练ACT并测试录像](docs/EXECUTOR_TASK_007.md)**。左手固定安装已按实机照片方向旋转约90°；本次独立重采、重新训练，不混旧数据或旧策略权重。训练参数沿用任务六成功版本，差异核对见[ACT论文核对](docs/ACT_PAPER_AUDIT.md)。服务器仍由执行AI操作，工作在 `/home/yang/ACT`，复用 `/home/yang/ACT/envs/r1-shared`；本机交付代码不启动服务器训练。

左手五指抓住机器人中线前的瓶子，抬起，向机器人自身左侧（世界+Y）移动约5cm，再放下、松手撤离。瓶中心距近侧桌边12cm；头部虚拟相机俯视55°，腕相机由腕部看向手指。右手不参与。安装/相机仍未实机标定，瓶子为简化圆柱。

旧向右100条和任务六旧安装下的100条均保留作历史，不加入任务七新批次。新批次全部100条训练，不留验证/测试集；最后一次闭环运行是在新瓶位上的效果检查，不称泛化成功率。当前不连接实体机器人。

## 本轮入口

- [执行任务单007](docs/EXECUTOR_TASK_007.md)：新安装、共同掌心向上home、9点预检录像、新100条、完整batch8 CUDA冒烟、2000轮/26000更新、一次22秒闭环录像。[任务006](docs/EXECUTOR_TASK_006.md)与[任务005](docs/EXECUTOR_TASK_005.md)保留为历史。
- `configs/task7_scene.yaml`、`configs/task7_motion.yaml`、`configs/task7_collect.yaml`、`configs/task7_act.yaml`、`scripts/task7.sh`：任务七独立配置和入口，强制核对新安装/数据/模型身份。
- [向左动作设计及本机检查](docs/LEFTWARD_TASK_UPDATE.md)：采集与策略新瓶位均限制在半径2cm圆盘。服务器执行AI已通过[携带路径修复](docs/PREFLIGHT_CARRY_IK_FIX.md)解决左端IK问题，并完成9/9预检和100条采集；该c94cbdd修复已保留。
- [任务007本机验证](docs/LOCAL_VALIDATION_TASK7.md)：新安装中心与圆周八点完整物理诊断、中心图像/录像检查；不等于服务器已采集或训练。
- [任务005本机验证](docs/LOCAL_VALIDATION_TASK5.md)：仅本机小规模检查，不等于服务器已经采集100条、正式训练或完成策略测试。

```bash
cd /home/yang/ACT/R1-
bash scripts/task7.sh preflight --help
bash scripts/task7.sh collect --help
bash scripts/task7.sh approve --help
bash scripts/task7.sh train --help
bash scripts/task7.sh rollout --help
```

按任务单记录每个实际输出路径。不要从“最近目录”猜正式批次，不覆盖旧输出或执行AI已有修复，不用新源码恢复旧批次/旧模型。

训练输入只有头部、左腕两路640×480 RGB和左侧11维实际关节位置。602个token、100步动作块，每个50Hz控制步预测并做时间集成；现有RGB仍为25fps，复用最近图像。不含触觉、瓶位、任务阶段或教师兜底。原HDF5三路RGB格式继续保留，右腕不进入策略。

本轮新数据按用户“重新采集后训练”的授权，在完整技术检查后进入训练；不会伪称用户已逐条人工看过。索引单独保存授权来源与数据SHA256，原HDF5和pending审核表保留原样。正式训练从新模型开始，仅初始化ImageNet骨干，最终只测试预定final.pt一次；失败也交付录像。

![本机脚本向左搬放检查，不是ACT效果](docs/previews/leftward_task/stages.jpg)

## 环境与历史

Python3.11、MuJoCo3.3.7及依赖由 `pyproject.toml`、`uv.lock` 锁定。服务器GPU使用PyTorch2.9.1/torchvision0.24.1配套CUDA12.6轮子；本机CPU环境独立，不安装到系统Python。所有兼容实验复用同一个服务器共享环境。

原 [环境任务001](docs/EXECUTOR_TASK_001.md)、[单次动作任务002](docs/EXECUTOR_TASK_002.md)、[历史采集任务003](docs/EXECUTOR_TASK_003.md)、[历史训练任务004](docs/EXECUTOR_TASK_004.md) 保留。格式细节见 [数据格式](docs/DATASET_SPEC.md)，网络结构见 [ACT说明](docs/ACT_TRAINING.md)；其中旧方向、旧瓶位与旧时长不作为本轮要求。

R1使用官方单臂5自由度模型，O6使用官方左右手URDF与联动约束。版本和校验值见 `configs/models.lock.json`，许可见 [THIRD_PARTY.md](THIRD_PARTY.md)。本仓库不含实体机器人登录或控制代码。
