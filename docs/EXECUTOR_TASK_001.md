# 给服务器执行 AI：任务 001，MuJoCo 场景环境搭建

## 目标与范围

在服务器上运行本仓库的 R1 专业版 F + 左右 O6 + 1 m 方桌 + 药瓶场景，生成验收报告和图片。当前只验收环境；不要训练 ACT、生成虚假的交接成功数据或连接实体机器人。

服务器所有工作放在 **`/home/yang/ACT`** 下。代码 `/home/yang/ACT/R1-`，共享 Python 环境 `/home/yang/ACT/envs/r1-shared`，输出 `/home/yang/ACT/outputs/r1-handover/phase1`。未来兼容实验复用同一环境；不要每次新建环境。

先阅读根目录 `AGENTS.md` 和 `docs/SCENE_SPEC.md`。

## 1. 检查已有目录与系统

读取系统、Python/uv、显卡与磁盘信息；不要把 Python 依赖安装进系统 Python。检查 `/home/yang/ACT` 已有内容，保留原有 ACT 代码、数据和环境。仓库不存在时才克隆：

```bash
mkdir -p /home/yang/ACT
git clone https://github.com/yuanshen571/R1-.git /home/yang/ACT/R1-
cd /home/yang/ACT/R1-
git status --short --branch
```

如 `R1-` 已存在，先确认 remote 是上述仓库且工作区无未提交修改；正确且干净时可 `git pull --ff-only`。不要覆盖其他仓库，不执行强制重置或删除已有目录。路径冲突时先报告具体内容。

若没有 uv，从官方 `https://docs.astral.sh/uv/getting-started/installation/` 安装到 `/home/yang/ACT/tools`；不要修改 shell 全局配置。可先下载官方安装脚本、核对来源，再执行：

```bash
mkdir -p /home/yang/ACT/tools
curl -LsSf https://astral.sh/uv/install.sh -o /home/yang/ACT/tools/install-uv.sh
UV_INSTALL_DIR=/home/yang/ACT/tools UV_NO_MODIFY_PATH=1 sh /home/yang/ACT/tools/install-uv.sh
export PATH="/home/yang/ACT/tools:$PATH"
```

uv 已存在则直接使用。后续依赖安装均由 `scripts/setup.sh` 管理。

## 2. 准备共享环境与官方模型

```bash
cd /home/yang/ACT/R1-
bash scripts/setup.sh
```

脚本使用 Python 3.11 和冻结锁文件。环境、uv 缓存、托管 Python 均在 `/home/yang/ACT` 下；官方模型保存在仓库的 `vendor/`。模型按提交号固定，每个文件校验 Git blob SHA-1。失败时保留错误、核实网络和文件，不更换成其他 R1 机型或五指手。

若现有共享环境没有本项目标记，脚本会停止，不删除或接管它。应先检查来源并向用户报告，不能直接清空。未来增加训练依赖要统一更新锁文件，并继续复用共享环境。

## 3. 无显示器物理检查

```bash
bash scripts/run.sh check --seconds 5
bash scripts/run.sh motion-check
```

第一条静置瓶子，第二条只做小幅空载关节运动。它们都不执行交接。检查 `validation.json` 和 `motion_check.json` 的 `passed` 均为 true。失败时定位真实碰撞、模型或数值问题，不通过关闭物体接触、去掉重力等方式绕过。

可运行集成检查（临时加载 dev 工具不改变共享依赖清单）：

```bash
source scripts/common.sh
uv run --project "$R1_REPO" --frozen --inexact --group dev python -m pytest -q
```

## 4. 生成预览图片

3090 服务器优先尝试 EGL，无需打开桌面：

```bash
MUJOCO_GL=egl bash scripts/run.sh render
```

如果 EGL 失败，记录显卡驱动和错误。若系统已有 OSMesa，可尝试 `MUJOCO_GL=osmesa`；有图形桌面时可用 `MUJOCO_GL=glfw`。不要为了成功截图随意更换显卡驱动或大规模升级系统。缺少系统图形库时报告所需包名和原因。

可交互查看：

```bash
bash scripts/run.sh view
```

无图形桌面时不必启动交互查看器。查看器关节控制滑块仅操作仿真。先交付截图，由用户核对左手掌背、拇指朝向和与前臂连接是否一致；右手是后续安装的目标配置。

## 5. 必须返回的成果

都位于 `/home/yang/ACT/outputs/r1-handover/phase1/`：

- `overview.png`、`left_hand.png`、`right_hand.png`。
- `head_preview.png`、`left_wrist_preview.png`、`right_wrist_preview.png`，明确说明三者未标定。
- `generated/scene.xml`、`generated/scene_metadata.json`。
- `validation.json`、`motion_check.json`、`contact_preview.jsonl`。
- 实际使用的仓库提交号、Python/MuJoCo 版本、EGL 或其他渲染后端、命令成功/失败结果。
- 若做过修复，列出改动文件、原因和复核结果；保留未提交改动供用户审阅。

不要把预览接触 JSONL 当作 ACT 的任务示例。第一阶段交接示例数为 **0**。该环境通过后，下一任务才是双手交接脚本、实际接触抓取和示例采集。
