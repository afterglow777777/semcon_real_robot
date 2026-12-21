# B601 单臂加速、真机动态抓取与相机预览

在 GitHub 文件列表上方点击分支下拉框，搜索 `codex/sim-acceleration-review`。默认的 main 没有本补丁。建议在真机电脑另建目录，保留原来的标定、驱动和权重。

```bash
git clone -b codex/sim-acceleration-review --single-branch https://github.com/afterglow777777/semcon_real_robot.git semcon-follow
cd semcon-follow
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
```

已在同一分支的完整副本可用 `git pull --ff-only`。以前只下载 sim_acceleration 和 assets 的稀疏副本需要先用 `git sparse-checkout disable`。新旧文件冲突时保留原工控机目录，另行克隆。

## 在线跟随与运动下发

使用整个分支，包括 upper/semcon_er2_v3/fast_v3_er2.py。需要本机已经能运行原版真机程序并已完成驱动、相机和夹爪标定。请先阅读下方环境与预览说明。

在 SEMCON_REAL_CONFIG 指向的配置文件中设置一次：

```python
ONLINE_FOLLOW = True
```

此后原命令的每次两指抓取都会自动锁定目标并持续检测，无需人工框选、触发重算或在物体移动时操作开关。也可只在本次运行使用 `--online_follow`，自动启用加速。两种方式均默认沿用原有 Brain 和 Inspector 配置。禁用跟随用 `--no-online_follow`。未配置时保留旧行为。

```bash
# 无硬件。使用仓库中的模拟驱动，目标在接近时横移
python tests/check_follow_guard.py
python tests/check_recovery.py
python tests/check_live_route.py
python tests/check_interface.py --online_follow --drift --only place
# 模拟驱动，真实分割和 TaskGeo。按本机安装位置传 --conspace 和 --er2
python tests/check_interface.py --online_follow --obstacle --only place --real_models
python tests/check_interface.py --online_follow --tip-over --only place --real_models

# 读取真机相机和模型，只做规划。不会下发运动，无法验证运动中的跟随
python run_real.py --tag follow_check --task "pick up the cup" --online_follow --dry_run

# 实际下发。仅在隔离的工作区、硬件限速和独立保护措施经现场验证后运行
python run_real.py --tag follow_live --task "pick up the cup" --online_follow --max_beats 1
```

**不要用手在运行的机械臂旁移动目标。** 用隔离的滑台、传送带等产生扰动。人员始终留在防护区外。软件的深度、力和时效检查不提供人员保护或完整自碰保护。现场风险评估和保护措施参见 [OSHA 机器人系统安全指南](https://www.osha.gov/otm/section-4-safety-hazards/chapter-4)。

- 从 V3 确定两指抓取目标开始，worker 持续读前置 RGB-D，使用首帧点云投影、SAM 2.1 视频分割和刚体配准。该路径跳过抓取前的腕部探视，避免为近看额外移动。抓后保留原验收。前置相机跟随期间暂停复用同一相机录制视频。
- 在已通过 V3 约束的候选中，优先选在桌面多个方向平移后仍有连续逆解的抓法。小幅运动时在物体坐标系内复用选中的抓法。预抓取位姿移出可达范围时，沿原接近方向减小预留距离，最小 4 cm。更新预抓取与接触目标。按实测关节位置及上一段规划速度、加速度重算 Ruckig 短步，利用实机模型复核局部碰撞，通过原 worker 的 _step_ctrl 和 Arm.send_q 下发。驱动没有实测关节速度、加速度接口，无法保证硬实时。抓取时等待位置稳定才调用原 squeeze，闭爪启动后不再追逐目标。后续提起、搬运和放置保持原流程。
- 只控制抓前的局部跟随。相机必须提供新曝光的对齐深度帧。目标看不清时保持当前位置，恢复条件见下文。帧过期、相机中断、目标大幅跳变、无连续逆解、触力异常或局部障碍可使任务停止，不回退执行旧轨迹。最终接近时长期被夹爪挡住也可能停止。配置中的运动限速继续有效，跟随阶段额外限制为 0.30 rad/s 或更低。全段超时 45 秒，帧时效上限 200 ms。大范围移动、持续高速运动、遮挡下抓取均未验证。
- 查启动日志 `Online follow: True` 和本次运行目录的 `follow.jsonl`。goal、tcp 单位为米，err_mm 是到抓姿的平移距离，age 是观测年龄秒数，updates 统计累计位移超过 2 mm 的目标更新次数。预览脚本只使用虚拟机械臂，不调用运动下发。
- 测试在模拟硬件上进行。真实相机受遮挡、曝光、标定、显存和驱动时延影响。worker 会单独加载视频分割权重，需额外显存。设备端用 `SEMCON_SAM2` 指向 SAM 2.1 large 模型目录。

## 路径和抓姿何时重算

打开 ONLINE_FOLLOW 即生效。路径更新发生在 real_worker.py 的 follow_grasp 内，同一拍不用重新询问 Brain。两指抓取分为到预抓点的自由运动 pre、最后沿抓取方向接近的 in。提起、搬运和放置沿用原流程。

1. 每次新观测都对当前抓姿求 IK，用 Ruckig 重算下一段关节轨迹。每次只下发一个经过限速和局部碰撞检查的设定点。
2. 在 pre 中，用原场景和实时 RGB-D 障碍检查前方路径。每帧前看至下一路点，最大关节变化 0.16 rad。预抓 IK 相对上次路径终点有任一关节变化超过 0.03 rad 时，重新检查能否直达，若能即替换旧中间点。原路被挡或新终点不能直达时，保持实测位置，调用 planner.py 的 RRT-Connect 重新找路。单次搜索预算 1.2 秒，最多 4 次搜索，候选路径按 0.012 rad 或更小的关节步长复核。搜索完成后等待新观测，再检查下一段。终点被占用、超时或没有可用解时停止。in 阶段保持局部跟随，禁止在手指已靠近物体时绕障横扫。
3. 临时丢失时停住并持续观测。若原抓姿因倾斜超过 15° 或连续两次表面不匹配而失效，或连续丢失达到 250 ms，进入恢复。继续用同一 SAM 视频跟踪流，最多等待 4 秒。要求遮挡、深度、颜色、面积和位置通过筛选，至少 4 帧且跨度至少 250 ms。与窗口首帧相比，点云中位位置偏移不超过 3 mm，双向最近邻距离的 95 分位均不超过 5 mm。持续不可见、无法区分或不稳定时停止。不会在完全不可见时推测抓点。外观相似的物体仍有误匹配风险，需在隔离工位验证。
4. 通过后从同一张新 RGB-D 重建目标和环境，重置跟踪参考，重新运行 TaskGeo、抓放可达性、IK 和路径规划。保留原任务、放置目标和整拍 45 秒接近时限。仅允许一次自动重算抓姿，仅限未指定抓取部件、避让或留置对象、朝向的整物两指 to_point / line。其他情况需要重新确认语义，停止本次抓取。重算失败不执行旧路径。

日志 follow.jsonl 中，route_direct 表示更新了直达路线，reroute 记录重新搜索的原因、路点数 via 和计算毫秒 ms。hold_for_reseed 表示旧抓姿失效，reseed 记录新参考的稳定帧数和时间。reseed 本身不代表夹取成功。episode.json 的 reacquisition.previous 保存第一次候选，chosen 和 online_follow 记录重算结果。follow_reacquired.npz 是最近一次恢复使用的现场图像和掩码。

## 环境

复用真机 Python 环境。服务器测试用 Python 3.12、CUDA PyTorch、Transformers 5.10.4、NumPy、SciPy、OpenCV、SAM 2.1 large、本项目 Conspace 及 TaskGeo 权重。流式 SAM 用到 Transformers 的视频接口。安装缺少的依赖时使用独立环境，避免覆盖生产环境。Linux 上的 UFCA 需 C++ 动态库。

```bash
python -m pip install ufca-ik==0.2.2 ruckig==0.19.4
python -c 'from ufca_ik.ufca_ik_c import UfcaIKC; import ruckig'
```

若 UFCA 缺少 libufca_ik.so，可在 ufca_ik 的包目录中运行 `g++ -O3 -march=native -std=c++17 -shared -fPIC -o cpp/libufca_ik.so cpp/ufca_ik.cpp`。已有独立编译版可将其父目录加入 PYTHONPATH。预览默认从 ~/conspace/third_party/models/sam2.1-hiera-large 加载 SAM，路径也可用 SEMCON_SAM2 指定。

## 1. 无硬件验证

```bash
python tests/check_real_fast.py
python tests/check_interface.py --accelerated --only dry
python follow_preview.py --demo --headless --frames 32
```

前两条是运动学、碰撞和虚拟硬件接口测试。最后一条需要真实模型权重，模拟目标沿基座 Y 方向移动 35 mm。图像合成时物体固定，合成完成后记录模拟帧时间。日志中 shift_mm 是相对首帧位移，candidate_tcp 是首选候选，T_base_tcp 是当前选中抓姿，空值表示没有新鲜可用的选择。模拟 contact 仅表示虚拟轨迹到达。

## 2. 用真机前置相机看动态跟随

在已配置的真机工程中合入本分支时，保留自己的 config.py、drivers.py 和标定文件。使用独立副本时，设置 SEMCON_REAL_CONFIG 指向标定配置，C.DRIVERS 应为可导入的硬件驱动模块名。若它仍叫 drivers，新副本的同名文件是占位接口，请将自己的驱动放进新副本，或将模块另取名并设好 PYTHONPATH。配置中还需指定 CONSPACE 和 ER2_DIR。避免同时启动两个相机进程。

```bash
# 改成工控机上的真实路径
export SEMCON_REAL_CONFIG=/path/to/your/config.py
export SEMCON_CONSPACE=/path/to/conspace
export SEMCON_SAM2="$SEMCON_CONSPACE/third_party/models/sam2.1-hiera-large"
python follow_preview.py
```

只初始化前置相机，不创建 Arm、Gripper、Touch，不下发动作。要求 TABLE_Z、T_BASE_FRONT、Q_PHOTO 已标定，深度以米计并对齐 RGB。将机械臂保持在视野外，框选物体后按 Enter，等 PREVIEW READY 再挪物体。看屏幕上的位姿轴、位移和 runs/preview-*.jsonl，按 q 退出。无显示器可按实际像素传 `--box x1 y1 x2 y2 --headless`。无需 Brain 或 Inspector API。

跟随器使用首帧场景和抓取集合，用流式 SAM、深度配准更新刚体位姿，模拟从 Q_PHOTO 起步的机械臂。follow 为跟随，wait 为等待，go_in 为虚拟接近，break 为停止。目标遮挡时可能沿用旧估计，长时间不确定则退出。静态障碍不随帧重建，未做人员或自碰保护。未验证实物接触和滑移，不能将预览输出直接接到驱动。动态目标与手进入作业区的测试只在机械臂不运动时进行。

## 3. 开启真机规划加速

```bash
python run_real.py --accelerated --dry_run --tag fast01 --task "pick up the cup"
```

此命令使用真机相机和配置的模型 API，只规划一拍。确认两行 [accelerated]，并检查输出目录的 dry_*.json 与 episode.json 中的 acceleration_stats。需要真实执行时，完成现场路径、标定和安全检查后，在原有真机启动命令增加 `--accelerated`。跟随与加速均未启用时走旧实现。

| 模块 | 开关效果 |
|---|---|
| TaskGeo | 启用 GPU ObservedPlanner，关闭隐藏面虚拟补全 |
| 逆运动学 | 对附近解启用 UFCA，用实际 RobotModel 回验 FK 和限位，无合适解保留旧求解器 |
| 碰撞 | 对满足条件的关节段使用保守包络，未证明净空时回到原检查 |
| 控制与验收 | 保留原 RRT、轨迹下发、触觉、Inspector。此开关不启用物体动态追踪、Ruckig 硬件下发或新的抓空判断 |

本次加速入口没有修改硬件速度限制。单独的预览命令不随真机执行自动启动。未在物理 B601 上验证。
