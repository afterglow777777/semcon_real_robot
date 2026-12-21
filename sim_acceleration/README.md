# 单臂加速审阅与离线复现

**[单臂加速开关与动态跟随测试](../FOLLOW.md)** · 在真机配置中设 `ONLINE_FOLLOW = True` 或启动时加 `--online_follow`，两指抓取自动跟随。仅查看相机效果请用 `follow_preview.py`。

基于真机仓库 `28ac34e` 的 reBot B601-RS 六轴模型。独立目录，默认不加载。这里没有机械臂下发、相机采集、模型 API 请求或上层策略改动。切换分支后，原来的真机命令仍走原路径。

## 最新单臂碰撞加速

从仓库根目录运行 `python -m sim_acceleration.bench_collision --json my_speed.json`。缺少 UFCA 或 Ruckig 时加 `--collision-only`。[下载、预热、同机对照结果与算法说明](COLLISION.md)。新实现通过 `fast_collision=True` 显式启用。下面原有的 bench_single 数据保留为旧版基准。

## 今天先看单臂

| 顺序 | 文件 | 用途 |
|---|---|---|
| 1 | [single.py](single.py) | 已知目标移动后搬移相对抓姿，从交接状态重算一段自由空间轨迹，按现有碰撞模型复核 |
| 2 | [ik.py](ik.py) | 从机器人的实际运动学链、TCP 和限位构造 UFCA 6R 求解器，批量解分支，用原模型 FK 复核 |
| 3 | [taskgeo.py](taskgeo.py) | 可选。沿用仓库 GPU 计算，去掉隐藏面补全的虚拟点，保留观测接触拟合和评分 |
| 4 | [check_single.py](check_single.py) 与 [bench_single.py](bench_single.py) | 离线拒绝测试、分段计时和调用示例 |

单臂不依赖双臂调度、Isaac、C 编译、Brain 或 Inspector。GPU 抓姿模块也可以单用。任务层仍负责选择接触对象、部位、时序和验收。下面所有命令从仓库根目录执行。

```bash
# 已有 UFCA 编译版的父目录应当包含 ufca_ik/ufca_ik_c.py 和匹配平台的原生库
export PYTHONPATH="$PWD:$UFCA_VENDOR:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m unittest sim_acceleration.check_single -v
python -m sim_acceleration.bench_single
# 另有本项目 Conspace、TaskGeo 依赖和权重的 CUDA 环境可运行这一条
PYTHONPATH="$CONSPACE:$PYTHONPATH" python -m sim_acceleration.bench_single --with-taskgeo
```

实测环境为 Linux、NumPy、SciPy、UFCA C++ 绑定、Ruckig 0.19.4。没有打包第三方二进制或权重。通过 `python -m` 从根目录加载，避免与第三方同名的 taskgeo 模块冲突。服务器现有环境可将 `UFCA_VENDOR` 设为 `$HOME/semcon_accel_lab/vendor`、`CONSPACE` 设为 `$HOME/conspace`，在 `$HOME/envs/xchenkp` 的 Python 环境中将 `$HOME/semcon_isaac_v0/libs` 加入 PYTHONPATH 以找到 Ruckig。

## 接入边界

1. 在长期存活的 worker 初始化一次 `SingleArm(checker, limits)`。checker 使用实机标定后的 `PureRGBDController`，包含实测 TCP、桌高、相机外壳和关节限位。limits 是 3×6 的速度、加速度、jerk 上限，单位为 rad 和秒。每个工作线程独占 checker。测试里的相机位、空载限速和默认模型仅用于离线数据。
2. 首次看见物体，由 TaskGeo 产生候选。批量可达性可调用 `verified_batch(arm.solver, arm.model, targets, q)`。每个目标返回距同一参考关节角最近的合格解或 None。仍由原系统检查接触、碰撞和后续可达性。遇到无解或需要绕障时，保留原有多解搜索和 RRT-Connect。
3. 跟踪器确认同一刚体后，按 `T_new @ inv(T_old) @ T_tcp` 更新候选。三个 T 都是基座系下的 4×4 位姿，平移用米。相机观测、物体身份、相对抓姿和坐标系必须一致。物体发生形变、姿态不可信、遮挡过久或接触面改变时重新观测。这个函数不从图像估计位姿。
4. 只对接触前的自由空间段或已有持物包络的搬运段调用下例。每次重算都要验证环境、手指与载荷。夹爪动作、允许接触、直线插入、力控和验收继续走原系统。

```python
from sim_acceleration.single import SingleArm, Rejected, transport

# 初始化一次。以下变量来自当前 worker 的标定、状态和观测。
arm = SingleArm(checker, limits, hz=120)

# 每次更新时，在规划线程读一致的快照。用同一单调时钟计算绝对截止时间。
goal = transport(old_object, new_object, cached_pregrasp)
try:
    result = arm.replan(
        state,
        goal,
        revision=(object_id, observation_id, scene_id),
        expires=observed_at + validity_s,
        tree=env_tree,
        open_w=jaw_width_m,
        held_pts_tcp=payload_or_none,
    )
except Rejected:
    result = None
# 只记录对照。切换前必须再次读最新版本和交接状态。
usable = result is not None and result.current(latest_revision, measured_state, tolerance)
```

state、measured_state 和 tolerance 均为 3×6，依次为关节角、速度、加速度及其对应容差。树来自现有 worker 的 env_tree，保留避让点。持物时提供 TCP 系下 N×3 载荷点，空手才传 None。目标点默认末速和末加速度为零。结果携带 times 和 states，接入者负责丢弃所有过期、异常或状态不匹配的结果。

**请勿把 120 Hz 采样点直接传入现有 exec_path。** 当前 real_worker.py 会重新分配段长，每小段下限 0.25 秒。时间戳会丢失，路径也会变慢。建议先在旁路记录新结果，同时保留原执行链。动态接管需要支持时间戳和连续交接的控制器、制动保护、独立自碰撞和硬件限位检查。原 planner.py 不查机械臂自身连杆相撞。采样碰撞检查也无法保证两采样点之间完全无碰。

## TaskGeo 可单独切换

在 run_real.load_models 设置好依赖路径之后，原 GPU 安装和 load 调用处可在测试副本中用下面的代码构造。只在启动单线程阶段使用。退出作用域会恢复原工厂，已构造的实例保留选项。若上层延迟创建 planner，要包住实际创建点。回退可传 completion=True 或直接用原入口。

```python
from sim_acceleration.taskgeo import building

with building(getattr(C, "TASKGEO_VOXEL", None), completion=False):
    models = load()
```

首次运行要用独立样例预热加载好的同一实例，之后保持常驻。GPU 计时在调用前后同步。预热仅处理离线样例，禁止为预热下发动作。识别新物体、建树、调用 TaskGeo、试多个抓姿、绕障和失败恢复均属于正式任务开销。

## 预热后实测

服务器 RTX PRO 5000 72GB Blackwell。命令为 `python -m sim_acceleration.bench_single --with-taskgeo`。先创建模型、求解器、预热两种 TaskGeo、批量 IK 和三种单臂路径，看到 READY 后才采样。单臂 IK 和轨迹检查在 CPU 上运行。

表内为 P50 / P95，单位毫秒。各列独立测 30 次。短段和长段各有 400 个合成障碍点，持物组有 20,000 个环境点和 128 个载荷点。使用固定起点、无绕障的可行目标，按 120 Hz 采样。表中距离为 TCP 两端直线距离中位数。

| 模块 | 空手 9.3 mm | 空手 203 mm | 持物 9.3 mm |
|---|---:|---:|---:|
| 点云建树，另计 | 0.15 / 0.17 | 0.15 / 0.18 | 6.55 / 7.14 |
| 搬移抓姿 | 0.154 / 0.192 | 0.149 / 0.177 | 0.201 / 0.229 |
| 输入检查 | 0.012 / 0.017 | 0.012 / 0.015 | 0.017 / 0.019 |
| 单目标 IK 和 FK 回算 | 0.662 / 0.991 | 0.646 / 0.883 | 0.557 / 0.962 |
| Ruckig 时间参数化 | 0.022 / 0.030 | 0.022 / 0.026 | 0.022 / 0.042 |
| 采样、限位检查 | 0.133 / 0.199 | 0.241 / 0.426 | 0.125 / 0.312 |
| 逐段碰撞检查 | 8.44 / 11.43 | 19.17 / 22.52 | 12.74 / 17.77 |
| **复用环境树的单段总耗时** | **9.50 / 12.83** | **20.38 / 23.58** | **13.62 / 19.13** |
| 轨迹自身时长，秒 | 0.53 / 0.68 | 1.29 / 1.35 | 0.48 / 0.63 |

总耗时逐次测量，各分项分位数不能直接相加。模拟限速采用 1 rad/s、2 rad/s²、10 rad/s³，不能当作真机配置。没有测量机械臂运动时间。

| 初次规划的独立计算 | P50 / P95，毫秒 | 样本 |
|---|---:|---|
| 批量 64 个 TCP 目标，含分支过滤和 FK 复核 | 6.57 / 7.44 | 10 批，同一组随机可达位姿，64/64 有解 |
| GPU TaskGeo 完整补全 | 184.86 / 240.42 | 12 个合成点云，每组交错测两次取均值 |
| GPU TaskGeo 仅观测面 | 138.93 / 197.49 | 同一组，单物体，top_down=True |

这次关闭补全的中位耗时下降约 25%。按变换矩阵保留六位小数比较，候选集合相同 12/12，第一名相同 5/12。排名变化需要在实际物体上看抓取结果。没有据此推断成功率。

### 从 Contact Beat 到动作

- 已有明确的预抓取 TCP、最新物体位姿和有效场景树，表中的单段总耗时适用于直接可行的自由空间段。
- 首次收到语义 Beat 时，还可能需要新图像、定位与分割、深度处理、TaskGeo、多个候选和多段验证。若目标或环境变化，要把本次重建和重试计入。树只能在环境版本一致时复用。整拍耗时应从接收 Beat 到输出全部可执行段计时，另记机械运动和 Inspector 等待。本次未接入这些上层环节，未测得整拍总延迟。
- 预热排除进程启动和首次内核加载。代码不会以预热为名提前缓存正式任务的解。若真机每次启动新进程，需要常驻服务才能获得稳定的热启动表现。

### 与现有进程共存

本仓库和第三方 TaskGeo 都有名为 planner 的模块。原本上层和真机 worker 分进程的部署可以保留。联合基准将仓库 planner.py 用独立名字加载，避免覆盖 TaskGeo 的 planner。接入时勿在同一进程把两个模块都导入成顶层 planner。

## 可选双臂参考

首版单臂实现见 [首笔提交](https://github.com/afterglow777777/semcon_real_robot/commit/6d8693bbb0b03d948d12c91bd44a06640684468e)。最新单臂版本请看当前分支。可选的 [Isaac 双臂文档](isaac/README.md)、timing.py、axis.c 和 Makefile 全部可跳过。
