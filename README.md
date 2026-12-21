# SemCon 真机版（reBot B601-RS + gripper_cheap + D435i + D405）

## 当前入口与离线回放

**默认采用两阶段 Gemini。** [当前规划、回放与使用边界](SYSTEM_PIPELINE_zh.md)说明了分割、物体系跟踪、Inspector 物理反馈和双臂规划。[耗时与限速](SPEED_AUDIT_zh.md)区分历史实机、离线测试和配置值。[早期架构审查](ARCHITECTURE_REVIEW_zh.md)保留了触发整改的现场问题。

`run_real.py` 和 `voice_ui.py` 的默认模型为 `gemini-v22g`，Gemini 3.8 Flash 先给文字动作，再根据 RGB-D 候选图册或整图框定位。Inspector 使用 Gemini。显式指定 `--brain_model gemini-3.8-flash` 可以使用旧单阶段模式，`--brain_model v22g` 会通过 SSH 请求服务器加载 30B 和 LoRA。

### 双臂实机联动（现场调试入口）

```powershell
Set-Location -LiteralPath 'C:\Users\smuac\Desktop\brain\semcon_real_robot-main'
.\run_voice_ui.ps1 --dual_live
```

打开 [语音控制台](http://127.0.0.1:8765)，核对标题“双臂实机联动”。启动仅打开前相机、预热模型。点击“连接并使能双臂”才接通两路电机。**接通前须现场核对左 can1、右 can0、右腕 J6 零偏 −π、两爪空置、工作区清空和硬件急停。** 相邻工程的通道配置相反，不能靠自动探测识别左右臂。存在疑问时保持未连接。

连接后用语音或文字输入任务，点击“规划并预演”。核对本拍和现场后再点击“实机执行本拍”。两臂可以对不同物体同时动作，支持一臂等待，不支持两手共同承载一个物体。实机初始限速为 0.15 rad/s，每拍独立确认。**尚未完成双臂硬件联调。** [接入流程与未覆盖的风险](SYSTEM_PIPELINE_zh.md)列出了软件停止、位置和反馈检查的边界。切换模式前须检查实物支撑与夹持，并在原页面点击“退出”。

### 用前置相机做双臂预演

```powershell
Set-Location -LiteralPath 'C:\Users\smuac\Desktop\brain\semcon_real_robot-main'
.\run_voice_ui.ps1 --dual_preview
```

打开 [语音控制台](http://127.0.0.1:8765)，确认标题为“双臂规划与预演”。用语音或文字描述任务，确认内容后点击“双臂规划与预演”。双臂模式只连接 D435i，不启用机械臂、夹爪、CAN 或腕部相机。视频实时刷新，每次提交取一帧新的 RGB-D 做规划。可查看左右臂节拍和通过联合检查的首拍回放。模拟从双臂拍照位、空爪开始，不读取实际关节角。不确定两臂姿态时请保持剔除点云的选项未勾选。使用语音或提交任务将向 Gemini 发送相应的音频、任务和图像。点击“退出”释放相机。

不带参数的 `run_voice_ui.ps1` 仍会启动单臂实机，可能回零和张爪。仅预演时请保留 `--dual_preview`，单臂的 `--dry_boot` 涉及设备初始化。**如果夹爪可能持物，不要通过重启解除暂停**，真机启动流程仍可能回零和张爪。新控制逻辑未经真机验证。

### 离线回放与测试

在配置好本项目依赖和本地 SAM 2.1 权重的环境中，从项目根目录运行以下命令。它们不会启动机械臂、相机、云端模型或服务器模型。

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python tools/replay_v22g.py runs/dry_green_out/1220_150958/obs_s00.npz --task "Take the green mint tin out of the white box and put it on the table" --responses tests/v22g_example_answers.json
```

第二条命令用录制的 RGB-D 帧、真实 SAM 分割和预设的两阶段回答，只验证第一拍到 V3 编译。此次回放得到 5 个候选，裁剪图 2 对应原分割 4，目标共 5,984 点。输出包含 [编号图册](runs/v22g_replay/1220_165659/candidates_00.jpg)和[编译记录](runs/v22g_replay/1220_165659/replay.json)。每次重跑会分配新目录。仅传入观测文件可单独检查图册。将 `--responses` 及文件名替换为 `--brain_model gemini-v22g` 会向 Gemini 发送图像并产生 API 调用。

双臂离线回放使用已保存的前相机观测。以下例子按照拍摄时双臂均处于拍照位的假设重建自身掩码。对于姿态未知的录像，去掉 `--recorded-at-photo`。

```powershell
python tools/replay_dual.py runs/voice_ui/1220_140904/obs_s00.npz --task "Lift both green tins" --responses tests/dual_tins_answers.json --recorded-at-photo
```

## 早期部署记录

以下保留最初移植时的说明，部分内容已经过期。当前项目已有驱动，上层也已修改。`tests/check_interface.py` 引用了已移除的 `open_real` 接口，不能用于验证当前版本。

仿真评测里正在跑的闭环，换成真机硬件。上层一行没改，换掉的是最底下的 worker，以及 TaskGeo 抓取的计算方式（改到 GPU 上算，方法不变）。

```
run_real.py ── 主进程（GPU）
  brain（看图出 beat）→ compile_beat → 前瞻约束 + 触觉规格 → Executor + TaskGeo → inspector（看图判断结果）
        │  一行一个 JSON，图像走 .npz 路径（SimClient，和仿真相同）
real_worker.py ── 子进程（原来这里是 MuJoCo）
        │
drivers.py ── 机械臂、夹爪、触觉、两个相机：接口留空，由你来写
```

## 文件

| 文件 | 内容 |
|---|---|
| `drivers.py` | **要写的硬件 API**，每个函数的单位、坐标系、符号都写在注释里 |
| `config.py` | **要填的标定值、密钥路径、上层代码路径**；`None` 的没填会拒绝启动并列出来 |
| `real_worker.py` | 仿真 worker 的真机版，命令、参数、返回值与仿真一致 |
| `planner.py` | 点云碰撞检测 + RRT-Connect，来自 `pure_rgbd_ctrl.py` |
| `robot_model.py` | reBot 正运动学、雅可比、连杆凸包（数据来自项目的 USD，在 `assets/`） |
| `run_real.py` | 入口，等于 `fast_v3_er2.main()` 跑一个 episode |
| `taskgeo_gpu.py` | TaskGeo 抓取的 GPU 版，替换原版 `FastRGIPlanner`；`config.TASKGEO_GPU = False` 用回原版 |
| `upper/` | 上层代码的原样副本（2026-12-16 从服务器取），不含权重和密钥 |
| `tests/check_interface.py` | 用虚构硬件把上层闭环跑通，只检查接口 |
| `tests/check_taskgeo.py` | 用拍过的图对比原版和 GPU 版：耗时、显存、第一名抓取是否相同 |

## 首次部署

1. 写 `drivers.py`，填 `config.py`。
2. 服务器上默认直接用 `/home/xchenkp/semcon_er2_v3` 和 `/home/xchenkp/conspace`。换机器时把 `ER2_DIR`、`CONSPACE` 指到 `upper/` 下对应目录，
   并把权重放到 `CONSPACE` 下的同名位置：`outputs/taskgeo_vendor`、`third_party/taskgeo`、`third_party/taskgeo_hf`、`third_party/models/sam2.1-hiera-large`。
3. 主进程和 worker 必须在同一台机器上（图像用文件路径传）。
4. 检查接口，不需要硬件和权重：`python tests/check_interface.py`

## 跑一个任务

只需要给文字指令。图像由程序通过 `drivers.py` 的 `Camera` 自己拍，不用手动传。

```
python run_real.py --tag t01 --task "put the red cup on the plate" --dry_run   # 第一次先加 --dry_run
python run_real.py --tag t01 --task "put the red cup on the plate"
```

**运行前**：物体摆进 D435i 的视野；手臂放到 `Q_PHOTO`（程序不检查）；手里不拿东西。
规划器不检查手臂自碰（和仿真一致），首次运行先看 dry run 的路径，保持低速，急停放在手边。

**`--dry_run`**：真实拍照、调用模型，只规划一个 beat，手臂不动。规划出的动作存成 `dry_*.json`。

**程序自动做的事**：

1. 张开夹爪，D435i 拍当前画面。
2. SAM 2.1 把画面分割成带编号的区域。
3. brain 收到指令、原图、编号图和历史记录，给出下一个 beat。初始画面质量太差时，会再加一张腕部近照。
4. 执行 beat。抓取前 D405 通常会自己凑近再看一眼。
5. 重新拍照，inspector 对比前后图像，判断这一步做到没有、任务是否完成。
6. 没完成就用新图回到第 2 步。判定完成或到上限（`--max_beats` 8、`--max_brain_calls` 14）就停止。

**结束时**：终端问任务是否成功，输入 `y` 或 `n`。只用来记录成功率，不影响执行。

**指令怎么写**：写清物体和目标位置，不用写步骤，拆解由 brain 做。有相似物体时写出区别，如 `the red cup on the left`。
建议用英文：仿真评测的指令都是英文，中文没有测过。

**结果**：在 `runs/<tag>/<时间>/`，有每步图像、`episode.json`（模型回答和执行记录）、`video.mp4`（dry run 没有视频）；
每次的汇总追加在 `runs/<tag>/episodes.jsonl`。

每条命令只跑一个任务，每次都会重新加载 SAM 和 TaskGeo。

## TaskGeo 的 GPU 版

权重、64 个候选、公式、阈值、随机数都和原版一样，只是把逐个候选在 CPU 上算的部分改成在 GPU 上一起算。
留在 CPU 的只有抽随机数（要保持原版的顺序）和上层传进来的约束判断。推、按用的指尖模式（`taskgeo_tip.py`）没有改。

在服务器（RTX PRO 5000）上用评测存下的图测了 112 次抓取查询。SAM 和 TaskGeo 同时加载，卡上还有别的任务。
图分 6 批，每批取中位数，下表是各批中位数的范围：

| 图像 | 原版 | GPU 版 | GPU 版最慢一次 | 第一名抓取相同 |
|---|---|---|---|---|
| D435i 视角 1280×720 | 1.57–2.61 s | 0.17–0.22 s | 0.72 s | 55 / 56 |
| 腕部近看 848×480 | 2.18–3.60 s | 0.20–0.43 s | 0.84 s | 55 / 56 |

SAM 和 TaskGeo 一起，PyTorch 分配的显存峰值是 3.9 GB。程序启动后的第一次查询要多花约 1–2 s。

**结果不是逐位相同。** 不同的 2 次里，两边前几名的分数都只差千分之几。剩下的差异有两个来源：

- 从上往下的候选，按构造有一个点正好在指垫边缘上，算里还是算外由双精度的最后一位决定。只把原版的输入改动最后一位，它自己也会这样变，
  只是次数少一些：同样 80 次查询，原版有 4 个候选换了档次，GPU 版有 12 个（共约两千个一档候选）。
- 网络的单精度舍入不同，一档候选的分数差中位数是 3e-5。

5070 上没有测过，到真机电脑上用自己拍的图跑一次：

```
python tests/check_taskgeo.py runs/t01/*/obs_s*.npz runs/t01/*/wrist_*look.npz
```

- RTX 50 系列需要 CUDA 12.8 或更新的 PyTorch（2.7 以上），旧版 PyTorch 不支持这一代显卡。
- 点越多越慢：D435i 用 1280×720、D405 用 848×480（`config.py` 的默认值，和评测相同），再调高只会变慢。
- 腕部近看还嫌慢时，可以设 `TASKGEO_VOXEL = 0.0015`：先把点云降到 1.5 mm，耗时基本不再随分辨率变化，但选出的抓取可能和原版不同。

## worker 各段的来源

| 段 | 方法 | 来源 | 和仿真的不同 |
|---|---|---|---|
| 1 状态与时间 | `_step_ctrl` `_after_step` `_keep_holding` `tactile` `arm_contact` | base / v1 / v3 | 重写，读写的是 `drivers.py` |
| 2 相机 | `capture_v1` `wrist_capture` `self_mask` `_record` | v1 / wrist | 重写；深度取多帧中值再双边滤波 |
| 3 逆运动学 | `_solve_ik_single` `solve_ik` `track` | base / v3 | 同一个阻尼最小二乘；6 轴没有零空间，去掉那一项；换 reBot 的种子 |
| 4 夹持 | `_regulate` `squeeze` `open_gripper` `feel` | v1 / v3 | 照搬，手指按限速移动；`open_gripper` 等手指走完才返回 |
| 5 受阻 | `_arm_reset` `_arm_blocked` `_blocked_result` | v1 | 照搬；停住时改为向真机发当前位置 |
| 6 运动 | `exec_path` `move_linear` `plan_path` `env_tree` `retract_photo` | v1 | 照搬 |
| 7 腕部观察 | `wrist_look` | wrist | 照搬 |
| 8 选接触 | `reach` `share` | v3 | 照搬 |
| 9 接触中走轨迹 | `follow` `leave` | v3 | 照搬，速度按实测时间算 |
| 10 放置 | `goals` `set_down` `ease_in` `carry_photo` `lift_off` | v3 / `ease_in_fix.py` | 照搬 |

“照搬”指方法体由脚本从正在跑的源码里切出来，只做了表里写的替换。

## 真机上必须不同的地方

1. **保持线程** `_keep_holding`：仿真在等模型和规划时时间是停的，真机不停。动作之间它重复发送上一个目标，并继续做力控，防止拿着的东西掉。
2. **限速**：一步需要的关节速度超过 `JOINT_SPEED_MAX` 时，把这一步拆成多个周期。路径不变，只是变慢。
3. **手臂受力**：仿真直接读每个连杆的接触力；真机用 `external_force()` 减去手指上的力，所以不知道是哪个连杆，靠近肘部的碰撞会被低估。
4. **成功与否**：仿真从内部状态打分；真机在 episode 结束后由操作者输入 y/n。
5. **dry_run**：运动命令返回“没有动”，不会假装成功。

## 标定约定

- 世界系 = 机械臂 `base_link`。夹爪系 G：原点在两指垫中间，x 为闭合方向（finger 1 在 +x 侧），z 从手掌指向物体。
- 相机外参用彩色光学系：x 向右，y 向下，z 向前。
- D435i 要装在机械臂**对面**，朝着机械臂：brain 的 prompt 里就是这样描述的。
- `Q_PHOTO` 要让手朝下，并且不挡住 D435i 的画面。按 USD 的运动学，手垂直朝下时 TCP 最高只到底座平面以上约 0.23 m。
- `T_LINK6_TCP` 默认值（TCP 在 link6 前 139.5 mm）是建 USD 时的假设，要在实物上量。
