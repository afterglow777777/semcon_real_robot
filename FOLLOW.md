# B601 单臂加速与动态跟随预览

在 GitHub 文件列表上方点击分支下拉框，搜索 `codex/sim-acceleration-review`。默认的 main 没有本补丁。建议在真机电脑另建目录，保留原来的标定、驱动和权重。

```bash
git clone -b codex/sim-acceleration-review --single-branch https://github.com/afterglow777777/semcon_real_robot.git semcon-follow
cd semcon-follow
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
```

已在同一分支的完整副本可用 `git pull --ff-only`。以前只下载 sim_acceleration 和 assets 的稀疏副本需要先用 `git sparse-checkout disable`。新旧文件冲突时保留原工控机目录，另行克隆。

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

此命令使用真机相机和配置的模型 API，只规划一拍。确认两行 [accelerated]，并检查输出目录的 dry_*.json 与 episode.json 中的 acceleration_stats。需要真实执行时，完成现场路径、标定和安全检查后，在原有真机启动命令增加 `--accelerated`。省略该开关即走旧实现。

| 模块 | 开关效果 |
|---|---|
| TaskGeo | 启用 GPU ObservedPlanner，关闭隐藏面虚拟补全 |
| 逆运动学 | 对附近解启用 UFCA，用实际 RobotModel 回验 FK 和限位，无合适解保留旧求解器 |
| 碰撞 | 对满足条件的关节段使用保守包络，未证明净空时回到原检查 |
| 控制与验收 | 保留原 RRT、轨迹下发、触觉、Inspector。此开关不启用物体动态追踪、Ruckig 硬件下发或新的抓空判断 |

本次加速入口没有修改硬件速度限制。跟随预览和真机执行为独立进程。未在物理 B601 上验证。
