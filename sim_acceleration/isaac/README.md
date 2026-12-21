# Isaac 双臂加速参考

这一层从抽屉仿真的 F1 版本整理，使用 Elfin 3 和指定相机外参。真机单臂路径完全不依赖这里。没有同步仿真任务控制器、模型密钥、专用二进制、数据和权重。

## 计算流程

1. [arm.py](arm.py) 把静态点云转为距离场，抽屉单独建场，可移动物体独立更新。用 UFCA 批量求连续路径的关节分支。C 的 axis_profile 前向、反向限制关节路径进度，再对采样速度做拉伸。
2. [choose.py](choose.py) 并行评估抓放组合，复用路径片段，缓存不同排列的代价。相机标定、颜色识别、抽屉几何和槽位选择只为重放该实验保留。碰撞体、目标分配和搜索方式尚未适配真机。
3. [axis.py](axis.py) 批量计算双臂连杆和持物包络的采样位置，用 GPU 做分簇距离筛选。进度图 F 的每个格子对应左右臂各自的一个路径位置。先测代表格，只有剩余不确定的区域再细查。
4. [timing.py](../timing.py) 和 [axis.c](../axis.c) 从终点反向计算离散最短剩余步数。step 用当前位置和进度速度选择下一步，考虑当前通行上限和模拟刹停矩形。单臂可等待另一臂。这里的刹停模型只约束进度，真实制动、延迟和跟踪误差需独立验证。
5. [follow.py](follow.py) 的 Program.moved 针对桌面平移、偏航或抽屉滑动，只重算接触前后两段，保留已走前缀，重算受影响的图行或列，再更新剩余代价。视野估计和遮挡记录依赖固定场景。仅有局部候选路径，未实现真机异步接管。
6. [motion.py](motion.py) 和 [guides.py](guides.py) 保留较早版 12 轴同步 Ruckig、笛卡尔样条和虚拟障碍物软代价。软代价只调整候选顺序。F1 回放使用进度图，未混用早期策略训练权重。

旧版回放观测到速度峰值达上限的 1.07 倍。审阅版改为按每条边最慢关节所需时长重采样，再复核新路径。超速、越界、碰撞、不可达或错过交接点时拒绝。当前检查依赖离散采样，未覆盖完整的加速度、jerk、自碰撞或接触动力学。对环境的局部变化仍应检查另一臂和其他受影响路径。

## 运行

进度图核心只有 NumPy、make 和 C 编译器依赖。以下从仓库根目录执行。

```bash
make -C sim_acceleration test
```

GPU 回放另需单臂环境、CUDA PyTorch、OpenCV、Conspace 及 Elfin 资产。使用镜像自带的 fine.npz 或用安装了 pxr、trimesh 的 Python 从相同 USD 生成。下面为实验服务器路径。

```bash
export CONSPACE="$HOME/conspace" CONSPACE_ROBOT=elfin
export PYTHONPATH="$PWD:$HOME/semcon_isaac_v0/libs:$CONSPACE:$HOME/semcon_accel_lab/vendor:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
cp ~/semcon_drawer_v2_f1/fine.npz sim_acceleration/isaac/
# 无缓存时使用 python -m sim_acceleration.isaac.fine
python -m sim_acceleration.isaac.replay ~/semcon_drawer_v2_f1/runs/x_mo_a0/initial.npz
```

## 热启动离线结果

同一已记录 RGB-D 首帧，先构建完整方案并预热 3 次。正式注入 30 次位置和偏航扰动，平移 1–6 cm，偏航变化不超过 0.44 rad。计时包括局部 IK、重新定时、场景检查、双臂图更新和求值。GPU 同步后记录。额外全图对照在计时之外。

| 指标 | P50 / P95 |
|---|---:|
| 含拒绝的全部 30 次更新 | 80.02 / 105.80 ms |
| 20 次接受的更新 | 87.04 / 109.58 ms |
| 独立 147×161 进度图求值，200 次 | 0.045 / 0.047 ms |
| 已有进度图的单次 step，200 次 | 0.016 / 0.017 ms |

10 次因场景碰撞检查拒绝。20 次接受的结果中，剩余区域与逐格重算相比差异为 0 格，交接前已走前缀变化为 0，采样峰值速度未超过上限。进度图求值不含碰撞图构建。接受率只反映该首帧扰动后的局部可行性，无法代替整局成功率或硬实时保证。
