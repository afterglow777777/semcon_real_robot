# 单臂碰撞检查加速

本次更新位于 `codex/sim-acceleration-review` 分支。原始真机入口和驱动保持不变。以下命令只使用仓库模型和合成数据，不连接设备，不发送动作。

## 在真机电脑测速

如果已有该分支的干净副本，在仓库根目录运行 `git pull --ff-only`。若当前电脑有真机定制代码，可在另一个目录直接取最小测试集。下面的命令会创建新目录。

```bash
git clone --depth 1 --filter=blob:none --sparse -b codex/sim-acceleration-review https://github.com/afterglow777777/semcon_real_robot.git semcon-speed
cd semcon-speed
git sparse-checkout set sim_acceleration assets
```

如已下载单臂压缩包，解压到新目录即可。从包含 planner.py、robot_model.py、assets 和 sim_acceleration 的根目录运行。建议在空闲 CPU 上重复采样，固定线程数。Windows 可以省略第一行。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m sim_acceleration.bench_collision --json my_speed.json
```

完整基准需要 NumPy、SciPy、Ruckig 和 ufca_ik 的 C++ 绑定，依赖配置见 [README](README.md)。缺少后两项时用下面两条，只需 NumPy 和 SciPy。

```bash
python -m sim_acceleration.bench_collision --collision-only --json my_collision.json
python -m sim_acceleration.check_collision
```

完整环境另可运行 `python -m unittest sim_acceleration.check_single -v`。两组单臂测试各使用一种后端。计时在所有模式各预热三次后开始，按相同输入交替新旧顺序，每种情况测 30 次。没有预先缓存要比较的路径判定。查看 single_segment 行可读到单段总计算时间，collision 行仅含碰撞计算。精简模式使用合成关节曲线，不输出单段规划总耗时。

## 同机实测

[原始汇总](collision_results.json) 来自服务器 CPU，使用仓库默认几何和测试位姿。表内单位为毫秒。短段约 1 cm，长段约 20 cm。空手场景有 400 个环境点，持物场景有 2 万个环境点和 128 个载荷点，均复用静态点云树。

| 范围 | 旧 P50 | 新 P50 | 旧 P95 | 新 P95 |
|---|---:|---:|---:|---:|
| 单段总计，短段 | 10.174 | 1.362 | 12.727 | 1.785 |
| 单段总计，长段 | 22.687 | 1.564 | 33.366 | 3.930 |
| 单段总计，持物短段 | 15.795 | 1.323 | 19.684 | 1.773 |
| 碰撞，短段 | 8.008 | 0.224 | 10.371 | 0.284 |
| 碰撞，长段 | 20.906 | 0.245 | 22.357 | 0.279 |
| 碰撞，持物短段 | 13.537 | 0.277 | 17.724 | 0.293 |
| 碰撞，指尖附近加一个点 | 9.480 | 0.629 | 12.704 | 0.862 |
| 碰撞，在路径中间放障碍 | 10.349 | 1.501 | 11.141 | 1.696 |

单段总计覆盖目标位姿搬移、IK/FK、Ruckig、采样、限位、碰撞复核。不含建树、感知、TaskGeo、绕障搜索、动作执行或 Inspector。表中两类计时分别测量。三个普通场景都比较空旷，90 条都可整段排除。靠近指尖时 26 条通过、4 条拒绝，中途障碍 30 条全部拒绝。另有 300 条随机测试覆盖凸包、指尖、桌面、载荷、稠密点和不同采样步长，88 条通过，212 条拒绝，和旧判定一致。此处检查的是相对于旧实现的一致性，未用真机验证。

## 放进现有计算流程

在审阅版的单臂构造处显式启用 `arm = SingleArm(checker, limits, hz=120, fast_collision=True)`。仅适用于当前仓库的 reBot RobotModel 和原 PureRGBDController 判据。保持默认 False 即走原标量检查。测速命令会显式构造两套对象，无需改配置。建议先做旁路对照。如果真机修改过碰撞模型、阈值或附加约束，须先同步到本模块。保留控制器侧已有的保护和所有上层检查。

## 原理与边界

[实现](collision_bound.py) 计算整段各关节取值的包围区间。每个关节以区间中点为参考，半宽记为 h。对于满足给定加速度界的轨迹，相邻时间样本之间偏离直线插值的上界为 a_max × Δt² / 8。本实现将这部分余量加在每个关节区间的两端。

对部件 b，记参考姿态包围球半径为 R，球心到上游关节 j 轴线的距离为 d_j。任意球内点的位移不超过

```text
D_b = Σ_j 2 sin(min(h_j, π) / 2) (d_j + R)
```

从参考姿态开始，按远端到近端依次施加各关节变化。等价地，将相对刚体变换写成绕参考轴旋转的乘积。把乘积减去恒等变换逐项展开，每项为单次旋转的弦长经刚体变换后的向量。旋转保持向量长度，三角不等式给出上界。桌面检查还利用了第一轴绕竖直轴转动对高度的影响很小。

- 从每个球心到最近观测点的距离若大于 R + D_b + 原阈值，且最低高度余量足够，该部件可在整段排除。
- 有疑点时只对相关部件批量做 FK、凸包平面和指尖或载荷查询。临界样本交还原函数。较大的关节步长会细分或回退到原采样方式。
- 这要求点云、夹爪开度、载荷形状和机器人模型在一次验证内不变。原检查器对指尖和载荷使用点近似，没有任意动态人体、遮挡区或完整自碰撞检测。未能整段排除的部分仍依赖离散采样，不能据此声称连续无碰或硬实时。

已有工作包括 [Bialkowski 等的安全证书](https://journals.sagepub.com/doi/10.1177/0278364915625345) 和 [LARC 预印本](https://arxiv.org/abs/2608.29767)。这里针对原模型采用关节弦长界和按部件复核，未复现论文实验，也没有把该组合认定为新理论。
