# SO-101 跨平台复现与回归测试

适用于 v0.24 至 v0.28 和 v0.41 至 v1.0-alpha.110。仓库保留每次实验发布时的原始数据和统计。复现时请把新结果写入独立目录，保留同一环境下的基线与候选结果。

## v1.0-alpha.110 卸载时序审计

运行 `python -m robot_grasp.so101.unload_timing verify`。两组均应输出 False，表示冻结模型未通过跨时序门槛。命令退出码 0 表示复算与归档一致。

## v1.0-alpha.109 微抬风险树

运行 `python -m robot_grasp.so101.unload_risk verify` 和 `python -m robot_grasp.so101.unload_risk verify --split holdout`。两条命令均会用 alpha.108 重新训练并检查冻结树。

## v1.0-alpha.108 共同抬升与错误空载

运行 `python -m robot_grasp.so101.pad_attachment verify`，检查 56 次物理轨迹和同轨迹故障回放。

## v1.0-alpha.107 固定力微抬与残余载荷

先运行 `python -m robot_grasp.so101.residual_lift verify`，再加 `--split holdout` 复算 180 次。

## v1.0-alpha.106 微推求解敏感性

运行 `python -m robot_grasp.so101.shear_sensitivity verify`。耗时来自采集时的记录，复验使用已有轨迹。

## v1.0-alpha.105 双高度柔顺微推

运行 `python -m robot_grasp.so101.shear_probe verify`。原始轨迹按 0.5 ms 记录，归档见[微推报告](shear_probe/)。

## v1.0-alpha.104 裸物参考高度与错配

运行 `python -m robot_grasp.so101.reference_height verify`。本轮含真实、缺失和错配参考的配对回放。

## v1.0-alpha.103 同色齐边薄垫反例

运行 `python -m robot_grasp.so101.flush_support verify`。原始 120 个开发场景保留，未过留出门槛。

## v1.0-alpha.102 主动底边选侧

运行 `python -m robot_grasp.so101.edge_side verify`，再加 `--split holdout` 复算 480 桌。

## v1.0-alpha.101 窄板背景与底边复测

两组实验共用种子编号，尺寸和成像方法不同。dots 的[同模型复测](recessed_background/)在同一模型切换背景显示，运行 `python -m robot_grasp.so101.recessed_background verify`，再加 `--split holdout`。两组 Windows 严格复验均通过。

运行 `python -m robot_grasp.so101.edge_background verify`，再加 `--split holdout` 复算 240 对独立初态。

## v1.0-alpha.100 同顶高薄垫与底边观察

运行 `python -m robot_grasp.so101.support_edge verify`。开发未过，留出被拒绝。

## v1.0-alpha.99 支撑过滤与视角消融

运行 `python -m robot_grasp.so101.order_ablation verify`。按[消融协议](order_ablation/PROTOCOL.md)重放 alpha.98 的完整归档。

## v1.0-alpha.98 双目标排序与顶视

依次运行 `python -m robot_grasp.so101.target_order verify` 和 `python -m robot_grasp.so101.target_order verify --split holdout`。原始帧和开发冻结清单见[双目标实验](target_order/)。

## v1.0-alpha.97 等预算遮挡重观察

运行 `python -m robot_grasp.so101.active_occlusion verify`。Windows 严格复验通过。协议规定绿色顶面取点半径 32 mm，冻结实现使用 39 mm。复核时仅替换该半径，5 个烟测和 30 个开发场景的逐项结果均完全相同。原始协议及源码保留，结论仅适用于本批数据。

## v1.0-alpha.93 至 .96 台架开发归档

从仓库根目录运行。alpha.95 的输入已经随 alpha.94 合入，可直接使用本地目录，无需提取远程分支。

```sh
python -m robot_grasp.so101.physical_displacement verify
python -m robot_grasp.so101.planar_pusher verify
python -m robot_grasp.so101.region_feasibility verify --source experiments/planar_pusher/dev
python -m robot_grasp.so101.dual_plate_transfer verify
```

Windows 复核中，前两条严格比较报告 `replay drift`。运行 `python -m robot_grasp.so101.portable_pusher_replay` 可从原始轨迹复算两轮。只允许逐例 `neighbor_rotation_deg` 的绝对误差不超过 1e-14 度，其他指标、分组和准入判定仍须完全一致。本次分别有 10 和 3 个角度存在末位差异，最大约 7.11e-15 度。后两条严格复验通过。复验一致表示重现了开发集的否决结论，未进行新留出或机械臂抓放。

## PR #3 的 Windows 补充复核

[PR #3](https://github.com/lhh010/robot-grasp-sim/pull/3) 的 189 项文件摘要和 965 项 Windows 回归通过。探针区间历史、开发、留出以及方盒整机开发和历史回放均与原始档案相符。37 mm、155 g 方盒在第 4101 步触发放置保护，同机移除感应观测器后重现相同轨迹。与 Linux 归档的峰值力相差约 2.6×10⁻⁹ N。整机开发仍为 47/48，未运行该轮整机留出。

[静置台架](support_limits/) 原版严格 verify 在本机报告 stationary replay drift。用 `python -m experiments.support_limits.portable` 重算两组。除逐例 cop_mm、shift_mm 两个距离诊断值外，汇总、判别和其余字段完整等值检查。只允许这两项距离在相邻浮点数之间变化。开发 1 处、留出 23 处，最大绝对差约 4.34×10⁻¹⁹ mm，均不影响门槛。冻结清单及原校验器保留。

## R5 补充复验 · 双目标隔离、等预算侧视与同顶高薄垫

[PR #4](https://github.com/lhh010/robot-grasp-sim/pull/4) 的 166 个归档摘要匹配。Windows 原始严格命令会报告 selection replay mismatch。可运行 `python -m experiments.isolated_selection.portable`，只对固定和主动侧视候选的坐标、开口和板边间隙容许 2e-13 mm 绝对误差。8 桌烟测、64 桌开发和 480 桌留出最大差异约 1.14e-13 mm。选择、理由、载荷、分组及分数仍须一致。薄垫实验使用原始严格验证。

从仓库根目录重放[侧视实验](isolated_selection/)和[薄垫补充开发](isolated_selection/THIN.md)。校验归档时无需启动渲染。重采集请按报告使用独立输出目录。

```sh
python -m unittest -v tests.test_isolated_selection tests.test_isolated_selection_replay tests.test_thin_support
python -m experiments.isolated_selection.run verify --split smoke
python -m experiments.isolated_selection.run verify --split dev
python -m experiments.isolated_selection.run verify --split holdout
python -m experiments.isolated_selection.filter_replay
python -m experiments.isolated_selection.thin verify
```

其中 `filter_replay` 把同帧通过检查的首个目标与余量排序作事后对照，输出可与[留档](isolated_selection/filter_replay.json)比较。

## R5 补充复验 · 探针误差与大方盒支撑范围

[±0.5 mm 多点二分](probe_intervals/)、[大方盒局部称重](box_support/)和[极限摆位静置台架](support_limits/)的报告分别列出原始数据、环境和复现命令。按下列顺序可在仓库根目录只读复核归档。

```sh
python -m unittest -v tests.test_probe_intervals tests.test_probe_interval_replay tests.test_plate_readout tests.test_box_support tests.test_support_limits
python -m experiments.probe_intervals.run verify --split history
python -m experiments.probe_intervals.run verify
python -m experiments.probe_intervals.run verify --split holdout
python -m experiments.box_support.run verify
python -m experiments.box_support.run verify --split history
python -m experiments.support_limits.run verify
python -m experiments.support_limits.run verify --split holdout
```

第二项整机开发结果为 `passed False`，验证命令会核对是否复现这一结果。该组未启动整机留出。静置台架另有开发与留出，不进行抓取。用 `python -m experiments.box_support.diagnose` 可移除称重观测器并单独复跑放置报警，Linux 无窗口环境请设置 `MUJOCO_GL=egl`。

本次用相同稀疏检出范围、Linux、Python 3.12.3、MuJoCo 4.1.0、NumPy 2.5.5 和 EGL，分批运行 `python -m unittest -v`，按完整测试名对照。主线 `9df7988` 的 939 项中 922 通过，本分支 965 项中 948 通过。新增 26 项全部通过，原测试结果无变化。两边均因稀疏检出缺少可选归档跳过 14 项，另有加速度对照、双确认、杯把策略各一项原有数值差异。复现这三项可运行以下命令。

```sh
python -m unittest -v tests.test_acceleration_contrast.AccelerationContrastTests.test_archived_preflight tests.test_dual_confirmation.DualConfirmationTests.test_archive tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs
```

## v1.0-alpha.92 压力中心误差预算

[实验协议、归档和复现命令](motion_budget/)。使用 `python -m unittest tests.test_motion_budget` 运行定向测试。

## v1.0-alpha.91 受控位移与两次压力中心观测

[实验协议、归档和复现命令](relative_motion/)。使用 `python -m unittest tests.test_relative_motion` 运行定向测试。

## v1.0-alpha.90 偏心物品与等重歧义

[实验协议、归档和复现命令](eccentric_load/)。使用 `python -m unittest tests.test_eccentric_load` 运行定向测试。

## v1.0-alpha.89 同形换重与压力中心复核

[实验协议、归档和复现命令](moment_check/)。使用 `python -m unittest tests.test_moment_check` 运行定向测试。

## v1.0-alpha.88 已有邻物的差分称重

[实验协议、归档和复现命令](differential_scale/)。使用 `python -m unittest tests.test_differential_scale` 运行定向测试。

## v1.0-alpha.87 接触邻物与载荷转移

[实验协议、归档和复现命令](contact_transfer/)。使用 `python -m unittest tests.test_contact_transfer` 运行定向测试。

## v1.0-alpha.86 按轮廓选择旋转网格

[实验协议、归档和复现命令](contour_cells/)。使用 `python -m unittest tests.test_contour_cells` 运行定向测试。

## v1.0-alpha.85 旋转阵列标定

[实验协议、归档和复现命令](grid_rotation/)。使用 `python -m unittest tests.test_grid_rotation` 运行定向测试。

## v1.0-alpha.84 细网格独立平移标定

[实验协议、归档和复现命令](grid_origin/)。使用 `python -m unittest tests.test_grid_origin` 运行定向测试。

## v1.0-alpha.83 双物体分区称重

[实验协议、归档和复现命令](segmented_scale/)。使用 `python -m unittest tests.test_segmented_scale` 运行定向测试。

## v1.0-alpha.80 至 alpha.82 与 PR #2

[alpha.80](rotated_scale/) 和 [alpha.81](sparse_rotated_scale/) 原始 verify 按完整 JSON 精确对比，保留冻结输入不改写。Windows 上 alpha.80 开发及 alpha.81 两组会出现 replay drift。逐字段重算后，只有最小二乘拟合的单位法向和截距有末位差异，实测最大绝对差 2.85 × 10⁻¹⁴ 以内。跨平台复核先校验冻结清单，仅对这四条直线上的系数接受绝对差 ≤5 × 10⁻¹⁴。传感值、稀疏可行域、故障、每项决策、统计和门槛保持精确匹配。

```sh
python -m robot_grasp.so101.portable_region_replay 80
python -m robot_grasp.so101.portable_region_replay 80 --split holdout
python -m robot_grasp.so101.portable_region_replay 81
python -m robot_grasp.so101.portable_region_replay 81 --split holdout
python -m robot_grasp.so101.weighing_area verify
python -m robot_grasp.so101.weighing_area verify --split holdout
```

[alpha.82](weighing_area/) 的区域姿态误差界为仿真假设。另见 [PR #2 五档质量](region_calibration/) 及其[同样本比较](region_calibration/COMPARISON.md)，重算命令为 `python -m experiments.region_calibration.compare --verify`。角点不一致或测量误差过大时保留弃权。

## v1.0-alpha.79 四边标定与角点复核

[实验协议、归档和复现命令](square_calibration/)。使用 `python -m unittest tests.test_square_calibration` 运行定向测试。

## v1.0-alpha.78 阈值两侧独立复验

[实验协议、归档和复现命令](threshold_relief/)。使用 `python -m unittest tests.test_threshold_relief` 运行定向测试。

## v1.0-alpha.77 闭环抬升降力

[实验协议、归档和复现命令](online_relief/)。使用 `python -m unittest tests.test_online_relief` 运行定向测试。

## v1.0-alpha.76 自适应边界探测

[实验协议、归档和复现命令](adaptive_probe/)。使用 `python -m unittest tests.test_adaptive_probe` 运行定向测试。

## v1.0-alpha.75 独立标准物标定

[实验协议、归档和复现命令](edge_calibration/)。使用 `python -m unittest tests.test_edge_calibration` 运行定向测试。

## v1.0-alpha.74 区域称重与深度边界

[实验协议、归档和复现命令](scale_boundary/)。使用 `python -m unittest tests.test_scale_boundary` 运行定向测试。

[方形称重区独立复验](scale_region/)另存首帧深度与逐步接触点。执行 `python -m robot_grasp.so101.scale_region verify`，再加 `--split holdout` 复算独立留出。

[四边二分探测](region_calibration/)保留独立探针记录和五档质量。用 `python -m robot_grasp.so101.region_trials verify --split holdout` 重算新留出，追加 `--historical` 重放原始样本。用 `python -m experiments.region_calibration.compare --verify` 核对与 alpha.79 的同样本比较。

[PR #1](https://github.com/lhh010/robot-grasp-sim/pull/1) 的 Windows 对照使用 Python 3.12.10、MuJoCo 4.1.0、NumPy 2.5.5。合并树中的 85 项文件摘要按 Git 原始字节核对，开发和留出都能从原档重算。按 `jobs("holdout")` 从 0 编号的 5、73 两条，重新调用 `scale_region_sensor.simulate` 均在 8 mm 下复现压力流带 3 mm 余量仍重判轻的方向。两次实际固定档均严格成功并释放。与 Linux 归档比较，`path_hash`、`trajectory` 不同，`outcome.peak` 绝对差分别约 1.13 × 10⁻¹³ 和 4.10 × 10⁻¹³ N，其他结果字段相同。此处只报告这两条实测差异，未放宽回归断言。


## v1.0-alpha.73 称重与抬升双重确认

[实验协议、归档和复现命令](load_confirmation/)。使用 `python -m unittest tests.test_load_confirmation` 运行定向测试。

## v1.0-alpha.72 独立桌面称重

[实验协议、归档和复现命令](table_scale/)。使用 `python -m unittest tests.test_table_scale` 运行定向测试。

## v1.0-alpha.71 早期观测预算

[实验协议和归档](observation_budget/)。运行 `python -m robot_grasp.so101.observation_budget verify` 验证 14 份原始输入、归档统计和上游结果。Windows 审核另用逐顶点直接加权最小二乘复算两种时钟和两种趋势模型，144 组最优标准差与归档相差不到 1e-10 g。仅针对历史几何和设定噪声。

## v1.0-alpha.70 对称变速抬升

[实验协议、归档和复现命令](balanced_lift/)。使用 `python -m unittest tests.test_balanced_lift` 运行定向测试。

## v1.0-alpha.68–69 共同偏置与加速度辨识

分别执行 `python -m robot_grasp.so101.common_bias verify` 和 `python -m robot_grasp.so101.acceleration_contrast verify`。见[偏置实验](common_bias/)与[加速度实验](acceleration_contrast/)。后者 Windows 重算只在拟合诊断上出现浮点末位差异，最大斜率差约 4.26×10⁻⁸ g。原始记录、时钟、物理结果、准入与计数均严格比较。

## v1.0-alpha.67 学习式双通道判轻

[实验协议、归档和复现命令](load_discriminant/)。使用 `python -m unittest tests.test_load_discriminant` 运行定向测试。

## v1.0-alpha.66 关节与指尖融合

[实验协议、归档和复现命令](load_fusion/)。使用 `python -m unittest tests.test_load_fusion` 运行定向测试。

## v1.0-alpha.65 有限历史重发

[实验协议、归档和复现命令](joint_redundancy/)。使用 `python -m unittest tests.test_joint_redundancy` 运行定向测试。

## v1.0-alpha.64 早期关节负载

[实验协议、归档和复现命令](early_joint_load/)。使用 `python -m unittest tests.test_early_joint_load` 运行定向测试。

## v1.0-alpha.63 关节负载与空载参考

[实验协议、归档和复现命令](joint_load/)。使用 `python -m unittest tests.test_joint_load` 运行定向测试。

## v1.0-alpha.58 至 alpha.62

五个独立分支均基于 alpha.57。alpha.58 进行了新留出，后四轮在开发阶段未过门槛，不能把压力测试结果当作新留出。各版协议及原始记录见[索引](README.md)。从项目根目录使用虚拟环境依次运行以下归档核验。

```powershell
python -m experiments.ordered_tactile.verify
python -m experiments.axial_tactile.verify
python -m robot_grasp.so101.tactile_zero verify
python -m experiments.tactile_zero.audit
python -m experiments.tactile_late_zero.portable
python -m experiments.tactile_late_zero.audit
python -m experiments.tactile_stable_load.verify_archive
```

alpha.58 读取原始包重训、重算留出汇总均严格一致。Windows 重新渲染并运行 train[0]、dev[1]、holdout[0] 和 holdout[-1] 时，深度帧、路径和轨迹哈希不同，四对严格成功判定一致，峰值力最大绝对差约 1.27×10⁻⁶ N。因此 `experiments.ordered_tactile.verify --repeat` 中跨系统的逐值断言不能作为通用通过条件。四例抽查不代表全部初态。

在 Windows 沙箱内若 `tempfile` 创建的目录拒绝写入，可在当前 PowerShell 会话先执行 `New-Item -ItemType Directory -Force __pycache__` 和 `$env:TMPDIR=(Resolve-Path __pycache__).Path`，然后运行测试，无需修改系统权限。

alpha.61 原始 `python -m robot_grasp.so101.tactile_late_zero verify` 在本机 Windows 因 24 个 scores.drift.allowance 值相差一个浮点间隔而失败，最大绝对差 1.735×10⁻¹⁸。另附 portable 核验，仅该字段可接受相邻有限浮点值，其余字段、类型与准入决策严格核对。保留原冻结文件和逐值验证。

## v1.0-alpha.57 触觉辨识时机

从项目根目录执行 `python experiments/verify_placement_series.py`，可一次检查 alpha.48–57 的冻结清单、alpha.48 原始数据哈希，并从归档重建十个版本各自的开发和留出汇总。脚本逐字节比较输出，不会重跑物理试验。使用项目虚拟环境及相同依赖版本。

[实验说明](tactile_timing/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_tactile_timing`。

## v1.0-alpha.56 闭合触觉选档

[实验说明](tactile_drive/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_tactile_drive`。

## v1.0-alpha.55 重物夹力跨表面复验

[实验说明](surface_drive/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_surface_drive`。

## v1.0-alpha.54 刚性重盒夹持力

[实验说明](rigid_drive/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_rigid_drive`。

## v1.0-alpha.53 八路统一留出

[实验说明](common_placement/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_common_placement`。

## v1.0-alpha.52 窄重盒保护压力验证

[实验说明](narrow_guard/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_narrow_guard`。

## v1.0-alpha.51 全程均匀降速

[实验说明](uniform_descent/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_uniform_descent`。

## v1.0-alpha.50 下降早段失持保护

[实验说明](descent_guard/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_descent_guard`。

## v1.0-alpha.49 等时长与分段降速

[实验说明](descent_timing/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_descent_timing`。

## v1.0-alpha.48 放置降速

[Windows 复跑记录](placement_descent/windows.json)与[原实验](placement_descent/)分开保存。38 项 SHA-256 和历史、开发、留出三个归档汇总逐字节复算一致。Windows 全量回归 675 项通过。Linux 上旧版马克杯权重重训的数值偏差同时出现在合并前后，未调整测试容限。

在 Windows 重跑 360 次物理执行。开发 24 个初态、留出 96 个初态的提前加力与半速组，成功、严格成功、碰撞、高载、释放和报警逐例一致。原控制留出严格成功 47 次，Linux 为 46 次；原成功均为 50 次。差异仅涉及四个 145 g 圆柱。以 alpha.42 原入口复跑这四个初态，两条原有路线均与本机 alpha.48 对应结果一致。不可用平台间的逐例差异替代同平台配对。

以下命令在项目根目录执行，读取归档见实验说明。对照脚本会自动复跑出现差异的原入口。

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
foreach ($k in "dev","holdout") {
    & $py -m robot_grasp.so101.placement_descent --split $k --out "__pycache__/win48/$k" --workers 4
}
& $py -m experiments.placement_descent.windows_check --root __pycache__/win48 --out __pycache__/audit48
```

## v1.0-alpha.47 配对动作可达结果

[实验说明](paired_bounds/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_paired_bounds`。

## v1.0-alpha.46 训练种子敏感性

[实验说明](seed_consensus/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_seed_consensus`。

## v1.0-alpha.45 到达时钟与选择器覆盖

[实验说明](arrival_window/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_arrival_window`。

## v1.0-alpha.44 选择器延迟与缺包

[实验说明](selector_delay/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_selector_delay`。

## v1.0-alpha.43 抬升前夹力风险选择

[实验说明](prelift_choice/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_prelift_choice`。

## v1.0-alpha.42 首帧物体夹力迁移

[实验说明](grip_transfer/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_grip_transfer`。

## v1.0-alpha.41 重方盒加力时机

[实验说明](early_grip/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_early_grip`。

## v1.0-alpha.40 异步低载与偏载复核

[实验说明](asymmetric_closure/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_asymmetric_closure`。

## v1.0-alpha.39 多帧方向复核

[实验说明](contour_retry/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_contour_retry`。

## v1.0-alpha.38 单包联合独立复核

[实验说明](joint_replication/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_joint_replication`。

## v1.0-alpha.37 深度候选宽度边界

[实验说明](width_boundary/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_width_boundary`。

## v1.0-alpha.36 闭合与接触时序

[实验说明](contact_closure/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_contact_closure`。

## v1.0-alpha.33 至 alpha.35

原通道初查（仅开发用）。对三个 145 g 圆柱，在放置阶段首次收到双指均超过 2 N 的包时，比较上一已收放置包和当前包的带噪开度。三例间隔均为 20 ms。成功但误警的 8460109 从 51.571 降至 50.152 mm，失败的 8450121 从 15.118 降至 13.422 mm，另一失败 8450112 从 −0.107 变至 0.109 mm。前两例下降幅度接近，绝对开度还受物体尺寸影响。下一轮同时评估相对提升阶段开度的变化，单列参考值缺失，保留带噪原值用于复核。三个反例不得作为独立验证。

已核对开度来源。[轨迹采样](../robot_grasp/so101/carry_chronology.py)第 6 列为机械臂 opening() 换算的毫米值。[接收通道](../robot_grasp/so101/carry_intervention.py)使用同一包的 keep 和 gap 噪声（标准差 0.25 mm）。回放必须先叠加突发缺包掩码，按 40 ms 延迟送达后才可使用 trace[j][5] + gap[j]。变化率用两个已送达的同阶段样本及实际源时间差，单列无有效前样本的覆盖率，禁止用未送达槽补差。先复核 8460109、8450112、8450121 三个反例。以上只确认仿真信号来源，尚未验证区分能力。

Windows 项目虚拟环境逐组复算[抬升开度](lift_relative_aperture/)、[搬运参考](carry_reference_audit/)和[放置时序](placement_closure_chronology/)的 dev、holdout、history，九份汇总和六份独立压缩的逐例记录均与归档一致。三个清单的 SHA-256 全部匹配。Linux 基线与三个分支均记录旧马克杯 PPO 重训测试 test_saved_policy_and_pairs 的数值偏差，本机 Windows 通过，未修改权重或容限。

另在 Windows 重新仿真 alpha.33 的 48 个开发初态。按初态核对，25 次原报警、4 次静默失败、19 次成功释放，分组和事件时刻全部一致。逐例记录中力与开度的最大绝对差分别为 1.076108 N 和 1.117 mm，不能假定重新仿真的浮点轨迹逐值相同。复跑命令为 `python -m robot_grasp.so101.lift_relative_aperture --split dev --out __pycache__/alpha33win --workers 2`，使用空目录。

三个分支现已合并。在根目录运行下列命令，输出写入缓存。dev 可将 holdout 同步替换为 dev。alpha.33 历史回放省略 --read，alpha.34、.35 历史回放分别指定上个实验目录。

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
foreach ($n in "lift_relative_aperture","carry_reference_audit","placement_closure_chronology") {
    & $py -m "robot_grasp.so101.$n" --split holdout --read "experiments/$n/holdout" --out "__pycache__/$n/holdout"
}
& $py -m robot_grasp.so101.lift_relative_aperture --split history --out __pycache__/h33
& $py -m robot_grasp.so101.carry_reference_audit --split history --read experiments/lift_relative_aperture --out __pycache__/h34
& $py -m robot_grasp.so101.placement_closure_chronology --split history --read experiments/carry_reference_audit --out __pycache__/h35
```

## v1.0-alpha.32 双指冲击延迟确认

[实验说明](pending_impact/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_pending_impact`。

## v1.0-alpha.31 双指瞬态误警鉴别

[实验说明](bilateral_confirm/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_bilateral_confirm`。

## v1.0-alpha.30 突发缺包压力测试

[实验说明](burst_warning/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_burst_warning`。

## v1.0-alpha.29 有界缺包预警

[实验说明](bounded_gap/)提供原始数据和复现命令。定向测试用 `python -m unittest tests.test_bounded_gap`。

## v1.0-alpha.28 双包证据

[冻结规则和配对实验](dual_packet_evidence/)可用 `python -m unittest tests.test_dual_packet_evidence` 核验。原始协议纳入 SHA-256 校验，请保留文件内容。

## v1.0-alpha.27 持续高载预警

[实验说明](sustained/)提供配对原始数据、重算方法和独立采集命令。定向测试用 `python -m unittest tests.test_sustained`。

## v1.0-alpha.26 开爪前预载

[实验说明](place_preload/)提供配对原始数据、重算方法和独立采集命令。定向测试用 `python -m unittest tests.test_place_preload`。

## v1.0-alpha.25 与平行微卸载

用项目环境运行 `python -m unittest tests.test_micro_unload tests.test_normal_release_motion`。Windows 复核时，alpha.25 的 25 个旋转角统计值与归档最大差为 3.56 × 10⁻¹⁵ 度，测试仅对 rotation_deg 浮点诊断允许 10⁻¹⁴ 度绝对误差。时序、配对、风险计数和其他汇总仍逐值相等。原源码和归档未改动。

## v1.0-alpha.24 新种子复验

[实验说明](relief_replication/)提供配对原始数据、重算方法和独立采集命令。定向测试用 `python -m unittest tests.test_relief_replication`。

## v1.0-alpha.23 卸载时序复核

[实验说明](relief_timing/)提供配对原始数据、重算方法和独立采集命令。定向测试用 `python -m unittest tests.test_relief_timing`。

## v1.0-alpha.22 卸载幅度对照

[实验说明](relief_amplitude/)提供配对原始数据、重算方法和独立采集命令。定向测试用 `python -m unittest tests.test_relief_amplitude`。

## v1.0-alpha.21 放置后微量卸载

[实验说明](load_relief/)提供配对原始数据、重算方法和独立采集命令。定向测试用 `python -m unittest tests.test_load_relief`。

## v1.0-alpha.18 至 alpha.20

三组独立实验沿用 alpha.15 的即时报警和撤离控制。依次复核[逆运动学](withdrawal_ik_prefix/)、[撤离条件](withdrawal_admission_audit/)和[开爪约束](jaw_constraint_audit/)。alpha.19 保留未进入物理执行的感知拒绝，见[冻结后记账修订](withdrawal_admission_audit/FROZEN_AMENDMENT.md)。

```powershell
& .\.venv\Scripts\python.exe -m unittest tests.test_withdrawal_ik_prefix tests.test_withdrawal_admission_audit tests.test_jaw_constraint_audit
```

## v1.0-alpha.12 至 alpha.17

在项目根目录运行。第一条测试命令复核六轮归档和相关控制逻辑。后两条从最新两轮留出集重算汇总，写入独立目录。无需启动 3D 窗口或重新训练。使用普通 Python 模式，保留归档校验所需的断言。

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
& $py -m unittest tests.test_loss_sensor tests.test_carry_chronology tests.test_carry_intervention tests.test_guarded_withdrawal tests.test_selective_confirmation tests.test_withdrawal_timeout_recovery
& $py -m robot_grasp.so101.selective_confirmation --split holdout --read experiments/selective_confirmation/holdout --out __pycache__/audit16
& $py -m robot_grasp.so101.withdrawal_timeout_recovery --split holdout --read experiments/withdrawal_timeout_recovery/holdout --out __pycache__/audit17
```

[alpha.16](selective_confirmation/) 与 [alpha.17](withdrawal_timeout_recovery/) 分别从 alpha.15 即时报警方案出发。alpha.17 未启用 alpha.16 的等待确认。两轮各有 720 个不同的初态，请在各自版本内比较。各版本的完整动力学复跑命令见[实验索引](README.md)。

alpha.13 在跨平台重算时允许单个法向力分量相差一个相邻浮点值。数据包来源、缺测位置、首次触发时刻与汇总仍需一致。

## v1.0-alpha.11 抬升中提前张开

[实验说明](early_open/)提供原始记录、独立输出目录和汇总复算命令。

## v1.0-alpha.10 抬升末空抓检测

[实验说明](lift_stop/)提供原始记录、独立输出目录和汇总复算命令。

## v1.0-alpha.9 单物体无窗口统一入口

[实验说明](single_episode/)提供原始记录、独立输出目录和汇总复算命令。

## v1.0-alpha.8 当前帧接触区域核验

[实验说明](fresh_contact/)提供原始记录、独立输出目录和汇总复算命令。

## v1.0-alpha.7 边缘容错

[协议、分组、跨平台复核与命令](edge_independent/)记录同帧深度、实际执行和隐藏运动反例。Windows 复算时使用项目虚拟环境和项目内独立目录，省略 EGL 环境变量。

## v1.0-alpha.6 边缘变化后的候选补救

[实验说明](edge_reset/)提供原始记录、独立输出目录和汇总复算命令。

## v1.0-alpha.5 实时重观察与在线抓取

[实验说明](live_recovery/)提供原始记录、独立输出目录和汇总复算命令。

## v1.0-alpha.4 缺测后的有限重观察

[实验说明](depth_recovery/)提供原始记录、独立输出目录和汇总复算命令。

## v1.0-alpha.3 轮廓定向与冻结触觉模型

[实验说明](contour_tactile/)提供原始记录、独立输出目录和汇总复算命令。

## v1.0-alpha.2 轮廓定向

[深度与物理复算](square_depth_yaw/) · [候选补充执行](contour_rescue/)。Windows 运行时使用项目虚拟环境和项目内独立输出目录，省略 Linux 的 EGL 配置。

## v1.0-alpha.1 方箱与直立圆柱跨形状验证

[实验说明](single_shape/)提供原始记录、独立输出目录和汇总复算命令。

## v0.99 受扰多帧触觉风险回退

[实验说明](so101_multiframe/)提供原始记录、独立输出目录和汇总复算命令。

## v0.96 至 v0.98 及独立表面摩擦复核

[摩擦复核](novel_mass_friction/) · [三档动作](so101_three_grip/) · [风险校准](so101_risk_grip/) · [加力时机](so101_boost_deadline/)

按各报告的 `--read` 命令在项目虚拟环境复算，输出写到项目内独立目录。Windows 集成回归 437 项通过，原始分片复算的模型、阈值和汇总与归档一致（浮点绝对及相对容差 1e-9）。原 Linux 日志记录了旧权重测试差异，保留供排查。下方统一脚本的范围仍为 v0.88 至 v0.95。

## 统一复核 v0.88–v0.95

在仓库根目录执行以下命令，读取原始分片和冻结权重，重新计算八个版本的汇总，同时比对 v0.90 逐次预测。这个入口不启动物理仿真、不训练、不改写归档。

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
& .\.venv\Scripts\python.exe -m robot_grasp.robots.audit_grip_experiments
```

本机共核对 6568 次物理执行。计数包含开发和留出、同一初态下不同动作，不含训练扩增及通道重采样。核对按 JSON 数值精确比较，不比较文件格式。跨平台数值库差异可能导致浮点末位不同，遇到差异时按下文分版本命令在独立目录复算并检查逐项偏差。

## v0.95 110 g 重箱加力幅度与时机

[实验说明](heavy_timing/)提供原始分片、独立输出目录和汇总复算命令。

## v0.94 未知质量与摩擦迁移

[实验说明](shear_transfer/)提供原始分片、独立输出目录和汇总复算命令。

## v0.93 噪声、延迟与触觉丢包

[实验说明](shear_channel/)提供原始分片、独立输出目录和汇总复算命令。

## v0.92 切向触觉按需加力

[实验说明](shear_boost/)提供原始分片、独立输出目录和汇总复算命令。

## v0.91 SO-101 重箱夹力与抬升曲线

[实验说明](heavy_lift/)提供原始分片、独立输出目录和汇总复算命令。

## v0.90 早期触觉失败预测

[实验说明](early_grasp_risk/)提供原始分片、独立输出目录和汇总复算命令。

## v0.89 跨臂质量与摩擦配对

[实验说明](novel_physics/)提供原始分片、独立输出目录和汇总复算命令。

## v0.88 Panda 与 SO-101 夹力标定

[实验说明](novel_force_calibration/)提供原始分片、独立输出目录和汇总复算命令。

## v0.86–v0.87 合并复核

Windows 无窗口复跑两组完整开发集共 144 次执行。严格成功、碰撞、抬起、释放和高载判定逐条与归档一致。另从原始记录重算两组开发与留出汇总，四份均一致。分支 Linux 日志中的旧权重数值偏差在原主线也有记录。

历史反例 5970108 的 Windows 轨迹哈希与 Linux 不同。默认历史命令保留跨归档严格核对。加上 `--same-runtime` 可用归档初态在本机重跑 v0.86，先对照原归档的关键结果，再与本机 v0.87 逐项核对共同评分、完整紧凑轨迹、路径和抬升前状态。五次曲线在第 3201 步报警，退出后无互碰，仍计失败。

```powershell
.\.venv\Scripts\python.exe -m robot_grasp.so101.novel_lift_exit --historical experiments/so101_novel_lift_profile/holdout/holdout_0-08.json.gz --same-runtime --out __pycache__/review87/historical
```

## v0.84–v0.85

v0.84 合并前 Windows 回归 357 项通过。用归档重算开发和留出汇总与原记录完全一致，另在 Windows 复跑开发集 80 次，逐条核对严格成功、碰撞、高载、释放失败和拒绝，均与归档一致。留出集使用分支提供的 300 次执行记录。

v0.85 的原始仿真与汇总均来自 Windows。按[实验说明](so101_novel_timing/)复算时，先在同一环境确认原控制与新实验的基线路径一致。跨平台请配对比较各自的基线，避免把浮点轨迹哈希当作跨平台成功判据。

## v0.80–v0.83 合并复核

Windows 全量回归按模块分四组运行，共 352 项通过。无窗口物理复跑包含 v0.80、v0.82、v0.83 全部开发场景和 v0.81 的首个留出箱体（12 个种子）。共 200 次执行，逐条抬起、释放、碰撞和严格成功判定均与归档一致。其余留出场景通过归档复算核对。

- v0.80 在 Windows 项目虚拟环境用归档的训练、开发数据重新拟合。系数最大绝对差 4.45×10⁻¹⁶ 以内，汇总仅概率与加权 Brier 分数有舍入差异。v0.81 的冻结权重与 v0.80 发布文件逐字节一致，复核时保留原文件。
- v0.81 的 60 个留出初态重算动作完全一致，最大概率差约 1.11×10⁻¹⁶。复核允许概率绝对误差 1e-15，相对容差为零。权重文件、动作分配、有效动作与概率矩阵形状仍严格核对。留出汇总与归档一致。
- v0.82 和 v0.83 的开发、留出汇总均由原始记录重算一致。v0.83 额外按仿真时长核对全部预期采样时刻，包括已送达、计划丢弃和结束时尚未送达的包。退出后仍计抓取失败。

在仓库根目录执行以下命令。v0.82 留出复核使用开发集复算选出的退出模式。

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$py = ".\.venv\Scripts\python.exe"
$out = "__pycache__/r5-review"
& $py -m robot_grasp.so101.novel_actions --fit-from experiments/so101_novel_actions --out "$out/actions"
& $py -m robot_grasp.so101.novel_frozen --read experiments/so101_novel_frozen/holdout --out "$out/frozen"
foreach ($split in 'dev','holdout') {
    & $py -m robot_grasp.so101.novel_exit --split $split --read "experiments/so101_novel_exit/$split" --dev-summary "$out/exit/dev/summary.json" --out "$out/exit/$split"
    & $py -m robot_grasp.so101.novel_transport --split $split --read "experiments/so101_novel_transport/$split" --out "$out/transport/$split"
}
```

## v0.73–v0.79 合并复核

Windows 项目虚拟环境使用 `OPENBLAS_NUM_THREADS=1`，七组开发实验均重新运行。由归档记录重算 15 份汇总，结果一致。分支日志中旧版 `test_saved_policy_and_pairs` 的 Linux 偏差在原主线也有记录，未更改旧模型和测试容限。

- v0.73、v0.75、v0.77 的 Windows 开发汇总与归档一致。v0.74 的 16 条开发和 48 条留出轨迹逐条严格成功、碰撞判定一致。开发集失持后触桌的目标数为 Windows 4 条、Linux 3 条，留出均为 6 条。比较报警时应使用同一批轨迹。
- v0.76 从归档行重算汇总完全一致。从 192 张原始深度图重新计算时，特征分解及投影存在浮点舍入差异，汇总误差最大约 8.53×10⁻¹⁴。默认严格复算保留。跨平台可用下方命令，仅对派生方向及各向异性容许 1e-12、宽度量容许 1e-15 m 绝对差。帧摘要、物品身份、计数和所有决策仍须完全相同。
- v0.78、v0.79 开发汇总仅峰值力数值有差异。v0.79 的六次历史重演在 Windows 无法逐位匹配 Linux 轨迹哈希。用相同的六个归档初态在 Windows 分别执行原始与带观测的 v0.78 控制，两者逐项相等，均严格成功 2/6，与归档的抬起、碰撞及成功判定一致。跨平台读取历史结果用 `--split replay --read experiments/so101_novel_retention/replay`，物理重演时用同一环境生成的 v0.78 开发和留出归档，保留严格轨迹核对。

```powershell
foreach ($split in 'dev','holdout') {
    .\.venv\Scripts\python.exe -m robot_grasp.vision.novel_depth_proposals --portable --read "experiments/novel_depth_proposals/$split" --out "__pycache__/v076-review/$split"
}
```

## v0.66–v0.72 合并复核

Windows 项目虚拟环境中，v0.66–v0.71 整合后全量测试 291/291 通过。加入 v0.72 后七组定向测试 37/37 通过，其中 v0.72 新增 6 项。分支 Linux 日志中的旧测试 `test_saved_policy_and_pairs` 在原主线也有偏差，本机通过，未放宽权重误差容限。重算 442 行原始记录，13 份汇总与归档一致。Windows 另跑七组开发集和 v0.71、v0.72 留出集，共 260 个场景，使用 `OPENBLAS_NUM_THREADS=1` 和 3–4 个工作进程。

- v0.66 开发集腕角扩展、斜向和延迟返回分别成功 12、15、15 次，与归档相同。腕角扩展在本机有 4 次碰撞、0 次损伤，Linux 为 3 次碰撞、1 次损伤。两平台均否决候选。
- v0.67–v0.68 在本机 Python 3.12 上使用 `monotonic_ns()` 时，15.625 ms 时钟分辨率导致相邻帧时间戳重复。改用 `perf_counter_ns()` 后仍要求严格递增。两组开发集各 20 个场景，重观察后 v0.67 成功 16 次，v0.68 限制路线成功 9 次、无限制成功 17 次，与归档一致。
- v0.69–v0.72 复核时拒绝缺少对照模式或相机记录的输入，缺杯场景不能通过完整性检查。v0.71 留出集的 32、36 像素孔洞分别残留 7、8 次误空。v0.72 独立留出集用开发集冻结的 50% 局部阈值，残留 1 次误空、新增 2 次空场误拒。均未授权路线执行。

## v0.63–v0.65 合并复核

Windows 项目虚拟环境全量测试通过 260/260。物理复跑使用 `OPENBLAS_NUM_THREADS=1` 和 4 个工作进程，共 82 个场景。另对仓库中 166 行原始记录重算汇总与分析，结果与归档一致。

- v0.63 的两个回放场景均通过 `plain_exact` 检查。
- v0.64 的 60 个留出场景与 Linux 归档逐场景的严格成功、碰撞和损伤判定一致。基线、腕角扩展、抓取高度降低 2 mm 分别成功 26、47、48 次。后两组各损伤 1 次，但发生在不同场景，降低抓取高度仍引入 1 次新损伤。
- v0.65 的 20 个开发场景中，腕角扩展、横向 −2 mm、横向 +2 mm 在 Windows 分别成功 12、13、12 次，Linux 归档为 11、13、11 次。Windows 上 −2 mm 相对腕角扩展在 `5771000 left_near_square` 新增碰撞，在 `5771002 left_close_wide` 新增损伤。+2 mm 仅执行 3 次偏移，在 `5771003 left_close_wide` 新增碰撞。两平台按各自基线逐场景检查后均淘汰两个候选，未运行留出集。

## v0.60–v0.62 合并复核

Windows 项目虚拟环境全量回归 247/247 通过，包括各分支 Linux 报告中失败的旧杯把权重测试。三版各 60 对留出场景的汇总与归档一致。重算 v0.62 的 comparison.json 时有 4 个旋转角的绝对差小于 2 × 10⁻¹⁵ 度，其余字段一致。历史复核脚本按提交读取上一版数据，完整克隆合并后的主线已包含这些提交；浅克隆需先补全相应历史。

按 [v0.62 复现命令](so101_retention_chronology/) 设置 `OPENBLAS_NUM_THREADS=1`，使用 2 个工作进程重放两个旧例、4 个工作进程仿真 60 对新场景。旧例加入观察器前后的选路和评分一致。新场景的候选选择、是否执行、严格放置、碰撞与损伤逐项匹配。原方案成功 27 次，扩展成功 46 次。31 条新增路线中有 10 次双爪互碰、2 次损伤。

10 次互碰均先确认双侧低载荷，随后杯子触桌，最后双爪互碰。确认到首次触桌的间隔在 Windows 为 92–106 ms，在 Linux 为 92–102 ms。确认到互碰的间隔两端均为 616–712 ms。低载荷确认发生在失持之后，不能把这段间隔用作提前预测的证据。

## v0.55–v0.59 合并复核

Windows 项目虚拟环境全量测试 235/235 通过。按版本重算 17 份归档汇总（共 1,674 条记录）及 v0.57 的配对统计，均与仓库内容一致。下列物理复跑使用 `OPENBLAS_NUM_THREADS=1`，结果与归档分开存放。

- [v0.55 分阶段降高](so101_stage_height/) 的 diagnostic 共 12 条，控制器、初态、方案选择、成败、失败原因和碰撞标志与归档一致。旧例不计入新留出集。
- [v0.58 方向扰动](so101_pulse_direction/) 的 holdout 共 144 条。5 条直立成败不同，1 条碰撞标志不同。40 ms 延迟时，载荷规则在任一采样相位及时命中的次数在 Windows 为 0/20、Linux 为 1/22，受扰且成功未失持的对照中分别误报 48/87 和 47/85。分母随实际失持和放置结果变化，同一初态的多次对照不能视为独立重复。
- [v0.59 障碍几何](so101_box_geometry_swap/) 的 60 个留出场景中，三种几何的路线选择均与归档一致。汇总仅左侧近方盒被拒探针的损伤计数不同，Windows 为 3/12，Linux 为 1/12。两个平台均为 12 次下降时左爪先碰盒。光学策略拒绝执行这 12 条路线，探针仅作仿真诊断。

## v0.54 单独卸力复核

沿用下节 Windows 环境和 4 个工作进程，按 [v0.54 命令](so101_jaw_only_unload/) 重算开发、测试和历史诊断汇总，并重新仿真 288 条测试记录。所有初态、偏航与观测误差一致。3 条成败差异均来自 5660107 的马克杯原动作与两种介入分支。另有 5660105 原动作的碰撞标志不同。

| 马克杯策略 | Windows 直立成功 /24 | Linux 直立成功 /24 | Windows 损伤 | Linux 损伤 |
|---|---:|---:|---:|---:|
| 原学习动作 | 14 | 15 | 8 | 7 |
| 只卸力 | 14 | 15 | 8 | 7 |
| 停臂加卸力 | 14 | 15 | 0 | 0 |
| 固定规则、两档夹力下限（分别） | 22 | 22 | 0 | 0 |

单独复查 Windows 规划，固定规则在 5660103 和 5660110 均无法到达预抓取悬停点；0.46 N 下限在前者的抬升末端和后者的预抓取悬停点失败。四次目标高度都是 159 mm，第 4 关节均达到约 1.655 rad。该诊断只用于定位，未验证降低高度的效果。

## v0.46–v0.53 合并复核

Windows Python 3.12.10、MuJoCo 4.1.0、NumPy 2.5.5。八版归档的评分或汇总均已重算。以下为单独执行的物理复跑，未对全部历史场景重新采样。

- **v0.46**　[Windows 接触追踪](so101_yaw_ik_guard/windows_platform_contacts.json)复现 v0.45 两个修正动作的夹爪自碰撞。5570100 和 5570108 分别在放置阶段 6.836 s、6.822 s 首次计入碰撞，每个接触点的法向力约为 0.0422 N、0.0439 N。
- **v0.47**　归档检查直接读取压缩文件，无需系统临时目录。重新拟合并核验了 114 条训练记录和 660 条留出记录。
- **v0.51**　5610110 在 0.46 N 下限下的 Linux 归档有单帧空中单侧过载，Windows 同初态下未出现过载。测试分别核对归档事件分类和同平台有无观察器的原始物理结果。没有修改损伤门限。
- **v0.53**　按[实验命令](so101_mug_loss_stop/)复跑 test，使用 4 个工作进程和 `OPENBLAS_NUM_THREADS=1`。192 条策略记录的初态、观测误差、成败、严格放置及原因一致。未介入学习策略在 5650102 的杯子碰撞标志不同，Windows 共碰撞 6/12，Linux 为 7/12。28 条介入记录的触发时刻不同。60 ms 延迟下，组合介入从首次改令到触桌的间隔为 4–56 ms，Linux 为 14–52 ms。两个平台的组合介入均未挽回放置，不能据此推断真机制动性能。

## v0.45 限幅角度修正

按 [v0.45 复现命令](so101_yaw_residual/) 运行，使用 4 个工作进程、`OPENBLAS_NUM_THREADS=1`、Windows Python 3.12.10、MuJoCo 4.1.0 和 NumPy 2.5.5。全量测试 172/172 通过。训练探测数据与协议指定的 Git 对象一致，拟合参数与 Linux 归档的绝对差小于 10⁻¹²。

960 条评估记录按种子、物品和策略配对。初态、观测误差和离散夹力一致，连续动作最大绝对差小于 2.24 × 10⁻¹²。成败判定有 13 条不同，碰撞标志有 5 条不同。成败、碰撞、原因、阶段和释放中任一字段不同的 20 条记录，使用本机动作逐条重放均复现本机判定。

| 训练组 | Linux 成功次数（原动作 → 修正） | Windows 成功次数（原动作 → 修正） | Windows 新增 / 避免碰撞 | Windows 新增逆运动学失败 |
|---|---|---|---|---|
| 0 | 52 → 51 | 52 → 52 | 0 / 0 | 0 |
| 1 | 47 → 52 | 49 → 50 | 2 / 0 | 0 |
| 2 | 50 → 51 | 50 → 51 | 0 / 1 | 2 |

每组 60 个场景。组 1 在 Windows 新增的两次碰撞均为马克杯（5570100、5570108），Linux 没有新增碰撞。组 2 在两个环境中均新增球和鸡蛋的逆运动学失败（5570101）。不能把 Linux 的碰撞观察推广到其他环境，也不能仅凭动作数值接近推断差异的具体来源。保留原默认策略。

## v0.44 重复角度探测复跑

沿用下节的 Windows 环境和进程配置，加入 [v0.44](so101_azimuth_support/) 后全量测试 167/167 通过。重新采集的 45 次探测中有 43 次成功，成败、失败原因和碰撞标志与 Linux 归档一致，但部分连续奖励值不同。使用新采集的数据拟合后，留出集归一化动作分量与归档的最大绝对差约为 0.01176。改用归档探测数据重新拟合时，全部 600 条连续动作的分量差均小于 10⁻⁷。

780 条留出记录中，3 条成败、4 条碰撞标志与归档不同。按下节五个字段筛出的 9 条差异记录均可用本机动作重放并复现本机判定。加入目标臂位姿项的三组成功次数为 53、50、52，去掉时为 52、50、52，每组 60 次。与归档一样，仅多成功 1 次。

## v0.41–v0.43 少样本迁移复跑

使用各实验报告中的命令从已有训练记录重新拟合并执行仿真，Windows 使用 Python 3.12.10、4 个工作进程和 `OPENBLAS_NUM_THREADS=1`。原 Linux 归档使用 Python 3.12.16。两端使用 MuJoCo 4.1.0 和 NumPy 2.5.5。合并前 Windows 全量测试 162/162 通过，包括旧杯把权重测试。各分支报告中的测试数保留原环境记录。

按种子、物品和策略配对，2,820 条记录的初始位置、偏航、观测误差及离散夹力选择一致。连续动作各分量最大绝对差小于 3 × 10⁻¹²。每个策略在 60 个场景中执行，多个策略共享场景。表中差异按字段分别统计，可重叠。

| 实验 | 策略评估记录 | 成败不同 | 碰撞标志不同 | Windows 复跑结果 |
|---|---:|---:|---:|---|
| [v0.41](so101_support_draws/) | 720 | 4 | 3 | 三组迁移成功 57、53、56 次，从零训练成功 58、41、54 次。 |
| [v0.42](so101_fixture_coverage/) | 960 | 7 | 2 | 集中迁移成功 60、53、60 次，分散迁移成功 60、59、60 次，平均提高 3.33 个百分点。 |
| [v0.43](so101_within_item_pose/) | 1,140 | 3 | 2 | 有无目标臂位姿交互项时，迁移均成功 60、59、56 次，从零训练均成功 59、60、43 次。 |

在成败、碰撞、原因、阶段、释放这五个字段中，至少一项不同的 29 条记录均用本机动作在新环境实例中单独重放，五项判定与本机批量结果一致。另用 Linux 归档动作重放 v0.41 的 4 条成败差异，其中 3 条保持 Windows 判定，1 条恢复 Linux 判定。现有证据无法将所有差异归因于推理精度。比较策略时应在同一环境中复跑整组对照。

## 在项目根目录运行

Windows PowerShell 使用项目的 Python 3.12 虚拟环境。首次运行可按[安装说明](../README.md#windows-启动)准备依赖。

~~~powershell
.\.venv\Scripts\python.exe -m unittest -v tests.test_fast_slip tests.test_mug_support_transfer
.\.venv\Scripts\python.exe -m unittest -v
~~~

Linux 或 macOS 可在已安装依赖的环境中用下列命令运行这两组无窗口测试。完整套件中的视觉测试另需可用的 OpenGL 环境。

~~~sh
.venv/bin/python -m unittest -v tests.test_fast_slip tests.test_mug_support_transfer
~~~

记录提交和运行环境有助于定位差异。以下命令假定当前 shell 已激活项目虚拟环境。

~~~sh
git rev-parse HEAD
python -c "import platform,sys,numpy,mujoco; print(platform.platform(), platform.machine(), sys.version, numpy.__version__, mujoco.__version__)"
~~~

## 三类核验

- **历史数据一致性**。[防滑测试](../tests/test_fast_slip.py)按物品、种子、扰动力度对齐 v0.22 测试集和 v0.24 开发集的 learned 记录。两件物品、八个种子、三档力度共 48 对，逐字段精确比较，并检查缺失与重复。
- **同一运行环境的轨迹一致性**。防滑测试对种子 4450103 重新运行 v0.22 和 v0.24 的基线。三档力度下，旧版输出的所有字段必须一致。另检查快速补力组和基线组触发前的状态摘要、扰动向量和动作。[支撑测试](../tests/test_mug_support_transfer.py)在种子 4950104 上重放 v0.27 与 v0.28 的 159 mm 终点轨迹，中心和偏移 31 mm 两组分别比较动作、状态摘要、峰值力、时长、释放和任务结果。
- **任务行为**。保留 0.65 N 下的防滑救回断言、杯身抓取的持续杯底支撑，以及杯把抓取先失去双指接触再撞桌的事件顺序。支撑测试还对照 v0.27 的归档种子、偏移、成功、直立放置和双指杯把接触标签。

`prefix` 是扰动触发前仿真积分状态及部分控制器变量的原始字节哈希。任一浮点数的末位变化都可能使哈希不同。接触仿真中的差异还可能累积到足以改变阈值判定。跨环境比较应逐项检查任务成败、接触部位、损伤和碰撞，不能从哈希差异直接推断控制器发生了变化。同机精确比较失败仍应作为回归排查。

## 独立复跑

以下命令使用已激活环境中的 Python。先运行开发集生成选择文件，再在同一输出目录运行对应留出集。v0.27 和 v0.28 使用不同目录，避免相互覆盖。命令会覆盖这些临时目录中同名的结果文件。

~~~sh
python -m robot_grasp.so101.fast_slip --split holdout --workers 4 --out __pycache__/repro24/holdout.json
python -m robot_grasp.so101.upright_mug_trial development --workers 4 --out __pycache__/repro27
python -m robot_grasp.so101.upright_mug_trial holdout --workers 4 --out __pycache__/repro27
python -m robot_grasp.so101.mug_upright_gate
python -m robot_grasp.so101.mug_support_transfer development --workers 4 --out __pycache__/repro28
python -m robot_grasp.so101.mug_support_transfer holdout --workers 4 --out __pycache__/repro28
~~~

配对时，v0.24 使用物品、种子、剂量及控制器模式。v0.27 使用种子、横移和抓取高度。v0.28 使用种子、横移和搬运终点高度。v0.25 和 v0.26 的独立步骤见[高度与方向扫描](grasp_geometry_stress/README.md)和[杯把接触验证](mug_footprint/README.md)。

## Windows 复核记录

本机使用 Python 3.12.10、NumPy 2.5.5、MuJoCo 4.1.0。下表记录了合并前在 Windows 上复跑留出集时观察到的差异。尚未定位到具体的平台、编译器或库版本原因。

| 实验 | 仓库记录 | Windows 重放 |
|---|---|---|
| [v0.24](fast_slip/README.md) 马克杯 0.65 N，基线与快速补力成功次数 | 11/20、19/20 | 12/20、19/20 |
| [v0.27](upright_mug/README.md) 杯身与把手目标直立放置 | 12/12、0/12 | 12/12、0/12 |
| [v0.28](mug_support_transfer/README.md) 把手目标在 159、95 mm 终点的双指把手接触次数 | 4/12、3/12 | 5/12、4/12 |

v0.24 的 240 条留出记录中有 1 条改变成败。v0.27 和 v0.28 的开发集与留出集合计 144 次，直立放置判定全部一致，部分接触标签及失败原因不同。两个版本在本次复跑中选出的诊断参数仍分别是横移 31 mm、抓取高度偏移 0 mm，以及搬运终点 95 mm。上述观察只覆盖这批场景。
