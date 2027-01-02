# 实验索引

[项目首页](../README.md) · [研发路线图与自动化任务](../docs/ROADMAP.md) · [历史实验手册](../docs/experiments.md) · [跨平台复现](REPRODUCIBILITY.md)

| 版本 | 主题 | 记录与报告 |
|---|---|---|
| v1.0-alpha.110 | 早期卸载报警时限 | [协议、模型、相位及复现](causal_unload_deadline/) |
| v1.0-alpha.109 | 微抬载荷时序学习（独立分支） | [协议、模型、逐例及复现](https://github.com/lhh010/robot-grasp-sim/tree/30230dc7aa2a9e72b7beb0a03fbea3d3a378918e/experiments/load_transient_risk) |
| v1.0-alpha.108 | 共同抬升与错误空载 | [协议、数据与复现](pad_attachment/) |
| v1.0-alpha.107 | 固定力微抬与残余载荷 | [协议、数据与复现](residual_lift/) |
| v1.0-alpha.106 | 微推求解敏感性 | [协议、数据与复现](shear_sensitivity/) |
| v1.0-alpha.105 | 双高度柔顺微推 | [协议、数据与复现](shear_probe/) |
| v1.0-alpha.104 | 裸物参考高度与错配 | [协议、数据与复现](reference_height/) |
| v1.0-alpha.103 | 同色齐边薄垫反例 | [协议、数据与复现](flush_support/) |
| v1.0-alpha.102 | 主动底边选侧 | [协议、数据与复现](edge_side/) |
| v1.0-alpha.101 | 窄板背景与底边复测 | [协议、数据与复现](edge_background/) |
| v1.0-alpha.101 | 下沉背景与底边配对复测 | [协议、留出、探针及复现](recessed_background/) |
| v1.0-alpha.100 | 同顶高薄垫与底边观察 | [协议、数据与复现](support_edge/) |
| v1.0-alpha.99 | 支撑过滤与视角消融 | [协议、数据与复现](order_ablation/) |
| v1.0-alpha.98 | 双目标排序与顶视 | [协议、数据与复现](target_order/) |
| v1.0-alpha.97 | 等预算目标重观察（静态感知先导） | [协议、数据与复现](active_occlusion/) |
| v1.0-alpha.96 | 双板与反向承重 | [协议、数据与复现](dual_plate_transfer/) |
| v1.0-alpha.95 | 区域与质量可行性 | [协议、数据与复现](region_feasibility/) |
| v1.0-alpha.94 | 宽平推头与边界 | [协议、数据与复现](planar_pusher/) |
| v1.0-alpha.93 | 球形推头台架 | [协议、数据与复现](physical_displacement/) |
| v1.0-alpha.92 | 压力中心误差预算 | [协议、数据与复现](motion_budget/) |
| v1.0-alpha.91 | 受控位移与两次压力中心观测 | [协议、数据与复现](relative_motion/) |
| v1.0-alpha.90 | 偏心物品与等重歧义 | [协议、数据与复现](eccentric_load/) |
| v1.0-alpha.89 | 同形换重与压力中心复核 | [协议、数据与复现](moment_check/) |
| v1.0-alpha.88 | 已有邻物的差分称重 | [协议、数据与复现](differential_scale/) |
| v1.0-alpha.87 | 接触邻物与载荷转移 | [协议、数据与复现](contact_transfer/) |
| v1.0-alpha.86 | 按轮廓选择旋转网格 | [协议、数据与复现](contour_cells/) |
| v1.0-alpha.85 | 旋转阵列标定 | [协议、数据与复现](grid_rotation/) |
| v1.0-alpha.84 | 细网格独立平移标定 | [协议、数据与复现](grid_origin/) |
| v1.0-alpha.83 | 双物体分区称重 | [协议、数据与复现](segmented_scale/) |
| v1.0-alpha.82 | 称重区域尺寸与误差 | [实验报告与归档](weighing_area/) |
| v1.0-alpha.81 | 稀疏旋转区标定 | [实验报告与归档](sparse_rotated_scale/) |
| v1.0-alpha.80 | 旋转称重区与角点复核 | [协议、留出与复现](rotated_scale/) |
| v1.0-alpha.79 | 四边标定与角点复核 | [协议、数据与复现](square_calibration/) |
| v1.0-alpha.78 | 阈值两侧独立复验 | [协议、数据与复现](threshold_relief/) |
| v1.0-alpha.77 | 闭环抬升降力 | [协议、数据与复现](online_relief/) |
| v1.0-alpha.76 | 自适应边界探测 | [协议、数据与复现](adaptive_probe/) |
| v1.0-alpha.75 | 独立标准物标定 | [协议、数据与复现](edge_calibration/) |
| v1.0-alpha.74 | 区域称重与深度边界 | [协议、数据与复现](scale_boundary/) |
| R5 独立复验 | 方形称重区与双轴配准误差 | [协议、接触点、首帧深度与复现](scale_region/) |
| R5 补充复验 | 8 mm 双轴错位与四边二分探测 | [已知反例、五档质量与同样本对照](region_calibration/) |
| R5 补充复验 | ±0.5 mm 探针扰动下的多点二分标定 | [协议、原样本回放与 240 次独立执行](probe_intervals/) |
| R5 补充复验 | 52 mm 方盒漏载与多次采样 | [感应区标定、故障、整机开发和历史回放](box_support/) |
| R5 独立台架 | 极限摆位与重心偏移 | [单物体静置台架、配对复验](support_limits/) |
| R5 补充复验 | 双目标隔离与等预算侧视 | [配对留出及原始图像](isolated_selection/) · [同顶高薄垫反例](isolated_selection/THIN.md) |
| v1.0-alpha.73 | 称重与抬升双重确认 | [协议、数据与复现](load_confirmation/) |
| v1.0-alpha.72 | 独立桌面称重 | [协议、数据与复现](table_scale/) |
| v1.0-alpha.71 | 早期观测预算与数学放松上界（独立归档审计） | [协议、数据与复现](observation_budget/) |
| v1.0-alpha.70 | 对称变速抬升 | [协议、数据与复现](balanced_lift/) |
| v1.0-alpha.69 | 固定抬升加速度辨识预检（独立开发，未准入） | [协议、数据与复现](acceleration_contrast/) |
| v1.0-alpha.68 | 双通道共同偏置包络（独立开发，未准入） | [协议、数据与复现](common_bias/) |
| v1.0-alpha.67 | 学习式双通道判轻 | [协议、数据与复现](load_discriminant/) |
| v1.0-alpha.66 | 关节与指尖融合 | [协议、数据与复现](load_fusion/) |
| v1.0-alpha.65 | 有限历史重发 | [协议、数据与复现](joint_redundancy/) |
| v1.0-alpha.64 | 早期关节负载 | [协议、数据与复现](early_joint_load/) |
| v1.0-alpha.63 | 关节负载与空载参考 | [协议、数据与复现](joint_load/) |
| v1.0-alpha.62 | 抬升稳定承重与时效限（独立实验） | [协议、数据与复现](tactile_stable_load/) |
| v1.0-alpha.61 | 较晚触觉零偏与漂移（独立开发，未准入） | [协议、数据与复现](tactile_late_zero/) |
| v1.0-alpha.60 | 开爪零偏校准（独立开发，未准入） | [协议、数据与复现](tactile_zero/) |
| v1.0-alpha.59 | 有符号切向承重（独立开发，未准入） | [协议、原始数据与复现](axial_tactile/) |
| v1.0-alpha.58 | 独立有序双指触觉筛选（未采用） | [协议、原始包、冻结模型与复现](ordered_tactile/) |
| v1.0-alpha.57 | 触觉辨识时机 | [协议、数据与复现](tactile_timing/) |
| v1.0-alpha.56 | 闭合触觉选档 | [协议、数据与复现](tactile_drive/) |
| v1.0-alpha.55 | 重物夹力跨表面复验 | [协议、数据与复现](surface_drive/) |
| v1.0-alpha.54 | 刚性重盒夹持力 | [协议、数据与复现](rigid_drive/) |
| v1.0-alpha.53 | 八路统一留出 | [协议、数据与复现](common_placement/) |
| v1.0-alpha.52 | 窄重盒保护压力验证 | [协议、数据与复现](narrow_guard/) |
| v1.0-alpha.51 | 全程均匀降速 | [协议、数据与复现](uniform_descent/) |
| v1.0-alpha.50 | 下降早段失持保护 | [协议、数据与复现](descent_guard/) |
| v1.0-alpha.49 | 等时长与分段降速 | [协议、数据与复现](descent_timing/) |
| v1.0-alpha.48 | 放置降速三路配对（独立实验） | [协议、原始包、留出与复现](placement_descent/) |
| v1.0-alpha.47 | 配对动作可达结果 | [协议、数据与复现](paired_bounds/) |
| v1.0-alpha.46 | 训练种子敏感性 | [协议、数据与复现](seed_consensus/) |
| v1.0-alpha.45 | 到达时钟与选择器覆盖 | [协议、数据与复现](arrival_window/) |
| v1.0-alpha.44 | 选择器延迟与缺包 | [协议、数据与复现](selector_delay/) |
| v1.0-alpha.43 | 抬升前夹力风险选择 | [协议、数据与复现](prelift_choice/) |
| v1.0-alpha.42 | 首帧物体夹力迁移 | [协议、数据与复现](grip_transfer/) |
| v1.0-alpha.41 | 重方盒加力时机 | [协议、数据与复现](early_grip/) |
| v1.0-alpha.40 | 异步低载与偏载复核 | [协议、数据与复现](asymmetric_closure/) |
| v1.0-alpha.39 | 多帧方向复核 | [协议、数据与复现](contour_retry/) |
| v1.0-alpha.38 | 单包联合独立复核 | [协议、数据与复现](joint_replication/) |
| v1.0-alpha.37 | 深度候选宽度边界 | [协议、数据与复现](width_boundary/) |
| v1.0-alpha.36 | 闭合与接触时序 | [协议、数据与复现](contact_closure/) |
| v1.0-alpha.35 | 放置闭合时序与搬运缺包（诊断） | [冻结协议、独立留出、原始包与复现](placement_closure_chronology/) |
| v1.0-alpha.34 | 搬运开度参考新鲜度与漂移（诊断） | [协议、原始轨迹、独立留出与复现](carry_reference_audit/) |
| v1.0-alpha.33 | 相对抬升开度鉴别（诊断） | [冻结协议、独立留出、原始包与复现](lift_relative_aperture/) |
| v1.0-alpha.32 | 双指冲击延迟确认 | [协议、数据与复现](pending_impact/) |
| v1.0-alpha.31 | 双指瞬态误警鉴别 | [协议、数据与复现](bilateral_confirm/) |
| v1.0-alpha.30 | 突发缺包压力测试 | [协议、数据与复现](burst_warning/) |
| v1.0-alpha.29 | 有界缺包预警 | [协议、数据与复现](bounded_gap/) |
| v1.0-alpha.28 | 双包载荷与开度证据（未采用） | [冻结规则、独立留出、历史及短窗复核](dual_packet_evidence/) |
| v1.0-alpha.27 | 持续高载预警 | [协议、数据与复现](sustained/) |
| v1.0-alpha.26 | 开爪前预载 | [协议、数据与复现](place_preload/) |
| v1.0-alpha.25 | 正常释放延迟与物体运动 | [新初态配对、接触运动与复现](normal_release_motion/) |
| R5 平行实验 | 受限微卸载 | [与 alpha.21 的重叠复核](micro_unload/) |
| v1.0-alpha.24 | 新种子复验 | [协议、数据与复现](relief_replication/) |
| v1.0-alpha.23 | 卸载时序复核 | [协议、数据与复现](relief_timing/) |
| v1.0-alpha.22 | 卸载幅度对照 | [协议、数据与复现](relief_amplitude/) |
| v1.0-alpha.21 | 放置后微量卸载 | [协议、数据与复现](load_relief/) |
| v1.0-alpha.20 | 开爪受阻的法向/切向广义约束归因 | [协议、双时间戳、配对与力投影](jaw_constraint_audit/) |
| v1.0-alpha.19 | 撤离准入窗口与实际释放失败归因 | [协议、实际配对、门槛与接触证据](withdrawal_admission_audit/) |
| v1.0-alpha.18 | 撤离首段 IK 归因与有限前缀 | [协议、配对、关节审计](withdrawal_ik_prefix/) |
| v1.0-alpha.17 | 撤离传感超时后一次有限恢复 | [协议、配对和因果审计](withdrawal_timeout_recovery/) |
| v1.0-alpha.16 | 选择性误警确认（未采用） | [协议、三组实跑与反例](selective_confirmation/) |
| v1.0-alpha.15 | 有界失载撤离 | [冻结协议、配对和复现](guarded_withdrawal/) |
| v1.0-alpha.14 | 搬运/放置物理安全介入（未准入） | [冻结协议、四组配对和复现](carry_intervention/) |
| v1.0-alpha.13 | 临界负载搬运与放置失稳时序 | [配对记录、影子报警与复现](carry_chronology/) |
| v1.0-alpha.12 | 失载传感鲁棒性与临界质量 | [协议、配对实测与诊断](loss_sensor/) |
| v1.0-alpha.11 | 抬升中提前张开 | [协议、数据与复现](early_open/) |
| v1.0-alpha.10 | 抬升末空抓检测 | [协议、数据与复现](lift_stop/) |
| v1.0-alpha.9 | 单物体无窗口统一入口 | [协议、数据与复现](single_episode/) |
| v1.0-alpha.8 | 当前帧接触区域核验 | [协议、数据与复现](fresh_contact/) |
| v1.0-alpha.7 | 四像素边缘容错独立验证与隐藏运动反例 | [协议、实际执行、压力与复现](edge_independent/) |
| v1.0-alpha.6 | 边缘变化后的候选补救 | [协议、数据与复现](edge_reset/) |
| v1.0-alpha.5 | 实时重观察与在线抓取 | [协议、数据与复现](live_recovery/) |
| v1.0-alpha.4 | 缺测后的有限重观察 | [协议、数据与复现](depth_recovery/) |
| v1.0-alpha.3 | 轮廓定向与冻结触觉模型 | [协议、数据与复现](contour_tactile/) |
| v1.0-alpha.2 | 未知方箱深度轮廓定向 | [配对协议、实际执行、负对照与复现](square_depth_yaw/) |
| v1.0-alpha.1 | 方箱与直立圆柱跨形状验证 | [协议、数据与复现](single_shape/) |
| v0.99 | 受扰多帧触觉风险回退 | [协议、数据与复现](so101_multiframe/) |
| v0.98 | 迟补力窗口与因果两阶段复核 | [协议、实际对照和复现](so101_boost_deadline/) |
| v0.97 | 按动作风险预测及独立校准（未准入） | [协议、模型、全量配对及复现](so101_risk_grip/) |
| v0.96 | 三档夹力与受扰学习 | [实际动作、载荷积分、冻结策略](so101_three_grip/) |
| R5 复核 | 跨臂质量与表面摩擦 | [桌箱和指箱摩擦同时变化](novel_mass_friction/) |
| v0.95 | 110 g 重箱加力幅度与时机 | [协议、数据与复现](heavy_timing/) |
| v0.94 | 未知质量与摩擦迁移 | [协议、数据与复现](shear_transfer/) |
| v0.93 | 噪声、延迟与触觉丢包 | [协议、数据与复现](shear_channel/) |
| v0.92 | 切向触觉按需加力 | [协议、数据与复现](shear_boost/) |
| v0.91 | SO-101 重箱夹力与抬升曲线 | [协议、数据与复现](heavy_lift/) |
| v0.90 | 早期触觉失败预测 | [协议、数据与复现](early_grasp_risk/) |
| v0.89 | 跨臂质量与摩擦配对 | [协议、数据与复现](novel_physics/) |
| v0.88 | Panda 与 SO-101 夹力标定 | [协议、数据与复现](novel_force_calibration/) |
| v0.87 | 等时平滑抬升与失载退出 | [配对实际执行、压力与旧反例复现](so101_novel_lift_exit/) |
| v0.86 | 等总时长抬升起步曲线 | [配对执行、早期接触及实际运动](so101_novel_lift_profile/) |
| v0.85 | 抬升与搬运时长对照 | [配对执行与失载分析](so101_novel_timing/) |
| v0.84 | 独立抓取与放置高度的物理交叉对照 | [开发、留出与真实间隙时序](so101_novel_height_factorial/) |
| v0.83 | 固定退出策略的传感延迟和连续丢包 | [配对实际执行、完整包记录](so101_novel_transport/) |
| v0.82 | 新低箱失载后停臂与开爪消融 | [开发与独立留出](so101_novel_exit/) |
| v0.81 | 冻结高度/夹力评分器独立留出 | [120次物理动作、释放反例](so101_novel_frozen/) |
| v0.80 | 高度与名义夹力配对数据、监督评分 | [训练、开发与冻结权重](so101_novel_actions/) |
| v0.79 | 新低箱宽度与失载时序（只观测） | [复现、开发与独立留出](so101_novel_retention/) |
| v0.78 | R5 工具相关抓取高度与物理抓取 | [双臂留出与窄低箱失败](novel_height_pick/) |
| v0.77 | R5 双臂深度候选映射 | [低物体高度与关节路径](novel_arm_preflight/) |
| v0.76 | R5 物品身份留出与无类别深度候选 | [宽度与缺测对照](novel_depth_proposals/) |
| v0.75 | R5 新物品支撑相对评分 | [物理对照与双臂旧基线一致性](novel_support/) |
| v0.74 | 同量丢包与双侧观测 | [触觉传输影子回放](so101_tactile_transport/) |
| v0.73 | 原始深度来源与有限填补 | [配对回放](so101_depth_provenance/) |
| v0.72 | 重叠局部可见性（未通过独立验证） | [开发与留出配对](so101_visibility_windows/) |
| v0.71 | 冻结可见性门槛的空间复核 | [小孔、错位及残余误空](so101_visibility_spatial/) |
| v0.70 | 双目共同缺失与空场准入 | [冻结门槛及独立留出](so101_empty_visibility/) |
| v0.69 | 双视角局部深度孔洞 | [漏检、拒绝与等面积对照](so101_local_depth_holes/) |
| v0.68 | 恢复后的路线级授权 | [独立留出与完整复现](so101_recovery_route/) |
| v0.67 | 一次静止重观察 | [新鲜帧与执行授权](so101_fresh_observation/) |
| v0.66 | 抬升横向返回曲线 | [接触一致性与冻结开发否决](so101_lift_return/) |
| v0.63–0.65 | 杯身接触与持稳 | [失持前接触](so101_preloss_footprint/) · [抓取高度](so101_pick_height/) · [横向偏移](so101_transverse_contact/) |
| v0.60–0.62 | 腕角扩展与杯身持稳 | [终端腕角](so101_terminal_yaw/) · [碰撞归因](so101_collision_attribution/) · [失持时序](so101_retention_chronology/) |
| v0.59 | 同轨迹障碍几何替换 | [光学拟合、预检和实际接触](so101_box_geometry_swap/) |
| v0.56–0.58 | 失持预警与搬运扰动 | [载荷、开口与滑移](so101_preloss_shadow/) · [混合扰动](so101_mixed_pulse/) · [方向对照](so101_pulse_direction/) |
| v0.55 | 分阶段高度回退 | [悬停与抬升](so101_stage_height/) |
| v0.54 | 脱夹后臂与夹爪解耦 | [只卸力与停臂配对](so101_jaw_only_unload/) |
| v0.52–0.53 | 脱夹预警与介入 | [触觉影子报警](so101_mug_loss_shadow/) · [停臂与卸力](so101_mug_loss_stop/) |
| v0.49–0.51 | 马克杯持稳与接触力 | [夹力下限](so101_mug_force_window/) · [末段卸力](so101_mug_late_unload/) · [接触时序](so101_mug_contact_chronology/) |
| v0.46–0.48 | 可达性与采样对照 | [逆运动学回退](so101_yaw_ik_guard/) · [训练预算](so101_fixture_budget/) · [动作复现](so101_mug_action_replay/) |
| v0.45 | 少样本角度修正 | [限幅修正与可达性结果](so101_yaw_residual/) |
| v0.41–0.44 | 少样本跨臂迁移 | [更换训练样本](so101_support_draws/) · [训练场景覆盖](so101_fixture_coverage/) · [物品内位姿对照](so101_within_item_pose/) · [角度探测](so101_azimuth_support/) |
| v0.38–0.40 | 近障碍抓取 | [双视角深度避障](so101_depth_obstacles/) · [接近开口](so101_approach_gap/) · [抓取点平移](so101_grasp_offset/) |
| v0.36–0.37 | 杯身放置与腕角避碰 | [视觉抓取](so101_mug_visual_body/) · [已知障碍几何](so101_wrist_clearance/) |
| v0.33–0.35 | 深度感知与缺测 | [杯型判定](so101_mug_depth_gate/) · [杯把关联](so101_handle_association/) · [双视角融合](so101_mug_two_view/) |
| v0.29–0.32 | 杯沿接触与视觉抓取 | [杯沿](mug_rim_contact/) · [接触力](mug_rim_force/) · [脱夹预警](mug_retention_shadow/) · [深度规划](mug_rgbd_planning/) |
| v0.27–0.28 | 杯把搬运与直立放置 | [姿态判定](upright_mug/) · [支撑放置](mug_support_transfer/) |
| v0.24–0.26 | SO-101 防滑与抓姿 | [快速补力](fast_slip/) · [几何扫描](grasp_geometry_stress/) · [接触区域](mug_footprint/) |
| v0.21–0.23 | 连续控制与迁移 | [少样本适配](continuous_transfer/) · [扰动](slip_stress/) · [可达性](hover_reachability/) |
| v0.19–0.20 | 多机械臂基准 | [三臂对照](arms/) · [五臂迁移](transfer/) |
| v0.16–0.18 | 马克杯操作 | [部位选择](directional/) · [把手穿入](threading/) · [柔顺控制](compliant/) |
| v0.14–0.15 | 日用品与抓取样本 | [识别](household/) · [部位采样](mug/) · [离线报告](household_comparison.html) |
| v0.1–0.13 | Panda 早期实验 | [权重](legacy/weights/) · [数据](legacy/data/) · [报告](legacy/reports/) · [截图](legacy/images/) · [先导实验](pilot/) |
