# 实验索引

[项目首页](../README.md) · [研发路线图与自动化任务](../docs/ROADMAP.md) · [历史实验手册](../docs/experiments.md) · [跨平台复现](REPRODUCIBILITY.md)

| 版本 | 主题 | 记录与报告 |
|---|---|---|
| v0.50 | 马克杯保持力与末段卸力 | [同场对照和旧例诊断](so101_mug_late_unload/) |
| v0.49 | 马克杯夹力窗口与直立验收 | [独立实验分支](https://github.com/lhh010/robot-grasp-sim/tree/v049-so101-mug-force-window) |
| v0.48 | 马克杯单变量复现 | [独立实验分支](https://github.com/lhh010/robot-grasp-sim/tree/v048-so101-mug-action-replay) |
| v0.47 | 固定预算采样 | [独立实验分支](https://github.com/lhh010/robot-grasp-sim/tree/v047-so101-fixture-budget) |
| v0.46 | 可达性兜底 | [独立实验分支](https://github.com/lhh010/robot-grasp-sim/tree/v046-so101-ik-guard) |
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
