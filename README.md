# 五机械臂桌面抓取仿真 · v1.0-alpha.110

用 MuJoCo 对比 Panda、PiPER、UR5e、WidowX 250S 和 SO-101 在同一张桌面上的抓取表现。可以切换机械臂、物品和策略，观察双指接触力、搬运和释放过程。模型与训练权重随仓库提供，演示无需重新训练，也不连接真实硬件。默认窗口沿用 v0.20 的五臂控制，v0.24 至 v1.0-alpha.110 的 SO-101 实验单独运行。

**[研发路线图与自动化任务入口](docs/ROADMAP.md)** · [长期计划](docs/ROADMAP.md#长期计划) · [分支保留规则](docs/ROADMAP.md#分支保留规则)

自动化 bot 每轮开始前请先读取路线图，核对当前优先项与在研分支，按对应实验协议推进并回填结果。

[Windows 启动](#windows-启动) · [跨平台复现与回归测试](experiments/REPRODUCIBILITY.md) · [演示快捷键](#v020-五机械臂演示) · [配对实验与截图](experiments/transfer/README.md) · [模型来源及许可证](model/SOURCES.md) · [历史实验](#历史实验)

| WidowX 250S | SO-101 + Parallel80 |
|---|---|
| ![WidowX 250S 搬运马克杯](experiments/transfer/wx250s.png) | ![SO-101 搬运马克杯](experiments/transfer/so101.png) |

## SO-101 负载判断

[关节与指尖融合实验](experiments/load_fusion/)在 240 个独立留出初态上用固定 0.95 N 全部严格成功。离线融合在常规噪声下认出 76/120 件轻物，双倍噪声下只有 40/120，未达到 60 件门槛。未执行降档。

![关节驱动和指尖支撑力融合的独立留出结果](experiments/load_fusion/screening.svg)

## SO-101 触觉与夹持力

[刚性件夹力对照](experiments/rigid_drive/)中，0.95 N 严格成功 120/120。[跨表面复验](experiments/surface_drive/)发现，摩擦较大时 0.85 N 也能达到 72/72，且累计接触载荷更低。

[闭合触觉选档](experiments/tactile_drive/)在另一组 120 个初态上有 6 次退步，全部发生在 155 g 物品上。[抬升时机分析](experiments/tactile_timing/)显示，等到 400 ms 仍有 26/60 件重物被误判为轻物。保持原演示默认控制，两个近邻模型仅用于离线分析。

![固定夹持力下不同时刻的轻重分类结果](experiments/tactile_timing/timing.svg)

## SO-101 八路放置对照

[统一留出实验](experiments/common_placement/)在相同的 96 个初态上比较八种控制。半速加保护严格成功 70 次，比原控制多 38 次，未发生碰撞。150 g 和 155 g 的 24 个窄盒仍全部失败。

![八路控制在不同物品上的严格成功次数](experiments/common_placement/comparison.svg)

### 放置速度对照

[等时停留与分段降速](experiments/descent_timing/)和[全程均匀降速](experiments/uniform_descent/)各有 96 个留出初态。两轮均以全程半速严格成功最多，代价是每次比原速多用 1.15 秒。默认策略未变。

![SO-101 放置严格成功、碰撞、高载与周期](experiments/uniform_descent/timing.svg)

## 正常退臂时，分开并不代表物体留在原位

[alpha.25 的 720 个新初态](experiments/normal_release_motion/)中有 22 次未报警却在松爪截止时仍有接触。原轨迹退臂后 22 次都持续分离，保持放置目标时 0 次。但原轨迹在仍有接触力时，物体的最大横向位移中位数为 **10.39 mm**，另有两个圆柱在分开后明显翻转。原截止评分保持不变。

## 历史对照 · 多等一会儿能松开吗？

[alpha.24 的 60 个新初态](experiments/relief_replication/)中，11 次未报警的抓取在释放截止时仍然接触。把这 11 个案例各重放两次，保持相同的松爪反馈和退出时长。按原轨迹退臂时，11 次都在截止后 188–336 ms 分开。保持放置目标再等 920 ms 时，0 次持续分离。

这些都是原评分中的失败案例，两组各有 3 次碰撞。结论仅适用于这批重放，仍需核对退臂时是否带动物体。[查看逐例对照](experiments/relief_replication/hold.json)

## 放置后夹指打不开时，轻抬是否有用？

[alpha.21 配对实验](experiments/load_relief/)中，720 个留出初态有 3 次实际执行微量卸载。1 次恢复了安全退出，另有 1 次物体被带高 2.025 mm，超过 2 mm 上限。默认控制不变。

![开发集一次成功卸载的桌面载荷和开度曲线](experiments/load_relief/trace.svg)

图中是开发集的一次成功退出。阴影为 160 ms 的目标调整期，后续撤离仍须通过原来的检查。

## 实验重放 · SO-101 撤离超时后怎么办？

夹爪撤离时如果触觉数据中断，机械臂先停住。等到关节稳定，并收到停下后采集的两组有效读数，才允许向原终点重新规划一次。再次超时就停止。

| 原策略 · 超时后保持停止 | 新策略 · 重新观察后继续撤离 |
|---|---|
| ![原策略下夹指停在圆柱上方，间距约 44 mm](experiments/withdrawal_timeout_recovery/withdraw.png) | ![同一圆柱重规划后，夹指升高，间距约 88 mm](experiments/withdrawal_timeout_recovery/reobserve.png) |
| 最终指物间距 **43.6 mm**，退出未通过 | 最终指物间距 **87.9 mm**，退出通过 |

两图为同一留出案例的 MuJoCo 无窗口重放，使用相同视角，调整了照明和物体配色以便观察。圆柱直径 51 mm、高 53 mm、质量 145 g，种子为 6270103。图中物体已放下，评价的是夹爪能否安全撤离。

720 个配对初态中有 234 次搬运或放置中止，其中 9 次撤离时触觉超时。新策略让其中 2 次通过退出验收，全部中止中的安全退出从 **217 增至 219**。两组严格抓放成功均为 **234/720**。超时样本较少，实验控制尚未设为默认。

![9 次触觉超时的逐例结果，两次新增通过，两次此前已碰撞](experiments/withdrawal_timeout_recovery/timeout-exits.svg)

[实验协议和完整结果](experiments/withdrawal_timeout_recovery/) · [逐例记录](experiments/withdrawal_timeout_recovery/audit.json) · [复核方法](experiments/REPRODUCIBILITY.md)

## Windows 启动

安装 64 位 Python 3.12。克隆仓库或解压 ZIP 后，在含有 `run.ps1` 的目录打开 PowerShell。启动脚本会创建项目内的 `.venv` 并安装依赖。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1
```

这里的执行策略只用于新开的 PowerShell 进程，不修改系统设置。若不想用启动脚本，也可手动运行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe grasp.py
```

首次安装需要联网。默认打开 Panda、方块和规则控制，种子为 42。按 **G** 开始，再按 **G** 从头重播。按 **Esc** 退出。用 `python grasp.py --classic` 可打开 v0.1 原版窗口。

## 项目结构

| 目录 | 内容 |
|---|---|
| [robot_grasp](robot_grasp) | 仿真、学习算法、训练脚本和 3D 窗口，按任务分包 |
| [tests](tests) | 单元测试与仿真回归测试 |
| [model](model) | 五台机械臂的 MJCF、网格和许可证 |
| [experiments](experiments) | 各专题的权重、实验记录、评测报告和截图 |
| [docs](docs) | 历史实验手册和目录迁移指南 |

原有 `run.ps1` 和 `python grasp.py` 入口保持不变。其他脚本从根目录以模块方式启动，例如 `python -m robot_grasp.robots.robot_view --robot so101`。旧命令和分支迁移见[开发指南](docs/layout.md)。

## 从触觉失载到撤离控制

[![alpha.90 偏心目标台架复核](experiments/eccentric_load/offset.svg)](experiments/eccentric_load/)

[alpha.90 偏心复验](experiments/eccentric_load/)发现，当邻物变轻时，目标重心向邻物偏移会掩盖质量变化。把重心从几何中心向邻物移动 4 mm，力矩复核的重判轻从 0/64 上升到 54/64。因此保留原控制器，不把这一判断用于自动降力。

[![alpha.86 近邻台架测试](experiments/contour_cells/near.svg)](experiments/contour_cells/)

[alpha.86](experiments/contour_cells/) 在旋转阵列上按深度轮廓选格。近邻轻物覆盖从 27/60 提高到 46/60，仍有 26/120 次混入邻物载荷。两物体没有直接接触，后续将验证贴靠与挤压。

[![SO-101 闭环降力实验的分组冲量变化](experiments/online_relief/paired.svg)](experiments/online_relief/)

[alpha.77 配对实验](experiments/online_relief/)中，固定档和闭环都严格完成 240/240。闭环平均法向冲量降低 2.12%。这项测试使用已标定宽区和刚性单物体，未测量易碎品损伤率。

各版本使用独立的留出初态，表中只比较同一轮的配对结果。

| SO-101 实验 | 主要结果 |
|---|---|
| [alpha.110 卸载时序与错误空载审计](experiments/unload_timing/) | 重放 420 次历史留出，窗口推后 5 ms 误选 15 次，假空载提前至 420 ms 误选 360/360。停止部署。 |
| [alpha.109 微抬风险树](experiments/unload_risk/) | 420 次独立留出，五种观测下均拦截 360/360 个垫高样本，但报警前已有 120 次共抬。仅离线使用。 |
| [alpha.108 共同抬升与错误空载](experiments/pad_attachment/) | 56 次试探，强连接 16 次共同抬升均误放行。错误空载重放误选 48/48。物理门槛未过。 |
| [alpha.107 固定力微抬与残余载荷](experiments/residual_lift/) | 180 次留出均完成微抬、放回和退出，残余判据放行 60 个直接支撑、拒绝 120 个自由垫。仅适用于允许试夹的受控台架。 |
| [alpha.106 微推求解敏感性](experiments/shear_sensitivity/) | 24 个新初态各 3 档。高摩擦垫误选 6、8、6 次，20 次迭代有四次决定改变，不能依赖微滑移。 |
| [alpha.105 双高度柔顺微推](experiments/shear_probe/) | 24 次自由体仿真，双高度将垫高误选从 16 降至 2，两例均为高摩擦薄垫。开发未过。 |
| [alpha.104 裸物参考高度与错配](experiments/reference_height/) | 72 个开发初态，正确参考拦截 32 次薄垫误选。静默替换参考后 32 次误选全部复现。未进留出。 |
| [alpha.103 同色齐边薄垫反例](experiments/flush_support/) | 120 桌开发，主动误选 21/96 个垫高物，双侧均通过仍误选 8 个。同色齐边与直接支撑的 24 对原规则记录相同。 |
| [alpha.102 主动底边选侧](experiments/edge_side/) | 灰色内缩垫留出 480 桌，等帧数下主动相对任一固定侧多放行 60 桌直接支撑，薄垫误选 0/240。 |
| [alpha.101 同模型背景对照](experiments/recessed_background/) | 固定模型裁剪范围，无遮挡直接支撑 8→60/60，垫高误选 0/120。与下行共用种子编号，尺寸不同，分开统计。 |
| [alpha.101 窄板背景与底边复测](experiments/edge_background/) | 240 对留出，背景加低角度检查通过 57/60 个无遮挡直接支撑，薄垫零误选，挡板后直接支撑 0/60。 |
| [alpha.100 同顶高薄垫与底边观察](experiments/support_edge/) | 32 个开发场景，低角度拦截两次薄垫误选，无遮挡直接支撑仅放行 1/8。开发未过。 |
| [alpha.99 支撑过滤与视角消融](experiments/order_ablation/) | 重放 420 桌，单张顶视加过滤保持 251 桌正确、零误选，少用 354 帧。排序没有带来额外正确选择。 |
| [alpha.98 双目标排序与顶视](experiments/target_order/) | 420 桌留出中，排序加顶视选对 251/300 桌可选目标，误选 0 桌。比固定加顶视多选对 91 桌，多用 75 帧。 |
| [alpha.97 等预算遮挡重观察](experiments/active_occlusion/) | 30 个静态场景，单帧正确 6 个，固定侧视和主动侧视均为 18 个。主动选视角未增加收益。 |
| [alpha.96 双板与反向承重](experiments/dual_plate_transfer/) | 72 次开发。视觉隔离与总重校验在正常读数下误判重物 0/36，两路同时少读 20 g 时误判独立支撑重物 9/12。 |
| [alpha.95 区域与质量可行性](experiments/region_feasibility/) | 重放 alpha.94 的 144 条轨迹。虚拟区域扩大至 156 mm 后，60/144 满足位移和边界要求，保守判轻覆盖仍为 0/72。 |
| [alpha.94 宽平推头与边界](experiments/planar_pusher/) | 48 个初态各试三种方案。平面推头 48/48 达到 40 mm 相对位移，但三种方案均无一次同时满足位移和边界要求。 |
| [alpha.93 球形推头台架](experiments/physical_displacement/) | 96 次开发均接触邻物。70 mm 行程下，前后均满足边界要求的场景为 0/48。 |
| [alpha.92 压力中心误差预算](experiments/motion_budget/) | 重放 384 对，网格和力矩均轻覆盖 138/192、零重判轻。力矩两次各轴再偏 1 mm 时保守覆盖仅 45/192。 |
| [alpha.91 受控位移与两次压力中心观测](experiments/relative_motion/) | 理想重定位 384 对。+4 mm 重判轻 56→0/64，全组轻覆盖 138/192，边界额外弃权 102 次。未执行机械臂推拨。 |
| [alpha.90 偏心物品与等重歧义](experiments/eccentric_load/) | 留出 384 次，独立力矩复核居中重判轻 0/64，向邻物偏移 4 mm 后 54/64。未准入。 |
| [alpha.89 同形换重与压力中心复核](experiments/moment_check/) | 留出 384 次，视觉差分重判轻 88 次，网格复核 1 次，独立力矩复核 0 次。换件轻物全部弃权。 |
| [alpha.88 已有邻物的差分称重](experiments/differential_scale/) | 留出 480 次，实际接触的轻物识别 0→90/95。移出邻物时直接差分重判轻 37 次，视觉版全部弃权。 |
| [alpha.87 接触邻物与载荷转移](experiments/contact_transfer/) | 留出 480 次，窗内接触的 152 件轻物均未判轻。搭接承重约 20 g，单帧轮廓不准入。 |
| [alpha.86 按轮廓选择旋转网格](experiments/contour_cells/) | 360 次静置，近邻轻覆盖 27→46/60，邻物混入 58→26/120。无直接物间接触，不能外推到挤压。 |
| [alpha.85 旋转阵列标定](experiments/grid_rotation/) | 留出 360 次，只补平移重判轻 58/180，可行域并集为 0/180。近远邻覆盖 74/120，真值 84/120。 |
| [alpha.84 细网格独立平移标定](experiments/grid_origin/) | 新台架 360 次，双轴错位重判轻 150→0/180，邻物轻覆盖 112/120。固定轴向，单次缺测全弃权。 |
| [alpha.83 双物体分区称重](experiments/segmented_scale/) | 台架留出 360 次。8×8 近远邻轻覆盖 0→88/120，16×16 为 111/120。8×8 错位 10 mm 时重判轻 77/180。 |
| [alpha.82 称重区域尺寸](experiments/weighing_area/) | 清场时边长 72→104 mm 使轻覆盖从 76 增至 394/480，加入额外 20 g 后只剩 46/480。 |
| [alpha.81 稀疏旋转标定](experiments/sparse_rotated_scale/) | 读数中位数从 364 降为 118，轻覆盖从 70 降至 48/480。 |
| [alpha.80 旋转区域与角点](experiments/rotated_scale/) | 80 次留出抓取各回放 8 种姿态，四边拟合后零重判轻，轻覆盖 109/320。 |
| [alpha.79 四边标定与角点复核](experiments/square_calibration/) | 复验 PR #1 后新增 120 次固定档仿真，全部严格成功。8 mm 错位下重判轻 1→0，轻覆盖 3→33/60，54 次全方向弃权。 |
| [alpha.78 阈值两侧独立复验](experiments/threshold_relief/) | 240 对全部严格成功。135、140 g 分别降力 38、29/48，≥145 g 零降力，平均法向冲量降低 1.32%。 |
| [alpha.77 闭环抬升降力](experiments/online_relief/) | 两组均严格完成 240/240。轻物 108/120 降力，重物 0/120，平均法向冲量降低 2.12%。 |
| [alpha.76 自适应边界探测](experiments/adaptive_probe/) | 固定档 240/240。复核用 16–19 读，中区轻覆盖 32→46/120，一次读错后保持一致。 |
| [alpha.75 独立标准物标定](experiments/edge_calibration/) | 固定档 240/240。中区错位时重判轻 6→0，重标定轻覆盖 36/120，正确坐标 62/120。 |
| [alpha.74 区域称重与深度边界](experiments/scale_boundary/) | 固定档 240/240。配准正确时主方案零重判轻，12 mm 全弃权。边界错 15 mm 后窄区、中区分别误判 3、2 次。 |
| [R5 方形称重区独立复验](experiments/scale_region/) | 两轴各偏 2 mm 时，3 mm 余量让压力流重判轻从 13/60 降为 0/60，轻覆盖从 59/60 降至 31/60。 |
| [R5 四边二分探测](experiments/region_calibration/) | 重放 PR #1 的 8 mm 双轴错位，压力流重判轻 2→0/60，轻覆盖 4→44/60。需独立探针和 ±0.2 mm 定位扰动条件。 |
| [R5 探针定位误差复验](experiments/probe_intervals/) | 每轴错位 8 mm、定位扰动 ±0.5 mm 时，二分标定失败 48→0/48，新压力流轻覆盖 73/120，重判轻 0/120。 |
| [R5 大方盒感应区](experiments/box_support/) | 96 mm 感应区使原 52 mm 轻盒漏载 22→0/24。压力流单读覆盖 102/120，十读 119/120，重判轻均为 0。整机开发 47/48，未准入。 |
| [R5 双目标隔离与主动侧视](experiments/isolated_selection/) | 480 桌留出中，等帧数下可选桌正确数 240→300/360，误选均为 0。单独的[薄垫开发组](experiments/isolated_selection/THIN.md)仍误选 6 次，未进入抓放。 |
| [alpha.73 称重与抬升双重确认](experiments/load_confirmation/) | 单处偏差留出无重判轻，双处偏低同时发生时仍有 2 或 42 次误判。禁止实际降档。 |
| [alpha.72 独立桌面称重](experiments/table_scale/) | 固定档 240/240。正常承托压力流轻覆盖 114/120，零重判轻。少读 20 g 时误判 114 件重物。 |
| [alpha.71 早期观测预算](experiments/observation_budget/) | 36 条历史轨迹，零延迟乐观精度下界仍为 14.81–15.42 g，转向独立观测。 |
| [alpha.70 对称变速抬升](experiments/balanced_lift/) | 两路各 12/12 严格成功。1000 ms 乐观标准差中位数 120.71→58.66 g，240 ms 无稳定改善，未准入。 |
| [alpha.69 承重加速度辨识](experiments/acceleration_contrast/) | 12/12 严格成功，三个时间窗均无压力样本达到预设辨识精度。 |
| [alpha.68 共同偏置防护](experiments/common_bias/) | 拦截一次误判，但主流和压力轻覆盖只有 10、8/24，未准入。 |
| [alpha.67 学习式双通道判轻](experiments/load_discriminant/) | 双倍噪声轻覆盖 60→108/120，但同向漂移重判轻 6/120。未采用。 |
| [alpha.66 关节与指尖融合](experiments/load_fusion/) | 独立留出固定档 240/240。主流、压力、漂移各识别 76、40、36/120 件轻物，无重判轻，压力覆盖未达标。 |
| [alpha.65 有限历史重发](experiments/joint_redundancy/) | 三份重发使主流弃权 16→0，轻覆盖 4→16/24。六份压力流只有 10/24，不准入。 |
| [alpha.64 早期关节负载](experiments/early_joint_load/) | 开发 48/48。主筛选覆盖 6、4、4/24，各弃权 24 次，未进留出。 |
| [alpha.63 关节负载与空载参考](experiments/joint_load/) | 固定高档 48/48。主流、压力、漂移轻覆盖 4、2、2/24，未进入留出。 |
| [alpha.62 稳定承重窗口](experiments/tactile_stable_load/) | 主流、压力、漂移轻物覆盖 9、6、0/24，未通过。 |
| [alpha.61 较晚参考](experiments/tactile_late_zero/) | 漂移重判轻降至零，高噪声只覆盖 2/24 轻物。 |
| [alpha.60 零偏校准](experiments/tactile_zero/) | 保守上界无重判轻，压力覆盖 5/24。 |
| [alpha.59 有符号承重](experiments/axial_tactile/) | 压力流仍有 2 次重判轻。 |
| [alpha.58 有序触觉](experiments/ordered_tactile/) | 240 个留出初态，固定高档全部严格成功，筛选仍有误判。 |
| [alpha.57 触觉辨识时机](experiments/tactile_timing/) | 历史交叉验证正确数从闭合时的 62 增至抬升 400 ms 后的 78/120，仍将 26/60 重物误判为轻物，不用于降档。 |
| [alpha.56 闭合触觉选档](experiments/tactile_drive/) | 两个离线近邻模型均 114/120，固定 0.95 N 为 120/120。六维模型共同成功冲量低 2.3%，六次退步均在重物组，不采用。 |
| [alpha.55 重物夹力跨表面复验](experiments/surface_drive/) | 原表面三档严格成功 37、67、72/72。较高摩擦上三档均 72/72，0.85 N 冲量最低。 |
| [alpha.54 刚性重盒夹持力](experiments/rigid_drive/) | 0.85、0.90、0.95 N 严格成功 49、103、120/120。最高档无碰撞，49 个共同成功初态平均法向冲量增加 10.6%。 |
| [alpha.53 八路统一留出](experiments/common_placement/) | 12 种子 × 8 配置。原控制与半速保护严格成功 32→70/96，碰撞 12→0。保护相对半速消除 2 次互碰。 |
| [alpha.52 窄重盒保护压力验证](experiments/narrow_guard/) | 108 对互碰 11→0，严格成功均为 36。42 个初态在放置前已停止。 |
| [alpha.51 全程均匀降速](experiments/uniform_descent/) | 863 与 1007 步各严格成功 92/96，半速 93/96。两档在同一重方盒分别新增碰撞和未释放。 |
| [alpha.50 下降早段失持保护](experiments/descent_guard/) | 128 对留出均严格成功且无触发。两个历史互碰复跑均避免碰撞，未完成主动撤离，不计成功。 |
| [alpha.49 等时长与分段降速](experiments/descent_timing/) | 全程半速严格 95/96，等时停留 72/96，仅后段半速 62/96。后段切换新增 6 次碰撞。 |
| [alpha.48 放置降速](experiments/placement_descent/) | 半速下降严格成功 94/96，耗时增加 1.15 s，仍有两次双爪互碰。 |
| [alpha.47 配对动作可达结果](experiments/paired_bounds/) | 518 对历史执行中 75 对两路均失败，含 58 个重方盒。27 个由搬运报警转为放置报警。 |
| [alpha.46 训练种子敏感性](experiments/seed_consensus/) | 一致选择比全量模型少成功 6、7 次，两个延迟条件仍各有 1 次新增高载。 |
| [alpha.45 到达时钟与选择器覆盖](experiments/arrival_window/) | 100 ms 延迟下成功 53→66，跨延迟相对原控制新增 4 个高载初态。 |
| [alpha.44 选择器延迟与缺包](experiments/selector_delay/) | 100 ms 延迟下全部回退，成功 86→71。压力并集相对原控制新增 1 次高载。 |
| [alpha.43 抬升前夹力风险选择](experiments/prelift_choice/) | 128 对原控制、固定提前、学习选择分别成功 71、112、86 次，高载 13、8、5 次。风险概率未胜常数。 |
| [alpha.42 首帧物体夹力迁移](experiments/grip_transfer/) | 198 对执行成功 104→166，碰撞 11→7，仍有 1 次新增碰撞及 96 次个体峰值上升。 |
| [alpha.41 重方盒加力时机](experiments/early_grip/) | 新增方向的 30 对留出执行成功 21→30，碰撞 1→0。高档时间增加，尚未覆盖其他形状。 |
| [alpha.40 异步低载与偏载复核](experiments/asymmetric_closure/) | 恢复目标方盒提前量，但两批成功组各多提前 1 次，不采用。 |
| [alpha.39 多帧方向复核](experiments/contour_retry/) | 原拒绝中新增 28 次物理执行，普通层成功 2/4、近轴层 19/24。7 次失败全为 145 g 方盒。 |
| [alpha.38 单包联合独立复核](experiments/joint_replication/) | 压力下保留 13 个失败获益，成功提前 6→4。原通道有 1 例损失额外提前量。 |
| [alpha.37 深度候选宽度边界](experiments/width_boundary/) | 60 mm 的 48 个初态均拒绝，44 个因像素补偿改变判定。58、59 mm 另有 6 次方盒拒绝。 |
| [alpha.36 闭合与接触时序](experiments/contact_closure/) | 压力下单包联合在 10/15 次失败稳定提前，成功提前 4/142。连续确认漏掉一次原本可救回的预警。 |
| [alpha.35 放置闭合时序](experiments/placement_closure_chronology/) | 20 次静默失败中 15 次提前至少 60 ms，153 次成功释放中 3 次也提前。另有 72 次感知拒绝。 |
| [alpha.34 搬运开度参考](experiments/carry_reference_audit/) | 37 个补充事件中可用参考从 33 增至 37，配对 AUC 仍为 0.670。 |
| [alpha.33 相对抬升开度](experiments/lift_relative_aperture/) | 相同完整样本中相对开度 AUC 为 0.833，原始开度为 0.667，成功释放仅 3 例。 |
| [alpha.32 双指冲击延迟确认](experiments/pending_impact/) | 回放 960 初态，恢复直接否决的两次漏警，压力误警仍为 20/488。 |
| [alpha.31 双指瞬态误警鉴别](experiments/bilateral_confirm/) | 新留出误警 8→7/68，历史压力下新增两次漏警，放弃直接否决。 |
| [alpha.30 突发缺包压力测试](experiments/burst_warning/) | 120 初态中双指补充将短窗或漏警从 1 降至 0，历史复核新增 1 次误警，保留默认。 |
| [alpha.29 有界缺包预警](experiments/bounded_gap/) | 240 个新初态中，跨一缺包使 4 次失败更早预警，未减少误警。两次历史短窗只改善一次。 |
| [alpha.28 双包证据](experiments/dual_packet_evidence/) | 480 个留出初态中，筛选减少 2 次误警，但漏掉 2 次失败，不采用。 |
| [alpha.27 持续高载预警](experiments/sustained/) | 三包少一次误警，但失败组最短提前量由 168 ms 降到 48 ms，不启用。 |
| [alpha.26 开爪前预载](experiments/place_preload/) | 21 次未报警松爪失败均有预载。延迟触觉命中 21/21，成功组误警 7/114。 |
| [alpha.25 正常退臂](experiments/normal_release_motion/) | 22 次未报警释放失败均出现接触拖拽，未修改控制。 |
| [平行实验 · 微卸载](experiments/micro_unload/) | 剔除与 alpha.21 重复的 144 个配置后，安全退出由 147 增至 150 次。未切换默认。 |
| [alpha.24 新种子复验](experiments/relief_replication/) | 60 个留出初态没有触发卸载，不能估计反应时间。11 次未报警松爪失败均在退出时才分开。 |
| [alpha.23 卸载时序复核](experiments/relief_timing/) | 已知 16 个初态的 48 条轨迹与归档一致。最短案例中，移动后的触觉包仅比越界早 2 ms 可用。 |
| [alpha.22 卸载幅度对照](experiments/relief_amplitude/) | 480 个临界负载初态中，安全退出从 184 增至 189（1 mm）或 190（2 mm）。两档均有物体越界反例。 |
| [alpha.21 放置后微量卸载](experiments/load_relief/) | 安全退出 191→192/212，但物体最大抬高 2.025 mm 超过预设上限。未采用。 |
| [alpha.20 开爪受阻](experiments/jaw_constraint_audit/) | 28 次释放失败中有 24 次出现切向阻力主导的饱和样本，692 次成功释放中未观察到。属于事后诊断。 |
| [alpha.19 撤离条件](experiments/withdrawal_admission_audit/) | 720 个初态中保留 12 次感知拒绝，708 对执行结果一致。两次报警后开爪受阻。 |
| [alpha.18 逆运动学](experiments/withdrawal_ik_prefix/) | 16 次使用原路径的可达部分，安全退出仍为 198/222，未启用。 |
| [alpha.17 超时恢复](experiments/withdrawal_timeout_recovery/) | 超时后最多重规划一次，9 次超时中的安全退出从 5 次增至 7 次。 |
| [alpha.16 报警确认](experiments/selective_confirmation/) | 等待确认没有减少误警，碰撞从 15 次增至 16 次，未采用。 |
| [alpha.15 有界撤离](experiments/guarded_withdrawal/) | 停臂松爪后增加一次受限撤离，235 次中止中的安全退出从 185 次增至 212 次。 |
| [alpha.14 搬运干预](experiments/carry_intervention/) | 碰撞从 212 次降至 15 次，严格成功也从 234 次降至 230 次。 |
| [alpha.13 失载时序](experiments/carry_chronology/) | 仅记录报警，208 次夹指碰撞中有 188 次可提前至少 100 ms 预警。 |
| [alpha.12 触觉干扰](experiments/loss_sensor/) | 仅用历史和当前读数的中值滤波，将 240 次受扰失载中的漏检从 60 次降至 0 次。 |

## v1.0-alpha.11 抬升中提前张开

[实验报告](experiments/early_open/)　超载时提前张开使夹指碰撞从 48 次降至 0 次，48 次正常抓放保持成功。超载任务仍然失败。

## v1.0-alpha.10 抬升末空抓检测

[实验报告](experiments/lift_stop/)　正常负载 48 次全部成功。超载 48 次全部检测到空抓，每次节省 2.65 s，但夹指已在抬升阶段互碰，未通过退出验收。

## v1.0-alpha.9 单物体无窗口统一入口

```powershell
& .\.venv\Scripts\python.exe -m robot_grasp.so101.single_episode --shape box --case strips --out __pycache__/demo
```

加上 `--blocked` 可模拟第四帧继续缺测。使用 `--verify __pycache__/demo/episode.json.gz` 复核原记录。

[实验报告](experiments/single_episode/)　SO-101 支持自定义方箱和圆柱、模拟深度缺测并复核单次抓放。120 个配对初态中有 98 个需要补拍，第四帧仍缺测时全部停止，另外 22 个无需补拍。

## v1.0-alpha.8 当前帧接触区域核验

[实验报告](experiments/fresh_contact/)　在 120 个仅露四个变化像素的横移对照中，新策略全部先停止，收到完整帧后 120 次实跑成功。相同遮挡的静止物体也会等待。

## v1.0-alpha.7 · 边缘容错的独立检验

[静止实跑与隐藏运动压力测试](experiments/edge_independent/)中，圆柱从 111/180 提升至 141/180，但掩盖横移后只露出四个变化像素时，120 个压力样本均被错误接受。保留实验分支的研究结果，不切换默认控制。

## v1.0-alpha.6 边缘变化后的候选补救

[实验报告](experiments/edge_reset/)　复核原传感日志，新增 21 个圆柱工况，两种控制实跑均通过，圆柱从 116/180 提升到 137/180。

## v1.0-alpha.5 实时重观察与在线抓取

[实验报告](experiments/live_recovery/)　帧间推进仿真，含拒绝方箱 141/180、圆柱 116/180。永久缺带全部拒绝，已执行的 514 条留出轨迹全部严格通过。

## v1.0-alpha.4 缺测后的有限重观察

[实验报告](experiments/depth_recovery/)　每种形状的互补条带恢复 60/60，随机缺测恢复 56/60，持续缺测全部拒绝。使用旧场景重放，未新增物理执行。

## v1.0-alpha.3 轮廓定向与冻结触觉模型

[实验报告](experiments/contour_tactile/)　独立方箱 125→180/180，圆柱保持 180/180。冻结联合模型在两种形状均无新增失败，保守峰值规则本批积分更低。

## v1.0-alpha.2 方箱轮廓定向

[配对实验](experiments/square_depth_yaw/)中，方箱严格成功 97→180/180，圆柱保持 180/180。[本机另一次预检的 14 个拒绝初态](experiments/contour_rescue/)也已单独实跑。

## v1.0-alpha.1 方箱与直立圆柱跨形状验证

[实验报告](experiments/single_shape/)　冻结联合模型的重放成功率为圆柱 100%、正方形底箱 59.01%。方箱有 36/180 组没有合格候选，未准入。

## v0.99 受扰多帧触觉风险回退

[实验报告](experiments/so101_multiframe/)　在 360 个新箱体工况的 46080 次受扰决策重放中，切向与法向联合模型相对固定高档无新增失败，法向载荷积分降低 3.11%。

## v0.96 至 v0.98 · 受扰触觉与加力时机

[三档夹力](experiments/so101_three_grip/)和[独立风险校准](experiments/so101_risk_grip/)均未支持切换默认策略。[两阶段复核](experiments/so101_boost_deadline/)在 300 组物理条件、每组 128 次信道抽样下仍有 7 次重放未达到固定高档的严格成功。另见[独立表面摩擦复核](experiments/novel_mass_friction/)。

## v0.95 110 g 重箱加力幅度与时机

[实验报告](experiments/heavy_timing/)　SO-101 抬升 100 ms 后切换至 0.85 N，低摩擦重箱严格成功 42/60 → 60/60，未新增碰撞、释放失败或高载。

## v0.94 未知质量与摩擦迁移

[实验报告](experiments/shear_transfer/)　360 组留出条件下模型 94.70%，空包加力 94.83%。两动作都失败的 18 组全部来自 110 g 低摩擦箱。

## v0.93 噪声、延迟与触觉丢包

[实验报告](experiments/shear_channel/)　受扰规则和学习策略均为 239/240，空包加力规则 240/240。学习策略额外加力 8 次，未改善受扰规则。

## v0.92 切向触觉按需加力

[实验报告](experiments/shear_boost/)　SO-101 在 240 组刚性箱留出条件下全部通过，与固定高档持平，高档累计使用时间减少约 59%。

## v0.91 SO-101 重箱夹力与抬升曲线

[实验报告](experiments/heavy_lift/)　100 g 低摩擦刚性箱，原曲线加力至 0.75 N 后严格成功从 0/60 提高到 60/60，单换曲线仍是 0/60。

## v0.90 早期触觉失败预测

[实验报告](experiments/early_grasp_risk/)　960 次独立验证，早期触觉使 Brier 从 0.1458 降至 0.1096，但 SO-101 低摩擦重箱在 0.60 N 下 60 次失败均漏报。

## v0.89 跨臂质量与摩擦配对

[实验报告](experiments/novel_physics/)　对 100 g 低摩擦箱，SO-101 在 0.60 N 下全部抬起，严格放置却是 0/60。两档动作事后择优没有超过最佳固定动作。

## v0.88 Panda 与 SO-101 夹力标定

[实验报告](experiments/novel_force_calibration/)　三档名义夹力下，实测关节驱动力一致，但接触建立时机不同。0.46 N 时，闭爪最后 100 ms 无明显接触的场景为 Panda 0/60、SO-101 32/60。固定质量和摩擦下的结果仅供仿真对照。

## v0.86–v0.87 SO-101 等时抬升与失载退出

[等时抬升实验](experiments/so101_novel_lift_profile/)中，改用五次曲线后留出集严格成功从 45/60 提升至 58/60，但有一次新增释放失败。[新一组留出场景](experiments/so101_novel_lift_exit/)中，五次曲线成功 59/60。启动失载退出后，在常规和延迟丢包条件下都消除了最后一次互碰，严格成功仍是 59/60。结果限于固定质量和摩擦的仿真箱体，默认控制保持不变。

## v0.85 SO-101 抬升与搬运时长

[四组配对实验](experiments/so101_novel_timing/)中，单独加快抬升、搬运或同时加快两段都增加了互碰。原时序严格成功 36/60，三种加速方案分别为 28/60、32/60 和 25/60。保留原控制器。

## v0.84 SO-101 抓取与放置高度解耦

[高度对照实验](experiments/so101_novel_height_factorial/)中，60 个留出初态的基线严格成功 44 次。16 次失败中有 8 次在进入放置阶段前已失载。降低放置目标 3 mm 没有增加严格成功次数，默认控制保持不变。

## v0.80–v0.83 SO-101 抓取动作学习与失载退出

[144 次物理仿真](experiments/so101_novel_actions/)用于训练和开发抓取动作评分器。[独立留出](experiments/so101_novel_frozen/)中原规则严格成功 43/60，学习策略与最佳固定动作均为 55/60。模型在全部场景选择相同动作，并新增两次释放失败，未切换默认策略。

[失载后停臂开爪](experiments/so101_novel_exit/)在[延迟和丢包实验](experiments/so101_novel_transport/)的两种传输条件下都将夹爪互碰从 18 次降至零。严格成功仍为 42/60，滑落问题尚未解决。

## v0.73–v0.79 深度与触觉可靠性、新物品抓取

[原始深度掩码](experiments/so101_depth_provenance/) 能识别背景填补掩盖的缺测。[触觉传输回放](experiments/so101_tactile_transport/) 对比了延迟和不同丢包模式，两项均未改动默认控制。

新物品实验从[支撑评分](experiments/novel_support/)、[深度抓取候选](experiments/novel_depth_proposals/)和[双臂预检](experiments/novel_arm_preflight/)推进到物理抓取。采用[工具高度下限](experiments/novel_height_pick/)后，Panda 和 SO-101 在同一组留出箱体上各成功 48/60。另一次 [SO-101 窄低箱实验](experiments/so101_novel_retention/)中，60 次全部抬起，47 次完成严格放置。

## v0.66–v0.72 SO-101 重新观察与障碍漏检

[抬升返回时序](experiments/so101_lift_return/) 的两种偏移方案在开发集均成功 15/20，出现新增互碰，保持原控制器。[静止重新观察](experiments/so101_fresh_observation/) 能恢复瞬时丢失的深度帧。恢复后若只放行[原候选路线](experiments/so101_recovery_route/)，留出集成功 26/60，拒绝 34 次，未发生碰撞或损伤。放行扩展路线时成功 47/60，但有 7 次碰撞、4 次损伤。

[双视角局部孔洞](experiments/so101_local_depth_holes/) 可能让两个相机同时漏掉邻盒。[共同缺失比例超过 2% 时拒绝空场判断](experiments/so101_empty_visibility/) 能挡住原测试里的误空，但在[更小的孔洞](experiments/so101_visibility_spatial/)下仍会漏检。[重叠窗口](experiments/so101_visibility_windows/) 将新留出集的误空从 12 次降至 1 次，同时新增 2 次空场误拒，未通过验收。后四项只评估感知，未接入机械臂执行。

## v0.63–v0.65 SO-101 杯身接触与持稳

[失持前信号](experiments/so101_preloss_footprint/)在两个采样相位下未能稳定提前报警。[降低抓取高度](experiments/so101_pick_height/) 2 mm 后，Linux 留出集严格放置从 47/60 变为 48/60，但右指接触位置没有稳定改变。

[横向偏移](experiments/so101_transverse_contact/)把抓取点沿手坐标 X 轴移动 ±2 mm。负向偏移在 Linux 开发集从 11/20 提高到 13/20，却出现新的双爪互碰；正向偏移只有 3 对通过预检。两者都未进入留出评估，默认控制不变。下一轮将固定接触位置，单独比较抬升时的横向返回时序。

## v0.60–v0.62 SO-101 腕角扩展与杯身持稳

[扩展终端腕角](experiments/so101_terminal_yaw/)让机械臂在原抓姿被障碍挡住时尝试更多方向。三批独立仿真各有 12 个杯子初态和 5 种布局。按 Linux 归档，同批原方案与扩展方案的严格放置次数分别为 24→40、24→49、27→46，每批共 60 对。后两版沿用同一规划器，增加了观测记录。

[碰撞归因](experiments/so101_collision_attribution/)和[失持时序](experiments/so101_retention_chronology/)显示，部分新增路线避开了盒子，杯子却在搬运中失去夹持。腕角扩展仅用于独立实验，未切换默认策略。

## v0.55–v0.59 SO-101 轨迹与失持预警

[分阶段降高](experiments/so101_stage_height/) 可以恢复部分不可达路线，但仍有碰撞和损伤。三轮[失持预警](experiments/so101_preloss_shadow/)、[混合扰动](experiments/so101_mixed_pulse/)和[方向复核](experiments/so101_pulse_direction/)未找到能稳定提前报警的规则，自动补力保持关闭。

[左侧障碍诊断](experiments/so101_box_geometry_swap/)固定关节轨迹后分别使用加边拟合盒、去边拟合盒和真实仿真盒检查净空。左侧近方盒的 12 个初态均无合格路线，右侧近方盒的光学方案成功 12/12。v0.60 进一步检查了抓取终点的空间。

## v0.46–v0.54 SO-101 可达性与脱夹处置

[九组实验](experiments/README.md)从方位角修正的可达性检查推进到夹力、触觉预警和脱夹后的干预。[v0.53](experiments/so101_mug_loss_stop/) 的 12 个马克杯初态中，原学习策略和脱夹后停臂加卸力均有 3 次直立放置。组合介入组没有记录到碰撞或损伤，但杯子仍然落桌。预先设置 0.44 N 或 0.46 N 夹力下限的两组各成功 11 次。结果限于当前仿真杯型，默认控制不变。

[v0.54 单独卸力对照](experiments/so101_jaw_only_unload/) 用 24 个新杯初态分离了两种指令的作用。Linux 归档里只卸力仍有 7 次损伤，停臂加卸力为 0 次，两者都没有提高直立放置次数。这两例逆运动学失败在 v0.55 中单独复核。

## v0.41–v0.45 SO-101 少样本跨臂迁移

给 SO-101 只留 30 次训练尝试，怎样分配给方块、球、水瓶、鸡蛋和马克杯？前三版复用 v0.21 的训练数据，v0.44 另采集了 45 条角度探测记录供三组策略取样。每版用 12 个新种子、每个种子 5 种物品评估，各策略在相同初态下完成抬升、搬运和释放。下表列出各版的归档结果，比较限于同一版内。

| 实验与复现命令 | 主要发现 |
|---|---|
| [v0.41 更换训练样本](experiments/so101_support_draws/) | 三组迁移策略分别成功 57、54、56 次，同预算从零训练分别成功 58、43、54 次，每组共 60 次。迁移收益随样本变化。 |
| [v0.42 分散训练场景](experiments/so101_fixture_coverage/) | 分散位置和偏航扰动后，三组迁移策略的最低成绩从 54/60 提高到 58/60。同期一组从零训练策略的碰撞从 6 次增至 12 次。 |
| [v0.43 同一物品的两个位姿](experiments/so101_within_item_pose/) | 每种物品在两个位姿各尝试 3 个动作。加入目标臂位姿交互项后，迁移和从零训练各 180 对结果的成败均未改变，部分动作和碰撞记录有变化。 |
| [v0.44 重复角度探测](experiments/so101_azimuth_support/) | 在两个位姿重复 −12°、0°、+12° 的接近动作，角度与接近平移联动。加入目标臂位姿交互项后，180 对结果中仅多成功 1 次。 |
| [v0.45 限幅角度修正](experiments/so101_yaw_residual/) | 复用 v0.44 探测数据，将方位角修正限制在 ±4°。三组成功数分别从 52、47、50 变为 51、52、51，每组 60 次。第三组新增两次逆运动学失败，未启用默认修正。 |

每组策略共享测试场景，配对结果不能当作独立场景计数。这些实验沿用原仿真控制器，未接入视觉避障，也未更换默认策略。

## v0.38–v0.40 SO-101 近障碍抓取

三组实验沿用已有策略，在已知马克杯与单个静止盒子的仿真场景中比较规划方法。各版本的留出场景不同，结果仅在同一行内比较。拒绝执行计入分母。

| 实验与复现命令 | 归档留出结果 |
|---|---|
| [v0.38 双视角深度估计障碍](experiments/so101_depth_obstacles/) | 正常观测下，原腕角、深度选角、真值选角分别成功 37、63、68 次，共 84 个场景。另有 12 次缺测诊断，深度方案均拒绝执行。 |
| [v0.39 缩窄接近开口](experiments/so101_approach_gap/) | 72 个场景中，仅调腕角成功 14 次，允许缩窄开口后成功 16 次。 |
| [v0.40 平移杯身抓取点](experiments/so101_grasp_offset/) | 60 个场景中，仅调腕角、缩窄开口、平移抓取点分别有 11、12、28 次满足双侧夹持杯身并干净直立放置的要求。 |

v0.40 保持 64 mm 开口，在腕角调整无解时尝试向远离障碍的方向平移 3、5、7 mm。右侧近方盒成功 9/10，左侧近方盒仍为 0/10。预检覆盖接近、下降和静态闭爪，搬运与释放仍需实际仿真验证。

## v0.36–v0.37 SO-101 视觉抓取与腕角避碰

- [视觉位姿驱动的杯身放置](experiments/so101_mug_visual_body/README.md)中，俯视组完成 15/32，侧视与双视角融合各完成 30/32。俯视组有 15 次因缺少朝向信息而未启动。在双方都启动的 17 个场景中，俯视与侧视各完成 15 次。
- [已知障碍几何的腕角对照](experiments/so101_wrist_clearance/README.md)中，杯子位姿来自双视角深度图，障碍物的位置和形状由仿真提供。在原角与 ±5°、±10° 中选择腕角后，无碰撞直立放置从 35/60 增至 56/60。其余 4 次均在左侧高盒场景中放弃执行，计入分母。该实验尚未验证仅靠视觉定位障碍物时的表现。

## v0.29–v0.35 SO-101 杯沿接触与深度视觉

| 版本 | 实验 | 主要发现 |
|---|---|---|
| v0.35 | [双视角深度估计](experiments/so101_mug_two_view/README.md) | 108 个有把手场景中，主视角判对 60 个朝向，第二视角和融合各判对 72 个。融合在 24 个无把手场景中均未输出朝向。 |
| v0.33–v0.34 | [杯口与杯腔判定](experiments/so101_mug_depth_gate/README.md) · [杯把关联](experiments/so101_handle_association/README.md) | 检查附近物体和深度缺测是否导致误认。证据不足时可只输出杯心。 |
| v0.32 | [深度位姿驱动抓取](experiments/mug_rgbd_planning/README.md) | 已知尺寸、无遮挡的单杯场景中，深度组直立放置 12/12，模拟定位误差组 11/12。 |
| v0.29–v0.31 | [杯沿接触](experiments/mug_rim_contact/README.md) · [接触力与摩擦](experiments/mug_rim_force/README.md) · [脱夹预警](experiments/mug_retention_shadow/README.md) | 分别记录双指接触、空中掉落与预警时机。预警只做观测，不干预夹爪。 |

v0.33 至 v0.35 单独评测感知，朝向判对数不能当作抓取成功次数。所有实验均保留原有演示入口。

## v0.28 SO-101 把手支撑放置排查

区分持杯时的杯底支撑与脱夹后的撞桌。仅降低搬运终点未改善新场景的直立放置。[配对记录和代码](experiments/mug_support_transfer/README.md)。

## v0.27 SO-101 马克杯直立放置对照

加入独立的杯底着桌和姿态判据。新场景里把手夹持可复现，但未通过完整直立放置。[判据、对照和复现代码](experiments/upright_mug/README.md)。

## v0.26 SO-101 马克杯实际接触验证

记录双指受力的部位，区分朝把手移动和实际夹住把手。固定姿态的横移未建立双指把手夹持。[无扰动对照与复现代码](experiments/mug_footprint/README.md)。

## v0.25 SO-101 强扰动抓姿排查

固定夹力控制时，扫描抓取高度和夹持方向。1 N 扰动下未找到可推广的偏移，保留原策略。[方法、逐场景记录和独立基线](experiments/grasp_geometry_stress/README.md)。

## v0.24 SO-101 快速防滑对照

在 0.65 N 扰动下，马克杯完整放置在归档实验中由 11/20 增至 19/20，在 [Windows 复跑](experiments/REPRODUCIBILITY.md#windows-复核记录)中由 12/20 增至 19/20。1 N 下两种物品仍未成功。实验不改变默认控制器。[方法、限制与配对结果](experiments/fast_slip/README.md)。

## v0.23 SO-101 低悬停可达性实验

只在原轨迹的接近或抬升无法求解时，尝试较低的悬停与抬升高度。独立统计放置成功、碰撞、掉落和挤压损伤。默认轨迹不变。见[实验方法、回放与配对结果](experiments/hover_reachability/README.md)。

## v0.22 SO-101 防滑扰动对照

用相同抓取轨迹和触发状态，对比夹爪有无实时防滑补力。[实验与复现方法](experiments/slip_stress/README.md) · [留出对照](experiments/slip_stress/scores.md)。该版本新增评测，不更换默认策略。

## v0.21 连续抓取与 SO-101 少样本迁移

新实验学习接近偏航、抓取高度、力度设定和滑移补力增益。原 v0.20 入口和权重保留。查看[方法、命令和数据划分](experiments/continuous_transfer/README.md)与[配对结果](experiments/continuous_transfer/scores.md)。不加 --continuous 时，演示仍运行 v0.20。

## v0.20 五机械臂演示

在同一个 3D 窗口里切换五台机械臂。切换会停止当前动作并回到同一种子和物品的初始状态。可点击按钮，也可用以下快捷键。

| 按键 | 操作 |
|---|---|
| 1 / 2 / 3 / 4 / 5 | Panda / PiPER / UR5e / WidowX 250S / SO-101 |
| P | 规则、共享 PPO、独立 PPO、留一迁移 PPO 循环切换，按 G 运行 |
| 左右方向键或 Tab | 切换方块、弹性球、水瓶、鸡蛋、马克杯 |
| G / 空格 / R | 开始或重播 / 暂停与继续 / 重置 |
| N / E | 下一个场景 / 切换模拟定位误差 |
| F / C / V | 跟随物体近看 / 恢复默认视角 / 俯视 |
| 左键拖动 / 右键拖动 / 滚轮 | 旋转 / 平移 / 缩放 |

### 复现一次鸡蛋抓取

在项目根目录运行以下命令，打开 WidowX 250S 的留出场景。窗口中的 WX250S 对应这台机械臂。

```powershell
.\.venv\Scripts\python.exe -m robot_grasp.robots.robot_view --robot wx250s --item egg --seed 4300000
```

1. 按 **E** 切到 Pose error，再按 **G** 运行规则控制。该样本的接触峰值达到 1.0004 N，超过鸡蛋的 0.78 N 损伤阈值。
2. 按一次 **P** 切到 SHARED，保持定位误差开启，再按 **G**。共享策略在同一场景中完成放置，接触峰值为 0.7489 N。

上方的 0.435 N 和 0.500 N 是两次运行的目标夹持力。下方的 Peak 是仿真测得的单指接触峰值。两者受接触过程影响，目标值更高也可能出现更低的峰值。此例来自[测试记录](experiments/transfer/test.json)。

### 五台机械臂的配对结果

每种策略测试 5 台机械臂 × 5 种物品 × 12 个留出场景。各组使用相同的位置和偏航误差。表中的损伤次数包含在失败次数内。

| 窗口策略 | 训练数据 | 成功 | 成功率 | 损伤次数 |
|---|---|---:|---:|---:|
| RULE | 固定夹持力，无需训练 | 267/300 | 89.0% | 25 |
| SHARED | 五台共同训练一个策略 | 274/300 | 91.3% | 18 |
| INDEPENDENT | 每台用自己的数据单独训练 | 270/300 | 90.0% | 20 |
| TRANSFER | 每次只用其余四台训练，直接测试第五台 | 246/300 | 82.0% | 35 |

共享 PPO 比独立 PPO 多成功 4 次，样本规模有限。SO-101 在共享训练时成功 52/60，留一迁移时为 34/60。详见[分机械臂结果](experiments/transfer/scores.md)。

v0.20 的 PPO 在抓取前选择一次夹持力，轨迹由逆运动学与规则控制生成。定位误差为人工模拟。连续触觉控制和 RGB-D 感知有各自的实验入口。SO-101 与 UR5e 使用项目的 Parallel80 夹爪，WidowX 使用加长的仿真指垫，结果仅适用于这些仿真配置。

### 无窗口验证与训练

```powershell
# 检查抓取、训练划分、模型权重和配对记录
.\.venv\Scripts\python.exe -m unittest tests.test_robot_bench tests.test_transfer_ppo
# 用已有权重重新评测四种策略，会覆盖 test.json 和 scores.md
.\.venv\Scripts\python.exe -m robot_grasp.robots.transfer_ppo test --workers 4
# 隐藏窗口验证五台机械臂的共享策略和渲染，需要 OpenGL
.\.venv\Scripts\python.exe -m robot_grasp.robots.robot_view --smoke --item mug --out __pycache__/smoke
```

[完整复现步骤](experiments/transfer/README.md#复现与演示)列出了采集、训练和评测命令。`run.ps1 -Headless` 只运行原版 Panda 方块回归。

## 历史实验

[历史实验操作手册](docs/experiments.md)包含 v0.1 至 v0.19 的训练、评测、演示和复现命令。

| 任务 | 实验与报告 |
|---|---|
| 三机械臂规则基线 | [v0.19 抓取对照](experiments/arms/README.md) |
| 马克杯操作 | [v0.18 柔顺指尖与分阶段 PPO](experiments/compliant/README.md) · [v0.17 杯耳穿入](experiments/threading/README.md) · [v0.16 多方向抓取](experiments/directional/README.md) |
| 日用品识别与采样 | [v0.14–0.15 正式结果](docs/experiments.md#正式训练与部位采样结果) · [日用品与马克杯报告](experiments/household_comparison.html) |
| 材质与损伤风险 | [自适应探索](experiments/legacy/reports/adaptive_comparison.html) · [主动触觉](experiments/legacy/reports/active_comparison.html) · [风险预测](experiments/legacy/reports/risk_comparison.html) |
| 多物体抓取 | [联合 PPO](experiments/legacy/reports/joint_comparison.html) · [几何推抓](experiments/legacy/reports/push_comparison.html) · [多物体分拣](experiments/legacy/reports/clutter_comparison.html) |
| 视觉与触觉 | [RGB-D 抓取](docs/experiments.md#v07-rgb-d-视觉抓取) · [连续触觉反馈](docs/experiments.md#v05-搬运时的连续触觉反馈) · [视觉报告](experiments/legacy/reports/vision_comparison.html) · [触觉报告](experiments/legacy/reports/sensor_comparison.html) |

HTML 报告可下载后在本地浏览器打开。各版本的按键和启动命令见历史实验手册。
