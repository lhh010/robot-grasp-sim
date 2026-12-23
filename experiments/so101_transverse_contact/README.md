# v0.65 · 横向接触迁移：开发集否决
本轮回答一个问题：保持原腕角和名义夹力，沿手坐标 X 轴（夹爪接触盒宽度方向）微调抓取点，能否真的改变有载接触部位而不是仅仅移动杯子？与 v0.40 为避障而平移 3/5/7 mm 不同，固定已选光学路线，仅对原路线拒绝后选中的扩展路线增加 ±2 mm 局部偏移。沿用 v0.64 光学与桌面预检，保持原路径其它阶段；抬升时斜向返回原搬运起点，因此不能仅将结果归因于接触点。闭合轴 Y 不变。全部为 SO-101 的项目模拟平行夹爪、已知马克杯，不是厂商真机或未知物体泛化。未重新训练，默认策略不变。

## 冻结开发集：4 独立种子 × 5 布局（20 场景）
| 方案 | 严格放置 | 互碰/碰撞 | 损伤 | 执行新候选 | 原严格成功退步 |
|---|---:|---:|---:|---:|---:|
| 原光学路线 | 6/20 | 0 | 0 | — | — |
| 原腕角扩展 | 11/20 | 4 | 1 | — | — |
| 局部 X -2 mm，拒绝回退 | 13/20 | 3 | 0 | 10 | 0 |
| 局部 X +2 mm，拒绝回退 | 11/20 | 4 | 1 | 3 | 0 |

全部分母保留拒绝和不可达。原腕角扩展有 17 次执行，10 条属于新增路线；-2 mm 通过全部 10 条预检，+2 mm 有 7 条因至少一项光学间距门限失败（terminal / box-open / later-box），未执行。-2 mm 救回 2 条原互碰，但一条原损伤（5771000 左方盒）改为携带阶段失持、落桌和双爪互碰。原损伤时右载荷 0.870 N、左侧 0；新路线确认两侧低载荷 tick 2583，落桌 2636，双爪有载互碰 2915（相差约 106/664 ms），首个接触法向力约 .060 N/点。并非新增邻盒碰撞，亦非放置成功。该路线静态 terminal/open box/cup/later box/desk 均超过 1 mm，故静态预检不能替代实际接触评分。

## 真值接触测量
使用 [MuJoCo contact 类型](https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html#mjcontact) 的接触中点和 geom[0]→geom[1] 法向，统一转换为 jaw→cup 的手坐标方向。仅 solver-active 且单点 normal >0.01 N，记录每点实际几何 ID、局部 X/Z、中点距横向边缘及法向。每帧按载荷加权，分别统计稳定持稳后及搬运入口的前 10 个 10 ms 样本，有效帧不足 5 不计。不是可直接由真机测得的表面接触斑点；两窗口可能相邻/重叠，未作为控制输入。

- -2 mm：10/10 实际执行对的右接触局部 X 在两个窗口均按预期增加 ≥0.5 mm；中位增加 **2.328 / 2.406 mm**（范围 2.266–2.552 / 1.731–2.736 mm）。局部 Z 中位仅 +0.007 / -0.011 mm。右横向间距变化中位 -2.328 / +2.323 mm，不能将取得接触的边距等同于进入搬运时边距。
- +2 mm：仅 3/10 可执行；三对均按预期移动，右 X 中位 -2.252 / -2.136 mm。右横向间距中位 -1.009 / -2.136 mm。
- 两条历史左方盒精确回放、零偏移轨迹及未干预的原始评分/时序与 v0.62 归档完全一致；-2 mm 历史回放 1→2，+2 mm 均预检拒绝。这两个旧例**不作为开发选择证据**。

开发准入规则已提前冻结：至少 4 个执行对、≥75% 两窗口实际右 X 改变、无原成功退步、无任一新增碰撞/损伤/邻盒/早接触。-2 mm 因 **1 条新增双爪互碰** 被否决；+2 mm 执行数仅 3，亦不合格。候选均不进入留出集，预留 5770100..5770111 未跑。开发 13/20 不是留出性能，不能视为已验证提高。下一步保持抓取接触不变，分离抬升过程横向返回的时序效应；只在新的开发场景做光学预检和严格安全配对，不能在这 20 场景回选策略。如仍无安全候选，转向 R4b 受控视觉/触觉缺测验证。

## 复现
从仓库根目录运行；Python 3.12 / MuJoCo 4.1.0 / NumPy 2.5.5，Linux EGL，OPENBLAS_NUM_THREADS=1。
~~~bash
python -m robot_grasp.so101.transverse_contact replay --out scratch/replay
python -m robot_grasp.so101.transverse_contact dev --out scratch/dev
python -m experiments.so101_transverse_contact.archive replay
python -m experiments.so101_transverse_contact.archive dev
python -m unittest tests.test_transverse_contact tests.test_pick_height tests.test_preloss_footprint
python -m unittest
~~~
每个 seed 的 JSON gzip、开发汇总及重算脚本随附。复跑 archive 带 --src scratch/dev 可生成对应归档，默认只核对现有归档。禁止以此开发结果调整后再用同一初态当作留出证据。协议见 [PROTOCOL.md](PROTOCOL.md)。

12 项定向测试全部通过；全量 258/259（369.502 s），唯一未通过为历史 `tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs`，同环境未改动的 main 03e25a5 单测复现同一最大差值 0.00401751（55/120），并非本分支新增回归。未在 Windows 或硬件上验证。归档可独立重算，未运行预留留出集。
