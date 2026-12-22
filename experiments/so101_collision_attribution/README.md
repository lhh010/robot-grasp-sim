# v0.61 · 腕角扩展的碰撞归因（SO-101，R4a）

本轮不增加可执行候选、不改夹力或判分。沿用 v0.60 光学选路和完整仿真执行，仅在每个物理步原有 measure 后收集接触数据。Mujoco 的 raw contact 不一定求解器激活，激活也不保证有力：分别记录原判分谓词的全部几何对、efc_address >= 0、单接触点法向力 > 0.01 N。三个流分别记首事件、阶段和所有同一时刻合格点；同一阶段同一几何对归为一个条目并记持续出现的物理步数、峰值力，不将多个接触点算作多个独立场景。时间为 integration 前后时钟，力来自该步保留的求解器接触；post q 是积分后的关节位置而非构造接触时刻的严格同步位姿。

## 回放和旧失败归因

- 旧近左方盒 5720100（成功）、5720101（碰撞），带观察器与不带观察器的完整候选、轨迹摘要和原始评分完全相同；两条选中路径摘要、原始 extension 记录也与 v0.60 归档逐字段一致。
- 对 v0.60 的 12 条「扩展新路线且旧判分碰撞」全部回放，12/12 与已发布的候选、轨迹摘要及 extension 评分完全一致。12/12 的 raw/active/loaded 首事件均发生同一物理步，均为左爪与右爪（geom 27/29）相碰；11 条在 carry，1 条在 place。其余阶段未发现其他满足旧碰撞谓词的受力几何对。每个首事件 4 个受力点，单点约 0.035–0.088 N，开口已接近零。没有将碰撞改计成功。所有 12 条曾有 body/body 交接记录，但没有完整直立放置；首碰前何时失持尚未记录，不能证明互碰导致掉杯或相反。
- 上述是旧留出集的复查，不是新增独立性能样本。诊断范围是旧判分谓词；未声称所有物理接触都被它覆盖。

## 新留出组

开发组 10 个布局/初态组合：原光学 4/10、扩展 8/10，两个新碰撞均为 carry 双爪互碰。新留出组 12 初态 × 5 布局，合计 60 对：

| 布局 | 原光学严格放稳 | 扩展严格放稳 | 新路线 | 新碰撞 | 新损伤 |
|---|---:|---:|---:|---:|---:|
| 无障碍 | 12/12 | 12/12 | 0 | 0 | 0 |
| 左近方盒 | 0/12 | 10/12 | 12 | 2 | 0 |
| 右近方盒 | 11/12 | 11/12 | 0 | 0 | 0 |
| 左近宽盒 | 0/12 | 9/12 | 12 | 3 | 0 |
| 右近宽盒 | 1/12 | 7/12 | 8 | 1 | 1 |
| 合计 | 24/60 | 49/60 | 32 | 6 | 1 |

同初态增加 25 个严格成功、0 个退步；差值 +41.67 个百分点，按种子块 10,000 次重抽样描述区间 [28.33, 51.67] 个百分点。该区间只反映这 12 个模拟初态的采样不确定性。32 个新选择中 25 个严格放稳、6 个碰撞、1 个损伤；另外右方盒仍有原路线的 1 个放置损伤。新 6 条碰撞均为 carry 受力双爪互碰，原 generic 标记不是无力接触误报；6 条均有 body/body 交接记录。没有观测到邻盒或提前碰杯标记。新右宽盒损伤在 carry，右爪载荷 1.789 N、左爪 0 N；不能把它计作双爪互碰。与 v0.60 是复现收益方向的新不同初态，不是 v0.61 控制改进。未经真机验证；不要默认启用。


## 复现

Linux 本次 Python 3.12.16、MuJoCo 4.1.0、NumPy 2.5.5、EGL 无窗口。Windows 未实跑。使用原仓库 requirements.txt 和 actors.npz，从根目录运行。Windows PowerShell 可用（输出不要覆盖归档）：

~~~powershell
$env:OPENBLAS_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m robot_grasp.so101.collision_attribution replay --workers 2 --out tmp/v061-replay
.\.venv\Scripts\python.exe -m robot_grasp.so101.collision_attribution dev --workers 6 --out tmp/v061-dev
.\.venv\Scripts\python.exe -m robot_grasp.so101.collision_attribution holdout --workers 6 --out tmp/v061-holdout
.\.venv\Scripts\python.exe -m experiments.so101_collision_attribution.archive holdout
.\.venv\Scripts\python.exe -m experiments.so101_collision_attribution.compare
.\.venv\Scripts\python.exe -m unittest tests.test_collision_attribution tests.test_terminal_yaw tests.test_box_geometry_swap
~~~

旧失败完整回放需要本地能引用 v0.60 commit：

~~~powershell
if ((git rev-parse --is-shallow-repository) -eq 'true') { git fetch --unshallow origin main } else { git fetch origin main }
.\.venv\Scripts\python.exe -m experiments.so101_collision_attribution.historical_flags --workers 4 --out tmp/v061-old-flags
~~~

对照 [PROTOCOL.md](PROTOCOL.md)、replay_compare.json、按种子分块压缩的逐场景记录、各组 summary 和 paired_history.json。没有引入新权重或策略切换。后续先验证互碰前真实双侧载荷丧失与杯姿变化，区分先脱夹还是爪闭合造成失持；再用同样轨迹单变量测试小幅力/接触部位修正，保留不介入对照及失败分母。不能仅通过抑制互碰或更改判分宣布抓取成功。

测试：定向 13/13；Linux 全量 242/243。唯一失败 `tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs` 在同环境原始 main f17d0ce 单测复现，最大绝对差均为 0.00401751，55/120 不匹配；无新增回归。3 组归档重新汇总及 paired_history.json 重算一致。原 main 的 Windows 结果参见 [REPRODUCIBILITY.md](../REPRODUCIBILITY.md)，本实验不可视为 Windows 复现。
