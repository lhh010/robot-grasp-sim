# v0.62 · 夹持失持与双爪互碰的先后（SO-101，R4a）

沿用 v0.60/v0.61 的双视角光学选路及腕角扩展，既不改变控制器或碰撞评分，也没有重新训练。诊断问题：双爪碰撞是不是导致杯子失持的第一事件？

## 计时与测量

本仿真为 SO-101 五轴臂搭配项目自制并行夹爪；不等于原厂夹具。两侧滑块独立、同指令，开口总和不能揭示左右不对称。记录两个 qpos、相应 DOF 的 qvel、两侧实际法向力及每步指令。接触、杯的手坐标系位置/旋转来自该步求解器数据，积分后的滑块位置不假定与接触几何严格同步。仿真真值只用于事后归因，不进入选路和控制。

在 lift/carry 双侧载荷均 >0.015 N、杯根高于 75 mm 连续 30 步后开始检测；连续 10 步低载荷定义持续失持，既报告第 1 步 onset 也报告第 10 步 confirmation（18 ms 的确认延迟）。分别统计单侧/任一侧低载荷、双侧低载荷，正常 release 不计入。失持确认不是预测；桌面首载荷事件也可能是正常放置，计算阶段和先后，不一概判为掉杯。记录与 controller 同一接触有效条件，slip_count=0 对应 slip_m_s=null，而不是滑移速度为 0。完整定义见 [PROTOCOL.md](PROTOCOL.md)。

## 已发布旧失败的复核

21 条历史场景的既有候选路径、旧评分与 v0.61 事件日志全部逐字段一致，包括原 12 次、后续 6 次新路线的双爪互碰、2 次损伤和 1 次成功。两个固定近左方盒（5720100/5720101）增加观察前后候选和评分完整一致。

18/18 双爪互碰先出现持续双侧失持确认，再首次杯-桌受力，之后才首次双爪受力互碰。确认时刻领先桌面 92–110 ms，领先双爪互碰 602–754 ms；并非把离地正常抓持突然中止误计为放置。最后一个双侧仍有载荷的采样相对获取时，杯中心已移位 13.52–24.65 mm（其中手坐标轴向 +9.07–20.64 mm），相对旋转 1.41–7.24°。这是同一模拟工具的时序证据，不是滑移的因果证明，也不是传感器可用预警时间（真值及已经失持）。

两例损伤必须分开：旧右方盒 5730110 在 place 的失持确认后 86 ms 首次受力触桌，556 ms 后原评分损伤；旧右宽盒同 seed 在 carry 出现单侧载荷 1.789 N（另一侧 0），损伤前没有 10 步双侧低载荷确认或触桌；不能归为同类二次损伤，更不应只提高夹力。

## 新冻结留出集

12 个新初态 × 5 布局，原光学严格放稳 27/60，腕角扩展 46/60（19 救回、0 退步）。左右近方盒分别 0→8、11→11；左右近宽盒 0→6、4→9，无障碍 12→12。31 个新路线中 19 个严格放稳、10 个互碰失败、2 个损伤。完全沿用旧规划器，没有新的控制收益声明。

- 10/10 新互碰再次呈现双侧低载荷确认 → 首次杯-桌受力 → 双爪受力互碰；确认比触桌早 92–102 ms，比互碰早 616–712 ms。46 个严格成功的唯一执行均未发生 10 步任一侧低载荷或互碰（正常 release 除外）。
- 新左宽盒 5740107 在 carry 载荷 0.274/1.873 N 损伤，虽有瞬时低载荷，却未达到持续确认；新右宽盒 5740109 在 place 载荷 0.477/0.934 N 损伤，仍双侧接触，不能归类为先掉杯的互碰。
- 历史 18 条与新 10 条应分别看待；多个布局共用初态且路径可能相同，不将 28 行当作 28 个独立随机样本。确认事件已经是持稳失败，不是可用于提前补偿的预测。相对位置漂移来自仿真真值。

结论：继续追究为何该腕角的杯身接触在搬运中失稳，优先检查接触点沿趾/边缘迁移、手坐标轴向漂移及实时可测载荷差异，比较同初态失败与成功动作。在独立开发集先验证能否在持续失持前得到可用信号，再选单因素干预；不只停臂或卸力并修改成功定义，也不盲目上调夹力。右宽盒损伤另行诊断。

## 复现

Linux Python 3.12.16、MuJoCo 4.1.0、NumPy 2.5.5，EGL。Windows 未实跑。从仓库根目录，PowerShell：

~~~powershell
$env:OPENBLAS_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m robot_grasp.so101.retention_chronology replay --workers 2 --out tmp/v062-replay
.\.venv\Scripts\python.exe -m robot_grasp.so101.retention_chronology dev --workers 6 --out tmp/v062-dev
.\.venv\Scripts\python.exe -m robot_grasp.so101.retention_chronology holdout --workers 6 --out tmp/v062-hold
.\.venv\Scripts\python.exe -m experiments.so101_retention_chronology.archive compare
.\.venv\Scripts\python.exe -m unittest tests.test_retention_chronology tests.test_collision_attribution tests.test_terminal_yaw tests.test_box_geometry_swap
~~~

完整克隆合并后的主线已包含 v0.61 提交。历史回放需要该提交，缺少时先执行下方 fetch。另见[合并后的 Windows 复核](../REPRODUCIBILITY.md)。

~~~powershell
if ((git rev-parse --is-shallow-repository) -eq 'true') { git fetch --unshallow origin main } else { git fetch origin main }
.\.venv\Scripts\python.exe -m experiments.so101_retention_chronology.historical --workers 4 --out tmp/v062-old
~~~

归档按 seed 分块，含原评分/轨迹摘要、独立滑块、事件前环形样本与 100 ms 稀疏样本。可重算摘要，回放用于更密时间采样。不将只减少互碰而未放稳计为成功。

定向 17/17；全量 246/247，唯一失败仍为 `tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs`，同环境未改动 main 的同一单测复现最大绝对差 0.00401751。全部四组归档读回逐行一致，摘要及 comparison.json 重算一致，并无新增回归。未进行 Windows 实际复跑。
