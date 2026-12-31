# v1.0-alpha.61 · 闭爪前较晚零偏与有限漂移（独立开发）

> Windows 重算参见[跨平台说明](../REPRODUCIBILITY.md)，执行 `python -m experiments.tactile_late_zero.portable`。

> 合并复核勘误：alpha.58–62 共用的固定档控制在闭合前 180 步爬升至 0.60 N，抬升首步切到 0.95 N。部分冻结协议把内部过渡赋值 0.85 N 写成实际闭合力，原文保留。可从项目根目录执行 `python -m experiments.ordered_tactile.check_drive` 逐步验证双指驱动。


**未过准入闸门。** 跟进独立 [alpha.60](https://github.com/lhh010/robot-grasp-sim/tree/v10-alpha60-tactile-zero/experiments/tactile_zero)：用更晚且较长的开爪测量替代最初 400 ms 参考，试验保守直接承重估计。固定夹持力下重新实际运行 48 个开发初态，全部严格成功、零碰撞、零高载（>10 N）、全部释放。更新的参考提高了包数量，缩短参考年龄，并消除漂移流两个重判轻，但高噪下仍覆盖不足。不改默认控制、不实际降档、不连接真机。

## 协议与实际数据

四个新种子 × 三个新几何 × 135/155 g × 原始/1.10 摩擦因子，48 实际仿真，24 对两表面视觉及路径完全一致。另有一对完整原控制/新观测器仿真（2 个额外执行），逐字段一致。新独立留出预定义 12×5×2×2=240，未过开发准入，实际留出 **0**。直接物理分数无可拟合模型，不需要新训练集；不重复前轮模型训练或使用旧档作新仿真。

采集所有真实 pad 接触的有符号垂直分量，不筛选物体/桌面 ID；腕部运动学和同一 solve 时钟，无物体质量、位置、桌面支撑或未来观测作为输入。固定原 0.60 N 闭合、0.95 N 抬升后及原保护。

- 原始：不减触觉零偏。
- 早期参考：复用 alpha.60 首 400 ms 规则。
- 较晚参考：开爪下降最后 1 s 的实际已到达包，至少16个，有长度、新鲜度、相位和载荷门控；无效时拒绝。
- 有限漂移：首 800 ms 开爪接近与较晚参考的每侧零偏变化，斜率限幅 ±0.03 N/s，向实际决策包的源时钟外推；两个参考都必须有效。

四种方案共享同样的决策包窗口（300 ms）。中位表观质量与上界分数均采用预设 145 g 阈值。上界 = 中位数 + 半 IQR + 参考重复性余量，漂移的误差外推余量根据两参考 SE 传播，均为启发式而非严格置信区间。合成传感流：主流、双倍压力、带线性偏置漂移压力、早期可见污染、较晚可见污染、较晚参考全缺。后两者必须拒绝，污染是传感注入而非实际碰撞。详细参数与冻结条件见 [预注册协议](PROTOCOL.md)。

## 开发 +400 ms：上界分数

每格为「正确推荐轻物数 / 重物误判为轻物数」，各质量24个，缺测计入全体分母且回退高档。

| 流 | 原始 | 早期 | 较晚 | 斜率外推 |
|---|---:|---:|---:|---:|
| 主流 | 14/0 | 8/0 | 14/0 | 7/0 |
| 压力 | 8/0 | 4/0 | 2/0 | 0/0 |
| 漂移 | 14/2 | 10/2 | 6/0 | 4/0 |
| 早期污染 | 8/0 | 0/0 | 6/0 | 0/0 |
| 较晚污染 | 14/0 | 2/0 | 0/0 | 0/0 |
| 较晚全缺 | 14/2 | 6/0 | 0/0 | 0/0 |

主候选较晚和外推均达到三种常规/压力流零重判轻；较晚参考在漂移流去掉2个重判轻（原始和早期均2个），但较晚高噪覆盖仅2/24，小于预设12/24；外推高噪为0，主流7/24与漂移4/24也低于门槛。较晚污染48/48、较晚全缺48/48被拒，早期污染时较晚参考40/48有效，实际6个轻物获得保守推荐、无重判轻；不证明隐蔽污染可检测。两种候选均不准入，不能事后改用中位分数或时间筛选。

中位分数是诊断：+400 ms 高噪原始18/2、早期14/2、较晚18/1、外推16/0。较晚上界与简单中位之间的覆盖损失很大；这不是改阈值的理由，因为这些是开发数据。+200 ms 更早更不稳定（例如主流四种上界均12/6），不选为执行时刻。

## 新证据与下一步

高噪早期参考32/48有效，较晚44/48，有效样本数中位13→30，最近源包年龄3488→1228 ms，参考 SE 中位0.0370→0.0240 N（余量约7.55→4.89 g）。主流样本中位11.5→34.5，年龄3488→1238 ms，SE 0.01665→0.01196 N。漂移流有效44→48。较晚参考更充足/更新，但没有解决高噪安全覆盖。外推高噪余量中位10.48 g，已超过135与145g之间的差，单纯增加斜率修正并不划算。逐场景结果、参考统计、配对新增/移除与重判轻反例见 dev/summary.json 和 audit.json。

事后不作为模型输入的源统计：48 个新初态共3840个接近、2544个下降源样本六个 pad 分量均为零；不能强制其他场景也如此。当前较晚参考协议已覆盖接近闭爪的最后1s，继续缩短参考或调低余量未必解决问题。下一轮优先观察原有抬升阶段更晚的因果稳定承重窗口（如 +600/+800/+1000 ms；需新采集，不能从本轮截止+400 ms的轨迹重构），用实际腕部加速度/速度与包时间筛选稳定证据，较长窗口对照300ms，并保持压力、漂移及参考污染回退。同样固定145g规则和新的种子/几何，评估得到可靠证据时还剩余多少高档保持时间；预先冻结开发准入，再决定独立留出。固定高档物理结果不是中途降低夹力后的结果。

## 复现

项目根目录运行，Linux/MuJoCo 4.1.0/numpy 2.5.5/EGL。输出临时目录，避免覆盖归档。

```bash
python -m unittest tests.test_tactile_late_zero tests.test_rigid_drive tests.test_surface_drive tests.test_tactile_timing
python -m robot_grasp.so101.tactile_late_zero verify
python -m experiments.tactile_late_zero.audit
sha256sum -c experiments/tactile_late_zero/frozen.sha256
ROOT=__pycache__/tactile_late_zero
python -m robot_grasp.so101.tactile_late_zero smoke --root "$ROOT"
python -m robot_grasp.so101.tactile_late_zero collect --split dev --root "$ROOT"
python -m robot_grasp.so101.tactile_late_zero compact --split dev --root "$ROOT"
python -m robot_grasp.so101.tactile_late_zero freeze --root "$ROOT"
python -m robot_grasp.so101.tactile_late_zero verify --root "$ROOT"
python -m experiments.tactile_late_zero.audit --write --root "$ROOT"
```

按种子压缩保留原始轨迹，可精确重建摘要、固定 selection 及统计。holdout 入口已核验 gate=[] 时拒绝，不执行留出。

## 回归

新增8项，定向20/20通过。同主线 SHA 5d7bdfc 的 [alpha.58 基线](https://github.com/lhh010/robot-grasp-sim/blob/v10-alpha58-ordered-tactile/experiments/ordered_tactile/tests/base.log) 711项、710通过；本轮完整719项、718通过。唯一失败仍为 `tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs`，失败详情逐字匹配（55/120，最大绝对差0.00401751）。未修改旧测试/容差；无新增失败，但不宣称全绿。见 [完整](tests/full.log) 与 [定向](tests/focused.log) 日志。
