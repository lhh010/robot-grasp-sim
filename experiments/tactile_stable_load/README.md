# alpha.62 · 抬升稳定承重与时效限（未准入）

> 合并复核勘误：alpha.58–62 共用的固定档控制在闭合前 180 步爬升至 0.60 N，抬升首步切到 0.95 N。部分冻结协议把内部过渡赋值 0.85 N 写成实际闭合力，原文保留。可从项目根目录执行 `python -m experiments.ordered_tactile.check_drive` 逐步验证双指驱动。


[预注册协议](PROTOCOL.md) · [审计](audit.json) · [冻结选择](selection.json) · [烟测](smoke.json) · [逐初态原始包](dev/) · [完整影子评分压缩档](dev_summary.json.xz)

**结论：原 1.5 s 参考时效会使较晚判定直接弃权；显式扩展时效并按稳定时窗聚合，可使高噪流的轻物覆盖从同窗半 IQR 的 0/24 增至 6/24，但不足以准入，漂移流主候选仍为 0/24。固定 0.95 N 不变。**

本轮 Linux CPU、Python 3.12、MuJoCo 4.1.0、NumPy 2.5.5。48 个全新开发初态（4 个种子 × 3 种新几何 × 两质量 × 两表面）全准入、全严格抓放并释放成功，零碰撞、超载、报警和停止；24 组跨表面配对感知、抓取候选和路径哈希一致。单独烟测同时执行观测和控制，各一次，完整结果逐字段相同；不计开发样本。没有估计降档付诸执行后的结果。云电脑中断后用相同协议重跑，只计本存档的独立初态，不将重跑计作新场景。

## 稳定时窗是否提高轻物筛选？

下表每格为 **轻物被筛出数 / 重物误筛为轻 / 弃权数**（轻、重各24件；弃权分母48）。所有阈值固定145 g；只有 +1000 ms 三块统计为预注册主候选，其余均为诊断。

| 时刻 / 方法 | 主流 | 双倍噪声压力 | 线性漂移 | 理想无噪无丢包 |
|---|---:|---:|---:|---:|
| +400 ms 未校准300 ms | 16/0/0 | 17/1/4 | 10/4/0 | 24/0/0 |
| +400 ms 原校准300 ms | 13/0/0 | 10/0/4 | 4/0/4 | 24/0/0 |
| +600 ms 稳定三块 | 3/0/8 | 8/0/8 | 2/0/12 | 23/0/0 |
| +800 ms 稳定三块 | 5/0/8 | 8/0/8 | 0/0/8 | 24/0/0 |
| +1000 ms 未校准300 ms | 8/1/4 | 6/0/0 | 2/2/0 | 2/0/0 |
| +1000 ms 原1.5 s时效校准 | 0/0/48 | 0/0/48 | 0/0/48 | 0/0/48 |
| +1000 ms 新时效300 ms | 5/0/4 | 0/0/0 | 2/0/4 | 2/0/0 |
| +1000 ms 同稳定包半IQR | 3/0/8 | 0/0/4 | 0/0/8 | 2/0/0 |
| **+1000 ms 稳定三块（主候选）** | **9/0/8** | **6/0/4** | **0/0/8** | **21/0/0** |

三条实际噪声流重判轻均为0，但轻覆盖均未达到预注册 12/24、12/24、6/24 的门槛。晚污染与晚缺包两路各48/48参考拒绝；早污染仍能获得合法晚参考，+1000 ms 主候选筛出3轻、0重，弃权12。**gate=[]，240个独立留出初态未执行**，CLI 拒绝创建留出目录。本轮无训练权重，固定物理估计，不改控制器或默认策略。

## 时钟与弃权归因

实际闭合后抬升 1150 ms，11,088 个源样本中抬升 2,736 个，最后抬升源包位于 +1132 ms。烟测：lower=1325、close=1735、lift=2310（2 ms/步）；较晚参考末源包在 +1000 ms 决策时年龄约1828 ms。开发压力流 +800/+1000 ms 时原1.5 s限均使48/48直接弃权；新上限2100 ms、参考中位年龄2700 ms 经预先冻结，主流和压力流48/48参考均有效，漂移流44/48有效。漂移4次被参考可见载荷拒绝，不混入过期原因。
- 主流：8 次稳定分块包不足、31 次有分数但不判轻；压力：4 次不足、38 次分数过高；漂移：4 次可见载荷、4 次分块不足、40 次分数过高。所有晚污染/晚缺包失败属于参考，不归为分类失误。
- +1000 ms 主、压力、漂移的稳定包数中位数为18、19、19。三块不确定性代理中位数为9.33、10.02、11.08 g，参考余量2.44、4.58、4.94 g；仍超过轻物135 g到145 g阈值的10 g名义裕量。理想信道的块间代理也有5.70 g，说明抬升动态仍有影响。块间估计仅为启发式，不能宣称是校准概率或真实置信上界。
- 主候选在实际 lift 控制边界之前只有150 ms；最近稳定包相对决策的额外到达裕量中位数主流28 ms、压力8 ms、漂移18 ms（不含先前传输延迟）。在该时刻观察到信号并不证明后续降档能及时、可靠执行。

## 复现和限制

从仓库根执行，归档仅回放，不重跑物理。原始文件按种子独立 XZ，完整评分压缩在根目录以免混入原始包 glob。

```bash
python experiments/tactile_stable_load/verify_archive.py
sha256sum -c experiments/tactile_stable_load/frozen.sha256
python -m unittest -v tests.test_tactile_stable_load tests.test_tactile_timing tests.test_tactile_drive
```

重新运行物理时请指定新输出目录（不覆盖归档）：
```bash
python -m robot_grasp.so101.tactile_stable_load smoke --root /tmp/stable-new
python -m robot_grasp.so101.tactile_stable_load collect --split dev --workers 4 --root /tmp/stable-new
python -m robot_grasp.so101.tactile_stable_load compact --split dev --root /tmp/stable-new
python -m robot_grasp.so101.tactile_stable_load freeze --root /tmp/stable-new
python -m robot_grasp.so101.tactile_stable_load verify --root /tmp/stable-new
```

理想流仍保留传输延迟，消除注入噪声/丢包；腕部速度以模拟求解位置的因果差分获取，未建模实际位置编码器误差。触觉为模拟接触力，不是真机传感器；有限质量和几何分布、信道噪声、零偏与动态不构成硬安全界。下一轮不继续用开发集微调时间窗、阈值或扩大年龄限，改检验独立信息源（例如模拟关节驱动负载与基于已知机械臂运动学/动力学的残差），先验证可观测性、对照同前缀物理轨迹，再冻结留出门槛。

## 回归验证

新增10项单元测试，与触觉时机及闭合选档合计18/18定向通过。[全量](tests/full.log)共721项，720通过；唯一失败为同一 main 基线已有的 `tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs`（55/120差异，最大绝对误差0.00401751）。脱敏后失败块与 [alpha.58 主线回归](https://github.com/lhh010/robot-grasp-sim/blob/v10-alpha58-ordered-tactile/experiments/ordered_tactile/tests/base.log) 完全相同（1647字符），没有新增回归，不称全量绿色。留出拒绝日志见 [holdout_denied.log](tests/holdout_denied.log)。

提交前仅删除协议与源码 EOF 的额外空行，源码和协议内容未变；原始预注册哈希（规范化前）如下：

```
e1a152a9837e9baf09933ff0af532ea8fc2fc34bf0c5aa4139217fc073e95417  robot_grasp/so101/tactile_stable_load.py
5a81ae265e84e2d2c10b52ca20d30c5ac89b313ccae644854c92dc36f98a4e71  experiments/tactile_stable_load/PROTOCOL.md
```
