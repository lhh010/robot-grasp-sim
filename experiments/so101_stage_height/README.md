# v0.55 · 分阶段降低 SO-101 悬停／抬升高度

[冻结协议](PROTOCOL.md) · [普通场景](ordinary.json.gz) · [规划压力场景](edge.json.gz) · [压力筛选记录](edge_manifest.json.gz) · [旧例诊断](diagnostic.json.gz)

基于主线 22a08aa，只做仿真。固定 v0.20 规则和杯的 0.46 N 夹力下限（非杯走原迁移策略），比较 159 mm 原规划、两处都降、只降原先首个失败阶段对应航点。原路可行时完全复用其关节轨迹；只有原 approach 或 lift 逆解失败才按 149、139、129 mm 试候选。所有方案都先完成全轨迹逆解，再重置物理开始执行，未用结果挑路。没有改放置、速度时序、载荷、搬运终点或限位。仅改一个航点仍会改变相邻阶段的路径。原逆解下第 4 关节离上限的余量是诊断线索，不是工作空间不可达的数学证明。

普通组 12 个初态 × 五物品，外加 12 个新杯初态；压力组从观测几何角落内预筛了 166 个新初态，发现 41 个 approach、10 个 lift 规划失败，固定挑首 8＋8 做物理。分开计数，压力组是条件化样本，不能当成随机场景成功率。本轮保持 stock 几何碰撞和过载早停，杯还需通过 v0.27 直立支撑门；另记 carry 杯体几何触桌和法向力超过 0.05 N 的触桌。录入统计的都是仿真接触，不涉及实机。两种方案同初态、同控制器、同关节轨迹时共享执行记录，不视为更多独立样本。

## 复现
Linux Python 3.12.16、MuJoCo 4.1.0、NumPy 2.5.5。仓库根目录 PowerShell：

~~~powershell
.\.venv\Scripts\python.exe -m robot_grasp.so101.stage_height ordinary --read experiments/so101_stage_height/ordinary.json.gz --out stage55_check
.\.venv\Scripts\python.exe -m robot_grasp.so101.stage_height edge --edge experiments/so101_stage_height/edge_manifest.json.gz --read experiments/so101_stage_height/edge.json.gz --out stage55_edge_check
.\.venv\Scripts\python.exe -m robot_grasp.so101.stage_height diagnostic --out stage55_old --workers 2
.\.venv\Scripts\python.exe -m robot_grasp.so101.stage_height dev --out stage55_dev --workers 4
.\.venv\Scripts\python.exe -m robot_grasp.so101.stage_height screen --out stage55_screen --workers 4
.\.venv\Scripts\python.exe -m robot_grasp.so101.stage_height ordinary --out stage55_ordinary --workers 4
.\.venv\Scripts\python.exe -m robot_grasp.so101.stage_height edge --edge stage55_screen/manifest.json --out stage55_edge --workers 4
.\.venv\Scripts\python.exe -m unittest -v tests.test_stage_height
.\.venv\Scripts\python.exe -m unittest -v
~~~

预检耗时为该次 Linux 运行真实 wall time（各方法按其所需候选累加，受机器和并发影响），模拟耗时使用物理时间。重读已存记录重新汇总应逐字节一致；重新仿真不要求 wall time 相同，跨平台比较应检查首阶段与接触事件是否一致。

## 结果

| 组／控制 | 方案 | 干净放置 | IK 失败 | 碰撞 | 搬运承力触桌 | 损伤 |
|---|---|---:|---:|---:|---:|---:|
| 普通 72 场／固定规则 | 三方案各自 | 68 | 0 | 1 | 1 | 3 |
| 普通 72 场／迁移策略（仅杯有下限） | 三方案各自 | 72 | 0 | 0 | 0 | 0 |
| 压力 16 杯／0.46 N 下限 | 原方案 | 0 | 16 | 0 | 0 | 0 |
| 同上 | 仅降首失败点 | 8 | 8 | 0 | 0 | 0 |
| 同上 | 两处降至 149 mm | 16 | 0 | 0 | 0 | 0 |
| 相同 16 杯／固定规则 | 原方案 | 0 | 16 | 0 | 0 | 0 |
| 同上 | 仅降首失败点 | 0 | 16 | 0 | 0 | 0 |
| 同上 | 两处降至 149 mm | 11 | 0 | 1 | 1 | 5 |

普通组的 144 个「场景 × 控制器」组合均未触发回退，所有轨迹哈希完全一致；杯单列是固定规则 21/24、下限 24/24。未观察到常规集收益，不能用压力集替代常规集。压力组选择标准是下限的名义失败，所以其原方案为 0/16 是挑选定义，不是整体成功率。下限首失败为抬升的 8 例，只降抬升至 149 mm 足够；首失败为悬停的另 8 例，只降悬停后都卡在抬升，直到最低一档也没解决。固定规则在这 16 个同场对照全部先卡悬停，单处方案随后全卡抬升。16 个下限压力例的名义失败与筛选记录逐条一致：末次迭代第 4 关节均在内缩上限（约 1.655 rad），报错目标高度均为 159 mm。此处「触桌」和「碰撞」是分开的事件，不合加。压力集固定规则两处降低后的 1 次碰撞发生在 5677345：先有搬运承力触桌（5.672 s），随后放置双爪互碰（6.466 s），最后释放阶段发生损伤；其余 4 个损伤出现在放置阶段，未记录搬运触桌。

两个旧杯用于复核阶段，不计入上述结果。0.46 N 的 5660103 只降抬升后干净完成；5660110 需要两处降才通过 IK，但在搬运先承力触桌（5.032 s），后双爪互碰（5.732 s），仍不成功。两个固定规则旧例只降悬停均暴露抬升失败，两处降低都成功。开发例 5671003 的两套控制器在双降后也都是搬运先触桌、后双爪互碰，仍失败。新压力集中的 16/16 不足以支持启动默认回退。

同机条件下，压力组下限预检耗时中位数：原 12.7 ms，两处 41.8 ms，单处 68.7 ms；单处仍无解的场景会走完三个候选。轨迹完整成功的名义模拟时长仍为 8.810 s；IK 失败未开始物理，不能把此类 0 s 当速度优势。汇总存有各物品的种子配对放置差而非把五个物品当独立重复。

暂不改默认，保留分阶段诊断和两处方案供复验；可达性好转不等于抖落和碰撞已经解决。按路线图下一项 R3b 优先测失持前可观测信号，而不是只在掉杯后介入。四份原始记录均重算出逐字节相同的汇总；定向 6/6。

全量 213/214。唯一失败是主线已有的 `test_saved_policy_and_pairs`（最大绝对差 0.00401751），同环境在原始 22a08aa 独立工作树复现。
