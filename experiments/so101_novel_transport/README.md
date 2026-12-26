# v0.83 · 传感传输压力下的实际脱夹退出

[冻结协议](PROTOCOL.md) · [开发结果](dev/summary.json) · [独立留出](holdout/summary.json)

对照从主线 7a94397 开始，仅依赖 v0.82 停臂+渐进开爪及 v0.80 的动作接口（原始代码来源见协议）。没有训练、调整动作、选择留出结果或默认切换。每个初态实际执行 4 条物理轨迹，共 304 条：开发 16×4、留出 60×4；全部成功抬起。夹持名义努力量 0.46 N、高度下限 12 mm，目标放置高度仍与抓取高度耦合。50 Hz，2 ms 物理步长；固定传输延迟不含 2 ms 的采样可用时间。

| 留出（每列 60） | 40 ms 无丢包影子 | 40 ms 实际退出 | 80 ms + 相位偏移 + 连续丢包影子 | 80 ms + 相位偏移 + 连续丢包实际退出 |
|---|---:|---:|---:|---:|
| 严格成功 | 42 | 42 | 42 | 42 |
| 碰撞/双爪互碰 | 18 | 0 | 18 | 0 |
| 真正释放 | 56 | 60 | 56 | 60 |
| 单侧总法向峰值 >2 N | 4 | 0 | 4 | 0 |
| 最大单侧总法向峰值 (N) | 26.5163 | 0.8330 | 26.5163 | 0.8330 |
| 报警 / 退出 | 18 / 0 | 18 / 18 | 18 / 0 | 18 / 18 |
| 失持后触桌 | 18 | 18 | 18 | 18 |

两种传输的影子物理结果与轨迹严格相同；实际介入和同传输影子的报警元数据、历史状态哈希及截至报警的已计划交付包一致；42 个无报警成功初态的全记录相同（分别对应各传输）。18 个原失败场景仍然失败，退出后的名义放置 46/60 不能替代 42/60 严格成功。固定压力丢 4,440/26,400 个采样（16.82%，每 12 个采样丢连续两个），相位偏移 10 ms。40 ms 的 18/18 报警均先于原触桌 52–96 ms、先于原互碰 344–468 ms；80 ms 压力下仅 10/18 在触桌前（10–54 ms），另外 8/18 晚于原触桌 6–28 ms，但全部还在原互碰前 248–418 ms。实际执行仍消除 18 次二次碰撞；不是防止物体滑落、提前预测、恢复抓取或证明硬件安全。42 个原严格成功没有误中止。

留出各身份严格成功为 0、7、11、12、12（各 12 个）；原互碰为 12、5、1、0、0，退出两组均为零。几何三个维度均变化，不可把结果解释为仅宽度的因果关系。每一组种子块和逐场景时序见 summary.json；不同身份复用同一组种子，非 60 个独立随机种子。开发组严格成功 8/16 不变，碰撞 8→0、释放 12→16、峰值 16.998→0.615 N；压力组 5/8 在触桌前，3/8 在触桌后互碰前。

## 复现

仓库根，Python 3.12、MuJoCo 4.1.0、EGL（Linux）、NumPy 2.5.5。用新目录复跑：
```bash
python -m robot_grasp.so101.novel_transport --split dev --out /tmp/transport-dev
python -m robot_grasp.so101.novel_transport --split holdout --out /tmp/transport-holdout
python -m robot_grasp.so101.novel_transport --split dev --read experiments/so101_novel_transport/dev --out /tmp/transport-dev-summary
python -m robot_grasp.so101.novel_transport --split holdout --read experiments/so101_novel_transport/holdout --out /tmp/transport-holdout-summary
python -m unittest -v tests.test_novel_exit tests.test_novel_transport
python -m unittest -v
```

留出每身份的 12 条记录按原顺序拆成 3 个每 4 条的 gzip 文件，仅为归档分片；拆分后逐条 JSON 等同原始记录，汇总逐字节复算一致。每个场景保留输入、物理结果、事件、传感采样、packet ledger（列见源码 PACKET_COLUMNS；sample/delivery/phase/drop，丢包数值仅供离线审计，控制器不读取；pending 表示窗口结束前未交付），以及真实介入指令前后。名义传输对旧 v0.82 holdout_0/5930100 两种实际运行与原归档经 JSON 规范化后完全相同，见 [parity](nominal-parity.log)。合并此分支不启用新控制器。

## 下一步

退出处理在此组合压力下复现了减轻二次接触的收益，但没有改善抓取本身。回到 R5 学习动作的主要瓶颈：解耦抓取 TCP 高度和放置/释放高度，固定另一项进行配对，以新开发场景验证是否减少窄低物品的失持；冻结后再独立留出。之后安排 Panda/SO-101 一致接口、真实接触几何校准和跨臂动作迁移。仍非真实设备验证。

验证：定向 10/10，[全量 340/341](full-tests.log)，耗时 416.011 s；唯一失败为已存在的 saved-policy 数值差异（55/120，最大绝对差 0.00401751），在同环境[未改主线复现](pristine-test.log)。未发现新增测试失败。开发与留出汇总分别重新读取全部原始记录，完全一致。
