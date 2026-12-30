# alpha.55 · 三档夹力跨表面复验

[预注册协议](PROTOCOL.md) · [冻结清单](frozen.sha256) · [历史重算](history/summary.json) · [开发](dev/summary.json) · [留出](holdout/summary.json) · [分层数据表](tables.md)

原表面三档严格成功 37、67、72/72。0.95 N 比 0.85 N 新增 35 次，无退步或新增风险，在第二批新种子重现刚性件收益。0.90 N 出现新增碰撞、高载和未释放，单指峰值达 28.228 N。摩擦提高到 1.15 后，三档均 72/72，平均双指法向冲量依次为 8.814、9.293、9.774 N·s。高档增加载荷却没有额外成功，保留默认策略。该结论不覆盖低摩擦和柔性材料。

## 方法与边界

12 个独立种子各 6 种配置，72 个视觉初态各用两种物品摩擦系数，指面系数 1.0，桌面系数 1.6。144 组物理初态，每组三档各执行一次，共 432 次留出仿真。开发另有 24 次。相同视觉初态两次独立生成深度并检查编码帧、候选和路径一致。对同一表面校验闭合末状态和轨迹前缀，逐接触核对最终混合系数。原始记录沿用历史容器键 `90g_mu1.0`，实际质量需读运行记录 mass，实际指面摩擦需读 mixed.box_finger，不能按键名推断。

严格成功要求任务成功、无碰撞、单指峰值不超过 10 N。高载不等同于损伤。95% 区间为按种子块重采样 10000 次的计数差。共同成功法向冲量是附加分析，分母为同一表面三档严格成功的交集。末表按 0.85、0.90、0.95 N 顺序列出各配置的严格成功数，每格每档最多 12 次。两种表面使用相同的种子，不相加作为独立证据。

## 复现

在项目根目录执行。重新采集时去掉 --read 及其路径并换用空输出目录。生成表格读取归档并更新本目录的 tables.md。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m unittest tests.test_surface_drive tests.test_rigid_drive
& $py -m robot_grasp.so101.surface_drive --split history --out __pycache__/surface_drive/history
& $py -m robot_grasp.so101.surface_drive --split holdout --read experiments/surface_drive/holdout --out __pycache__/surface_drive/check
& $py -m experiments.surface_drive.report
```
