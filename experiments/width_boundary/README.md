# alpha.37 · 深度候选宽度边界

本轮只复现 SO-101 的感知阶段。每个初态各存一份无损深度序列，不进入 IK 或动作执行。下列准入仅代表感知通过，不能据此推断抓取成功率。

[协议](PROTOCOL.md) · [冻结清单](frozen.sha256) · [开发集](dev/summary.json) · [独立留出](holdout/summary.json)

## 宽度分解

每个候选轴的请求开度为投影跨度加双像素补偿再加 4 mm 预留量，最大开度为 64 mm，等号允许。余量取两轴中较大的值。若原始跨度加预留量已有一轴通过，而补偿后均超限，归类为补偿改变判定。只做算术分析，全程使用原始准入门槛。

## 192 个独立初态，396 帧深度

每个形状与宽度有 12 个种子和两种质量。每格依次为通过、补偿改变判定、原始跨度加预留量已超限。

| 宽度 | 方盒 | 圆柱 |
|---|---|---|
| 58 mm | 22 / 0 / 2 | 24 / 0 / 0 |
| 59 mm | 20 / 2 / 2 | 24 / 0 / 0 |
| 60 mm | 0 / 20 / 4 | 0 / 24 / 0 |
| 61 mm | 0 / 0 / 24 | 0 / 0 / 24 |

59→60 mm 准入数差，方盒 −20，种子块重采样 95% 区间 [−24, −14]，圆柱 −24，区间 [−24, −24]。配对初态未见宽度增大后从拒绝转为放行。60 mm 圆柱最接近上限的一轴仍超出 0.0347 mm。绝不能据此认定减小预留量后就能安全抓取。

58、59 mm 拒绝全是方盒。种子 8870109 在两种宽度均被拒，8870102 仅在 59 mm 被拒，两种质量一致。这 6 次均在三帧触发 area_veto，未采用轮廓朝向，最终 missing_proposal。值得复核额外朝向候选能否保持安全余量。开发集 24 个初态，58、59 mm 的 16 个全部通过，60 mm 的 8 个全部因补偿改变判定。

## 复现

在根目录执行。开发集将 holdout 换为 dev。每个 npz 包含初态、按时间排列的浮点深度图和逐帧 SHA-256，读取时关闭 pickle，先核对初态和每帧哈希。summary.json 含每帧和最终决策图像的逐轴明细。重渲染结果可能有环境差异。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m robot_grasp.so101.width_boundary --split holdout --read experiments/width_boundary/holdout --out __pycache__/audit37
& $py -m robot_grasp.so101.width_boundary --split holdout --out __pycache__/new37 --workers 4
& $py -m unittest tests.test_width_boundary
```
