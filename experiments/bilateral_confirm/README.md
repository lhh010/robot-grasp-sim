# v1.0-alpha.31 · 双指冲击前的接触状态

**否决方案未通过历史保护条件。** 仅看上一源槽能消除一个已知误警，但真失败前也可能出现同样的低载跳变。未改变默认策略。

[预先规定](PROTOCOL.md)在放置阶段，若前一槽已送达且两指均低于 0.25 N，则本次双指高载不能单独触发。连续双包和跨一缺包仍有效。前一槽缺失时保留 alpha.30 的单包补充。所有方法使用相同轨迹，比较原通道及三个 100 ms 连续缺包窗口，每个初态在三个窗口中计最坏结果一次。

## 历史开发与反例

- [alpha.29](alpha29/summary.json) 的 145 g 圆柱 8460109 在误警前两指约为 0.02、0.03 N，20 ms 后跳到 21.60、14.66 N。检查把压力下误警从 5/121 降至 4/121，失败组仍为 0/17 不及时。
- [alpha.28](alpha28/summary.json) 的圆柱 8450112 在开爪前 160 ms 起缺包时失去原先提前 268 ms 的预警，8450121 在 320 ms 条件下失去原先提前 288 ms 的预警。两例都完全漏警。不及时数由 2/31 升到 4/31，配对差的 95% 区间为 [0, 5]。误警仍为 4/238。另保留 4 次拒绝。
- [alpha.30](alpha30/summary.json) 仍为 0/12 不及时、3/61 误警。[新增开发集](dev/summary.json) 8 次原报警、8 次成功释放，四种方法都出现 1 次误警。以上仅用于开发。

## [冻结留出](holdout/summary.json)

120 个独立初态，未拒绝或早停。按连续双包、跨一缺包、双指补充、前槽检查的顺序：

| 指标 | 连续双包 | 跨一缺包 | 双指补充 | 前槽检查 |
|---|---:|---:|---:|---:|
| 原通道漏警或不足 60 ms / 12 | 0 | 0 | 0 | 0 |
| 压力下漏警或不足 60 ms / 12 | 1 | 0 | 0 | 0 |
| 成功释放误警 / 68（两种条件相同） | 5 | 5 | 8 | 7 |
| 原报警前预警 / 40（两种条件相同） | 0 | 0 | 0 | 0 |

前槽检查减少的误警来自 145 g 圆柱 8480102。相对双指补充，误警数配对差 −1 的种子块重采样 95% 区间为 [−3, 0]。仍比跨一缺包多两次误警。下一步检验短暂保留可疑冲击并允许后续低载取消。

## 复现

在仓库根目录执行，核对[冻结清单](frozen.sha256)。历史复核使用 alpha28、alpha29、alpha30 三个 split，各自使用独立输出目录。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m robot_grasp.so101.bilateral_confirm --split alpha28 --out __pycache__/check31-alpha28
& $py -m robot_grasp.so101.bilateral_confirm --split holdout --read experiments/bilateral_confirm/holdout --out __pycache__/check31
& $py -m robot_grasp.so101.bilateral_confirm --split holdout --out __pycache__/new31 --workers 4
& $py -m unittest tests.test_bilateral_confirm tests.test_burst_warning tests.test_bounded_gap tests.test_dual_packet_evidence
```
