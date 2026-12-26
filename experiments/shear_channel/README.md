# v0.93 · 受扰触觉决策

[协议及样本量修订](PROTOCOL.md) · [冻结权重](model.json) · [开发集](dev/) · [留出集](holdout/) · [逐对统计](holdout/summary.json)

用 v0.92 开发集的 64 条低档轨迹和配对高档结果训练，扰动扩充为 16384 行。输入仅限 100 ms 截止时收到的帧统计量。新开发集 32 组，留出 5 尺寸 × 12 种子 × 4 物理条件，共 240 组。每组真实执行六次。初版 4×10 在读取留出抓取结果前扩至路线图要求的 5×12。没有改模型或阈值。

| 策略 | 留出严格成功 | 用高档次数 | 高档秒 | 碰撞 | 释放失败 | 峰值 >2 N |
|---|---:|---:|---:|---:|---:|---:|
| 固定低档 | 180 | 0 | 0 | 60 | 43 | 42 |
| 固定高档 | 240 | 240 | 1108.8 | 0 | 0 | 0 |
| 理想切向规则 | 240 | 120 | 444.0 | 0 | 0 | 0 |
| 受扰中位数 | 239 | 130 | 481.0 | 1 | 1 | 1 |
| 空包时加力 | 240 | 134 | 495.8 | 0 | 0 | 0 |
| 受扰学习模型 | 239 | 138 | 510.6 | 1 | 1 | 1 |

全部通过预检、全部抬起，无指桌接触。相对受扰中位数，学习模型多加力 8 次，未改变任何严格结果。相对空包加力，模型多加力 8 次、少加力 4 次，少成功一次，成功率差 −0.42 个百分点，种子块 95% 区间 [−1.25, 0] 个百分点。唯一全丢包初态对应四种物理条件，其中低摩擦重箱在保持低档时失败。仅一个全丢包初态，不足以断言回退普遍有效。学习策略未显示优势，保留原控制。

## 本机复现

Windows 项目虚拟环境，Python 3.12.10、NumPy 2.5.5、MuJoCo 4.1.0。仓库根目录运行。本机两组汇总复算与归档逐字节一致。

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
foreach ($k in "dev","holdout") {
  & $py -m robot_grasp.robots.shear_channel --split $k --read experiments/shear_channel/$k --out __pycache__/audit93/$k
  & $py -m robot_grasp.robots.shear_channel --split $k --collect --workers 5 --out __pycache__/rerun93/$k
}
```

在相同环境独立重训的模型文件与归档逐字节一致。采集和回放均读取仓库冻结权重。

```powershell
& $py -c "from robot_grasp.robots.shear_channel import train,write,Path; write(Path('__pycache__/model93.json'),train())"
```
