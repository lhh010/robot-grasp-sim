# R5 静态选物复验记录

[主报告](README.md) · [薄垫反例](THIN.md) · [文件摘要](archive.sha256)

Linux x86_64，项目虚拟环境，Python 3.12.3、MuJoCo 4.1.0、NumPy 2.5.5。用同一环境、相同稀疏检出范围对比。按模块分批运行 `python -B -m unittest -v`，中断后重跑未完成的模块，按完整用例名去重，与测试发现列表逐项核对。

| 范围 | 共计 | 通过 | 跳过 | 失败或错误 |
|---|---:|---:|---:|---:|
| 主线已有 | 1,028 | 1,010 | 14 | 4 |
| 本次新增 | 19 | 19 | 0 | 0 |
| 合计 | 1,047 | 1,029 | 14 | 4 |

全部 1,028 项原有测试在本分支与基线结果相同。

主实验的 8 桌烟测、64 桌开发、480 桌留出均从归档的 RGB-D 和接触记录重算，与逐桌结果及汇总一致。补充开发 64 桌也重放一致，保留开发失败结论。耗时只核对记录完整性。测试命令和重采集方式见两份报告。

## 复现基线差异

基线起点为 `ade64bb` 的 1,005 项。上游合入 alpha.97 至 alpha.100 共新增 23 项，旧模块未变。增量分别在干净的 `23f788a` 和 `1ffb0b7` 工作树核对。另从干净主线复跑起点的三项失败。本分支未修改主线已有的测试、历史归档、容差或控制代码。

| 原测试模块 | 两侧出现的第一处差异 |
|---|---|
| `test_acceleration_contrast` | 240 ms 理想流的首项能量，0.014379706162178232 与归档 0.014379706162178235 |
| `test_active_occlusion` | 烟测候选的浮点字段存在末位差异，如顶高 0.03598920733228317 与归档 0.03598920733228311 |
| `test_dual_confirmation` | 双确认归档的逐例浮点值不同，精确字典比较失败 |
| `test_mug_thread` | 重拟合与保存的数组在原容差下有 55/120 个元素不同 |

用以下命令复查这四项。14 个跳过的测试依赖稀疏检出未包含的其他历史实验归档，完整检出时跳过数可能不同。

```sh
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
python -B -m unittest -v \
  tests.test_acceleration_contrast.AccelerationContrastTests.test_archived_preflight \
  tests.test_active_occlusion.ActiveOcclusionTests.test_exact_smoke_and_failed_gate \
  tests.test_dual_confirmation.DualConfirmationTests.test_archive \
  tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs
```

从仓库根目录核对本实验代码、测试、图像、协议与记录的文件摘要。摘要使用 Git 的 LF 文本行尾。

```sh
sha256sum --check --quiet experiments/isolated_selection/archive.sha256
```
