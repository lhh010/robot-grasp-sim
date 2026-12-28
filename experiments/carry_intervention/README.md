# v1.0-alpha.14 · SO-101 搬运/放置阶段安全介入（不准入默认）

[协议](PROTOCOL.md) · [开发校准](calibration/selection.json) · [开发实际](dev/summary.json) · [独立留出](holdout/summary.json) · [逐初态异常](holdout/audit.json)

基于 main 480ab9b，接续独立 [alpha.12](https://github.com/lhh010/robot-grasp-sim/tree/e272a91b9550d47529cb7fb18b5fe376340e607c/experiments/loss_sensor) 和 [alpha.13](https://github.com/lhh010/robot-grasp-sim/tree/d68589fc4064dad537a2cfa6f866f003c388b679/experiments/carry_chronology) 已验证代码。物理执行 3,369 次（校准 96、开发四组 384、独立留出四组 2,880、三初态原代码与新包装器独立核验 9）。720 个独立留出初态均通过预检，四组使用相同初态、深度、路径、早期补力与抬升控制。全程真实接触/摩擦，不设附着，真实2ms物理步；仅仿真。

## 开发选规则（冻结后不再改变）

| 规则 | 时序提前≥100ms / 34碰撞 | 碰撞前报警 | 严格成功误警 / 27 | 搬运后无参考 / 64 |
|---|---:|---:|---:|---:|
| 原三信号 |30|33|3|11|
| 去单侧 |30|33|1|11|
| 去单侧+40ms参考宽限 |31|33|1|6|
| 双信号同帧 |22|26|0|6|
| 仅搬运 |21|23|0|6|
| 阶段门控（冻结） |29|32|0|6|

宽限只等有源时间戳的最后抬升包实际到达，不回填历史。阶段门控在搬运使用双侧低载或夹口收缩，在放置仅双侧持续低载、且最后100ms不新发警。开发实际碰撞统计原34→只停臂35、只开爪2、组合2；组合无严格损失但7/35中止仍未达到完整安全退出要求。开发基线与校准的96个物理记录逐字段一致（仅新报警元数据不同）。选择规则先于留出，SHA256见 frozen.sha256。

## 独立留出：物理执行（不是回放）

| 720 初态每组 | 原控制 | 只停臂 | 只开爪 | 停臂+开爪 |
|---|---:|---:|---:|---:|
| 严格完成（干预计中止） |234|230|230|230|
| 原评分，不排除中止 |234|230|295|339|
| 全程碰撞 |212|223|15|15|
| 新碰撞 |0|11|0|0|
| 单指峰值 >2 N |179|45|134|45|
| 新高载 |0|0|7|0|
| 释放失败 |164|25|100|25|
| 新释放失败 |0|3|2|3|
| 搬运/放置中止 |0|226|226|226|
| 安全退出（中止分母） |—|0/226|139/226|190/226|
| 安全退出且全程≤2N |—|0/226|121/226|190/226|
| 原严格成功损失 |0|4|4|4|

190/212原互碰提前≥100ms，7次较短提前，13次到达时已经碰撞，2次没有报警。开爪及组合均消除全部197个实际在原碰撞前报警的碰撞；剩13个迟到+2漏报，未新增碰撞。只停臂无避碰收益，反增11次。组合226次报警中163搬运、63放置；全部下一物理步(2ms)产生不同臂及爪命令；224次可测得关节速度减半（中位6ms），实际夹口增加1mm中位82ms（52–1014ms）。实际响应不等于报警时间，也不是硬件制动数据。

组合145g组的碰撞82→8，高载102→24，严格16→13/120；155g组碰撞117→3，114/117退出满足安全指标，仍0/120严格成功。135g组仍有1次原严格损失和4次碰撞。90g原120/120完全保留；175g/210g的抬升退出各120/120安全、不进入搬运。总抬升出口245、全部满足原安全条件。总体峰值仍74.002N，不能将碰撞数量减少表述为峰值全部受控。

组合中止190安全、36未达到完整安全要求：13有碰撞、31分离距离不足50mm、6未释放（可重叠），无末50步未停稳；其中4个原严格成功被误警中止（均圆柱：135g一个、145g三个），3个产生新释放失败。正常任务的原成功损失和实际安全退出必须分别报告。组合原物理评分339不代表339次任务成功：109个中止场景自然通过原物理评分，不计为救回。没有默认采用。

## 复现及边界

Linux Python 3.12.16 / NumPy 2.5.5 / MuJoCo 4.1.0，EGL。从仓库根执行：

```bash
python -m robot_grasp.so101.carry_intervention --split dev --calibrate --out /tmp/carry-cal
python -m robot_grasp.so101.carry_intervention --split dev --frozen /tmp/carry-cal/selection.json --out /tmp/carry-dev
python -m robot_grasp.so101.carry_intervention --split holdout --frozen /tmp/carry-cal/selection.json --out /tmp/carry-test
python -m robot_grasp.so101.carry_intervention --split holdout --frozen experiments/carry_intervention/calibration/selection.json --read experiments/carry_intervention/holdout --out /tmp/carry-recalc
python -m robot_grasp.so101.carry_intervention_audit --split holdout --read experiments/carry_intervention/holdout --out /tmp/carry-audit.json
python -m unittest -v tests.test_carry_intervention
python -m unittest -v
```

每个 xz 文件解压后为12个初态的 JSON，保存传感时序、报警和到达源、控制前缀、首个不同命令、响应、完整性能/评分。归档摘要及审计逐字节重算一致。基础全套511项中510通过，历史 test_mug_thread.ThreadingTests.test_saved_policy_and_pairs 的55/120数值差异、最大绝对 .00401751 在 pristine main 完全复现。新增5项针对性测试全部通过（包含开发规则选择、配对一致和720留出逐场景验证），总516项独立测试中515通过，保留旧失败而非掩盖。只验证刚性单物体，不代表真机、跨机械臂或未知复杂材质。

下一轮分开验证两类问题：对正常放置的短时卸载不要直接中止，尝试一次有界的观测复核（不读真物体位置/桌载）；对已经确定失载的31个分离不足反例，研究不重新夹紧的有限安全撤离路径。13个晚警、2个漏警单列，不把本轮留出用作参数选择；重新建立开发和独立留出。保持主线默认不变。
