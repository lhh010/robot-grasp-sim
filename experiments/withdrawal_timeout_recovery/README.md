# v1.0-alpha.17 · 撤离传感超时后一次有限恢复

[协议](PROTOCOL.md) · [冻结规则](FROZEN.md) · [开发集](dev/summary.json) · [独立留出](holdout/summary.json)

MuJoCo-only experiment on SO-101, no physical hardware. Original alpha.15
instant stop/open and one bounded withdrawal remains the reference. No alpha.16
confirmation delay. When source packets time out during the withdrawal, park
the actual joints. The proposed lane may replan **once**, after fresh
post-stop source evidence and verified stillness, toward the original
first-segment Cartesian endpoint. It never grants motion merely because
delayed pre-stop packets arrived or because the last packet was lost.
The existing time horizon and all original strict placement/release criteria remain.
Preflight checks the static environment only; real object contacts and
terminal distances are evaluator-only.

Paired baseline was compared with the unchanged alpha.15 implementation on
two dev timeout cases and one normal scene: canonical JSON identical, except
the newly appended recovery metadata. All archived pairs preserve the
initial path/abort/stop and observation prefix through the second command.
The two armed trajectories do not share mutable controller state.

## 留出集图示

[项目首页](../../README.md)展示种子 6270103 的双策略重放。下图依据 [audit.json](audit.json) 的 holdout.cases 绘制，逐例比较停止和允许一次重规划后的间距。安全退出按整个过程评分，间距单独达标也可能失败。

![九次超时的间距和退出验收](timeout-exits.svg)

## Reproduction

Run from repository root, Python 3.12.16 / MuJoCo 4.1.0 / NumPy 2.5.5,
Linux EGL. On Windows use project interpreter and suitable headless rendering.
Use fresh paths, not the published archive.

```bash
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
python -m robot_grasp.so101.withdrawal_timeout_recovery --split dev --out /tmp/recovery_dev --workers 4
python -m robot_grasp.so101.withdrawal_timeout_recovery --split holdout --out /tmp/recovery_hold --workers 4
python -m robot_grasp.so101.withdrawal_timeout_recovery --split dev --read experiments/withdrawal_timeout_recovery/dev --out /tmp/recompute_dev
python -m robot_grasp.so101.withdrawal_timeout_recovery --split holdout --read experiments/withdrawal_timeout_recovery/holdout --out /tmp/recompute_hold
python -m robot_grasp.so101.withdrawal_timeout_audit --root experiments/withdrawal_timeout_recovery --out /tmp/audit.json
python -m unittest -v tests.test_withdrawal_timeout_recovery
python -m unittest -v
```

Each shard contains 12 complete paired contexts; resume verifies previously
completed shards and computes only missing ones, one fresh interpreter per
shard. Frozen protocol, source and development result hashes are in
`frozen.sha256`. Distinct seed-block bootstrap intervals preserve scene
pairing; they are not independent per-motion trials.

## Results

1,632 archived actual physical simulations (192 dev + 1,440 holdout; no
rejected context), plus six separately executed alpha.15 parity runs.

| Independent 720 contexts | Original withdrawal | One bounded replan |
|---|---:|---:|
| Strict successful grasp/place | 234 | 234 |
| Collisions | 10 | 10 |
| High load >2 N | 37 | 37 |
| Release failure | 19 | 19 |
| Carry/place aborts | 234 | 234 |
| Safe exits | 217 | **219** |
| Source-timeout subset safe | 5/9 | **7/9** |

Two previously unsafe pure-clearance exits recovered (2/2), no paired
strict loss, new collision, high load, release failure or unsafe exit.
Of 9 natural source-timeout cases, 8 replanned and actually moved, one
short remainder denied. Five completed; three stopped upon recurrent
source timeout, with no third attempt. Two of the completed paths remained
unsafe because prior collision was already recorded, despite terminal
separation improving. All eight resumed motions had no new robot contact
or measured finger/object contact >0.01 N in the resumed segment. Minimum
sampled finger/desk distance 62.15 mm, finger/object 21.23 mm (simulation truth
used only for evaluation). Second command after original stop 100–140 ms;
measured TCP motion >=1 mm occurred 34–100 ms later (median 42 ms).
Newly safe terminal separations 47.75→90.75 and 43.63→87.87 mm. See
[audit](audit.json) for source, delivery, command, actual response, and
original endpoint fields.

One dev pure-clearance exit also recovered (safe 25→26/30, strict 31
unchanged, no new safety failures). Holdout seed-block paired safety
delta interval [0, .006944], strict and collision delta zero. Small
natural timeout subset; don't generalize to other objects or hardware.
No default switch. The observation gate is a new one-shot experimental
lane, not a full recovery controller. Of 15 remaining unsafe exits,
7 have no eligible window or too little time (6/7 with no eligible
window), 4 initial IK denials (one pure clearance, three prior collision),
two initial completed withdrawals with collision, and two resumed
completed withdrawals with prior collision. Treat the initial IK denials
separately next; do not increase first target displacement.

## Tests

Full branch suite 537 tests: 535 pass, one skipped pending archive and
one existing failure `test_saved_policy_and_pairs` (max absolute
difference 0.00401751). Original main 533 tests: 532 pass and same
failure. After holdout, 4/4 focused passed, including full archive check;
536 of 537 distinct tests passed; development and holdout summaries
and causal audit independently recomputed byte-for-byte.
