# v1.0-alpha.18 · 撤离首段 IK 拒绝归因与有限前缀回退

[冻结协议](PROTOCOL.md) · [开发结果](dev/summary.json) · [留出结果](holdout/summary.json)

SO-101, MuJoCo simulation only. Independent experiment from main
4d6191918329024645a92ecf7b07bf57ae7a6810. Alpha.15 immediate withdrawal is the
comparison; neither alpha.16 delay nor alpha.17 timeout recovery is changed
or combined. First original 12 IK waypoints remain identical. After an original
IK solver failure only, log the last successful and first failed waypoint and
final evaluated scratch state. The candidate uses exactly the already solved
prefix at the original step spacing (not a fresh different IK initialization).
The original 20 mm minimum, 650 ms duration, velocity/margin/static collision
checks, packet gating and unchanged time horizon remain. No target increase.
A convergence failure with a joint clipped at its configured bound is evidence
of solver saturation, not by itself proof of global geometric infeasibility or
the unique cause of the failure.

The baseline and candidate are real MuJoCo executions; shadow candidate
planning in the baseline does not change its trajectory. Three independent
alpha.15 baseline executions (admitted prefix, short prefix, regular case)
match the original baseline canonical JSON except newly appended metadata.
All paired results verify identical original state prefix and initial alarm
before any candidate motion. True object clearance and contact only enter
evaluation, not the planning policy.

## Reproduction

Python 3.12.16 / MuJoCo 4.1.0 / NumPy 2.5.5, Linux EGL. From repo root,
use fresh output paths; Windows users use project interpreter and renderer.

```bash
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
python -m robot_grasp.so101.withdrawal_ik_prefix --split dev --out /tmp/ik_dev --workers 4
python -m robot_grasp.so101.withdrawal_ik_prefix --split holdout --out /tmp/ik_hold --workers 4
python -m robot_grasp.so101.withdrawal_ik_prefix --split dev --read experiments/withdrawal_ik_prefix/dev --out /tmp/ik_recompute_dev
python -m robot_grasp.so101.withdrawal_ik_prefix --split holdout --read experiments/withdrawal_ik_prefix/holdout --out /tmp/ik_recompute_hold
python -m robot_grasp.so101.withdrawal_ik_audit --root experiments/withdrawal_ik_prefix --out /tmp/ik_audit.json
python -m unittest -v tests.test_withdrawal_ik_prefix
python -m unittest -v
```

Each shard contains 12 paired contexts, with fresh worker processes; resume
verifies existing shards and only computes missing ones. The source,
pre-registered protocol, frozen dev result and freeze note are hashed in
`frozen.sha256`. Full paired results retain all contexts including refusals.

## Results and decision

1,632 archived actual control executions (192 dev, 1,440 independent holdout)
plus 6 separately executed original-reference parity runs. All 720 independent
holdout contexts admitted to the initial task; no exclusions.

| Independent holdout (720) | Original alpha.15 withdrawal | Bounded prefix |
|---|---:|---:|
| Strict successful grasp/place | 244 | 244 |
| Collisions | 15 | 15 |
| Peak >2 N | 40 | 40 |
| Release failures | 20 | 20 |
| Carry/place aborts | 222 | 222 |
| Safe exits | 198 | 198 |

Of 178 original first IK denials, all 178 final evaluated IK states had
**wrist_flex (joint 4) at its upper solver clipping boundary** (within
0.0035 rad of configured upper bound 1.658063 rad; the solver internally
clips 0.003 rad inside this limit). This also held for all 27 development
denials. The waypoint errors are mainly interior (111/178 at waypoint
5, 28 at 4, 9 at 3, only 2 at 12). The endpoint-only interpretation is
therefore inadequate. The clipped solver state, position and orientation
residuals, and exact waypoint indices are recorded in [audit.json](audit.json).
This is saturation evidence, not a proof of unreachable Cartesian poses.

156/178 prefixes were shorter than 20 mm; six more failed the joint-margin
gate, 16 were admitted and physically moved (9 completed, 7 interrupted).
In these 16 paired cases the terminal separation increased by 2.78–45.55 mm,
median 26.44 mm. No new high load, collision, release failure, unsafe exit or
strict loss; none of those already unsafe were rescued. 173/178 IK denials
were already safe; remaining five had a prior collision, and one moved but
still had its prior collision recorded. No independent pure-clearance
IK-denial failure occurred, so the earlier rare pure-clearance cases are
not validated as recovered. Minimum sampled finger/desk 95.72 mm,
finger/object 54.41 mm, and 52–78 ms command-to-measured motion; no new
contact >0.01 N or collision during the admitted fallback motions.
Dev 27 denials, all previously safe; 3 moved, safe exit 29/31 unchanged.

No default switch. Longer physical exit distance is not equivalent to
converting an unsafe exit. The next experiment should diagnose the remaining
no-eligible-window and time-budget cases rather than globally relax joint
limits. Of 24 unsafe exits, 7 no eligible window and 1 time budget (all eight
unreleased and too close, one also collision); 5 IK-denied with prior
collision; 4 interrupted with collision, 2 interrupted pure-clearance;
3 completed with prior collision, and 2 joint-margin pure-clearance.
Preserve original limits and immediate protection. Separate pre-motion
release/settling/observability failures from prior collisions.

Main full suite 542 tests: 541 pass, one existing failure
`test_saved_policy_and_pairs` (max absolute difference .00401751). Branch
suite 545: 543 pass, one archive pending skip, same existing failure.
Three focused tests passed after completion, including the archived pairing
test: 544/545 distinct tests passed. Development/holdout summaries and
causal audit independently recomputed byte-identical. Frozen seed-block
paired safety/strict/collision delta intervals are zero in this cohort.
