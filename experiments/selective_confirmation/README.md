# v1.0-alpha.16 · 搬运/放置误警选择性确认

* Simulation only (SO-101, MuJoCo 4.1.0); archived negative result, optional experimental controller, no hardware validation.
* [预注册协议](PROTOCOL.md) · [冻结规则](FROZEN.md) · [开发影子评分](dev_shadow/selection.json)
* Comparison lane names are `base` (no carry/place intervention, alpha.12 lift guard retained),
  `withdraw` (immediate alpha.15), `confirm` (selective before same withdrawal).
  The inherited parent recorder emits `intervention.mode=both` even for base because
  its local invocation label is fixed; the authoritative `selection_mode` is
  `base` with no abort and empty actual changed-command dictionary. All seven
  historical base rows match every archived alpha.14 field except this mode
  label; three alpha.15 immediate lanes match canonical JSON exactly.
* Every arm actually executes independent MuJoCo dynamics and contact/friction; the
  sample stream is explicitly delayed, noisy and lossy. No controller receives true
  object pose, mass or contact collision label; collision and safe-exit scores are
  evaluator-only. Initial vision/action pipeline and early lift protection unchanged.

## Reproduction

From repository root, Python 3.12.16 / MuJoCo 4.1.0 / NumPy 2.5.5,
Linux headless EGL. For Windows use the project's Python and configured renderer.
Use fresh output folders to avoid replacing archived artifacts.

```bash
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
python -m robot_grasp.so101.selective_confirmation --split dev --modes base --out /tmp/confirm_dev_shadow --workers 4
python -m robot_grasp.so101.selective_confirmation --split dev --variant place_bilateral --out /tmp/confirm_dev --workers 4
python -m robot_grasp.so101.selective_confirmation --split holdout --variant place_bilateral --out /tmp/confirm_holdout --workers 4
python -m robot_grasp.so101.selective_confirmation_history --out /tmp/confirm_historical
python -m robot_grasp.so101.selective_confirmation --split dev --modes base --read experiments/selective_confirmation/dev_shadow --out /tmp/recompute_shadow
python -m robot_grasp.so101.selective_confirmation --split dev --read experiments/selective_confirmation/dev --out /tmp/recompute_dev
python -m robot_grasp.so101.selective_confirmation --split holdout --read experiments/selective_confirmation/holdout --out /tmp/recompute_holdout
python -m robot_grasp.so101.selective_confirmation_audit --root experiments/selective_confirmation --out /tmp/recompute_audit.json
python -m unittest -v tests.test_selective_confirmation
python -m unittest -v
```

Each compressed shard contains 12 contexts with all physical lane outputs and telemetry.
Resume repeats only absent shards and verifies existing records. Verify by `sha256sum -c experiments/selective_confirmation/frozen.sha256`.
The seven previously identified short-lead scenes are separate known counterexamples, not independent holdout and not used for selection. Seed-block intervals are resampling summaries of paired risk differences, not IID per-run claims.

## Results and decision

2,565 archived physical executions: 96 dev shadow baseline, 288 three-lane dev,
2160 three-lane independent holdout and 21 historical diagnostic. Additional
14 physical parity executions (one original pair checked before correcting tuple/list
comparison, then two sets of three original pairs). No excluded/admission-rejected context.

| 720 independent holdout contexts | No carry intervention | Immediate alpha.15 | Confirm + same exit |
|---|---:|---:|---:|
| Strict successful pick/place | 243 | 240 | 240 |
| Collision | 203 | 15 | 16 |
| Peak >2 N | 186 | 44 | 46 |
| Release failure | 163 | 19 | 21 |
| Carry/place abort | 0 | 222 | 222 |
| Safe abort | 0 | 198 | 195 |
| Nominal strict success aborted | 0 | 3 | 3 |

The frozen rule **did not cancel a single alarm**: 208 immediate, 12 timed out
and 2 triggered on gap/boundary; no strict rescues or new strict losses versus
immediate. Three newly unsafe exits: one collision (box 35×33 mm, seed 6260101,
135 g), two new high-load and release failures (same size seed 6260100/135 g,
cylinder 55×56 mm seed 6260106/145 g). All other changes are paired by scene.
There were 12 baseline short-lead collision contexts; two delayed. Do not
adopt. The old false alarms all remained (three cylinder 145 g cases).

Historical seven short-lead cases: original collisions 7, immediate 0, confirm 1.
The counterexample was cylinder 44×43 mm, 145 g, seed 6240103: original alarm
step 3351, collision 3362 (22 ms later); immediate commands arm/jaw at 3352,
whereas bounded confirmation waited until 3371 (40 ms), arm/jaw changed at
3372 after collision. Missing or weak signal is not recovery evidence. The
result is a causal physical negative experiment; not a claim that every
possible pre-alarm evidence method would fail.

Next: retain immediate alpha.15 as comparison only. Do not add waiting to
this alarm family. Separately study one bounded reacquisition/replan after a
withdrawal source timeout, with affirmative fresh observations, no blind
continuation and no change to detector. Preserve unsafe exits and strict scores.

Full suite ran with archives being collected: 538 tests, 536 passed, one
archive skip and one existing failure (`test_saved_policy_and_pairs`, max
absolute discrepancy 0.00401751). Same original main ran 533 tests, 532
passed and the identical failure. Archive-specific tests rerun after completion.

Archive rerun: 5/5 focused tests passed, including recomputing every archived
split, and development selection, three summaries and causal audit were
byte-identical. Thus 537 of 538 distinct suite tests passed after archive
completion; the only failure reproduced on the original main. Seed-block
paired collision delta interval [0, 0.004167]; strict delta zero in every
seed block. Maximum alarm delay 40 ms; no positive cancellation. See
[audit.json](audit.json) for command and measured response times by lane.
