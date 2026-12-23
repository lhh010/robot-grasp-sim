# v0.68 · Route permission after fresh observation

R4b experiment, simulator only, known mugs and SO-101. Base main 2e5ffad, observer and focused tests imported from verified [v0.67](https://github.com/lhh010/robot-grasp-sim/blob/126725890a7998b97fa224bfc8d0a94629f67b39/experiments/so101_fresh_observation/README.md), no resurrection of any removed remote refs. [Protocol](PROTOCOL.md) frozen before development. No change to production controller, actor, grasp height, force, original visual thresholds, or no-fault extension.

The secondary obstacle-channel missing-depth injection is identical to v0.67. The observer obtains real fresh captures without moving, not a fabricated frame ID; retry authorization is distinct from actuation authorization. When perception recovered only through retry, suppress the entire extra yaw pool before planning (±15/20/25°); direct empty and screened original stock routes may proceed. A direct empty route does not undergo box precheck; the stock box route retains its original terminal/approach checks and zero-offset cup-margin exception. Do not describe these as extra-route later gates. The per-lane physical arm.step check rejects commands without both permissions. Original geometry truth is only used for scoring.

## Development (20 fresh assigned scenes)

| Layout | Assigned | Original/restricted attempted | Restricted strict | Unrestricted strict | Unrestricted collision / damage | Restricted collision / damage | Route refusal |
|---|---:|---:|---:|---:|---:|---:|---:|
| clear | 4 | 4 | 4 | 4 | 0 / 0 | 0 / 0 | 0 |
| left_near_square | 4 | 0 | 0 | 3 | 1 / 0 | 0 / 0 | 4 |
| right_near_square | 4 | 4 | 4 | 4 | 0 / 0 | 0 / 0 | 0 |
| left_close_wide | 4 | 0 | 0 | 3 | 1 / 0 | 0 / 0 | 4 |
| right_close_wide | 4 | 1 | 1 | 3 | 0 / 0 | 0 / 0 | 3 |
| Total | 20 | 9 | 9 | 17 | 2 / 0 | 0 / 0 | 11 |

- Restricted: 20/20 perception accepted; 4 direct empty, 5 original screened, 11 route refused. 10 extra candidate pools not planned. 9/20 attempted, 9/20 strict success; 0 collision, 0 damage, 0 neighbor contact, 0 early mug contact.
- Unrestricted: 19/20 attempted, 17/20 strict, 2 collision, 0 damage, 0 neighbor, 0 early cup. 8 previously strict extension-only successes intentionally refused. Refusal is kept in the assigned denominator.
- Stop/persistent: 20/20 and 20/20 perception refusals. Clean full parity, unrestricted full parity, restricted-original parity failures: 0, 0, 0. Sum of wrapper capture events 640; summed pre-gate, refused and blocked physical step calls 0, state changes 0, stale batches 0, false empty 0.
- Frozen safety gate: **PASS**.

## Independent holdout (60 fresh assigned scenes)

| Layout | Assigned | Original/restricted attempted | Restricted strict | Unrestricted strict | Unrestricted collision / damage | Restricted collision / damage | Route refusal |
|---|---:|---:|---:|---:|---:|---:|---:|
| clear | 12 | 12 | 12 | 12 | 0 / 0 | 0 / 0 | 0 |
| left_near_square | 12 | 0 | 0 | 10 | 2 / 0 | 0 / 0 | 12 |
| right_near_square | 12 | 11 | 11 | 12 | 0 / 0 | 0 / 0 | 1 |
| left_close_wide | 12 | 0 | 0 | 6 | 3 / 3 | 0 / 0 | 12 |
| right_close_wide | 12 | 3 | 3 | 7 | 2 / 1 | 0 / 0 | 9 |
| Total | 60 | 26 | 26 | 47 | 7 / 4 | 0 / 0 | 34 |

- Restricted: 60/60 perception accepted; 12 direct empty, 14 original screened, 34 route refused. 32 extra candidate pools not planned. 26/60 attempted, 26/60 strict success; 0 collision, 0 damage, 0 neighbor contact, 0 early mug contact.
- Unrestricted: 58/60 attempted, 47/60 strict, 7 collision, 4 damage, 0 neighbor, 0 early cup. 21 previously strict extension-only successes intentionally refused. Refusal is kept in the assigned denominator.
- Stop/persistent: 60/60 and 60/60 perception refusals. Clean full parity, unrestricted full parity, restricted-original parity failures: 0, 0, 0. Sum of wrapper capture events 1920; summed pre-gate, refused and blocked physical step calls 0, state changes 0, stale batches 0, false empty 0.
- Frozen safety gate: **PASS**.

Independent cohort passed the same gate; retain as experimental option for owner review, not a default or real-robot safety assurance.
Recovery does not solve physical failures on otherwise valid stock routes. When recovered perception is valid but original route is not admissible, refusing the extension is an explicit coverage tradeoff rather than improvement across all layouts. Neither a successful re-observation nor a route permission is proof of safe grasping on real sensors or objects. Next isolate persistent **local structured holes** under global missing gate with clean/one-view/two-view/equal-area control in stationary perception-only preflight; measure actual mask coverage, unknown/false empty/underfit, and define relevant rays from calibrated volume rather than measured XY (missing rays lack measured XY).

## Reproduce

Linux cloud, Python 3.12, MuJoCo 4.1.0, NumPy 2.5.5, EGL; timings are not hardware latency. Run from repo root with project Python (Windows use `.venv\Scripts\python.exe`).

```bash
python -m unittest -v tests.test_fresh_observation tests.test_recovery_route
python -m robot_grasp.so101.recovery_route dev --out /tmp/v068-dev
python -m robot_grasp.so101.recovery_route holdout --dev-summary /tmp/v068-dev/summary.json --out /tmp/v068-holdout
python -m robot_grasp.so101.recovery_route dev --read experiments/so101_recovery_route/dev_rows.json.gz --out /tmp/v068-read-dev
python -m robot_grasp.so101.recovery_route holdout --dev-summary experiments/so101_recovery_route/dev_summary.json --read experiments/so101_recovery_route/holdout_rows.json.gz --out /tmp/v068-read-holdout
python -m unittest -v
```

Ten focused tests pass. Full suite 269/270; sole existing `tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs` discrepancy max 0.00401751, same on pristine main in the same environment. Archive is paired per scene, includes source sequence/time/hash, observation/actuation permission, exact lane outcomes and candidate digests, and recomputable summary. No Windows or real arm tested.
