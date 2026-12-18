# v0.23: opt-in SO-101 low-hover and low-lift fallback

SO-101's nominal approach can put joint 4 at its inverse-kinematics limit. Lowering the 159 mm approach alone is insufficient: the pick-side lift still asks for the same high pose. This experiment retries a **complete** plan only after an approach/lift IK failure. It lowers both waypoints to the first feasible height in 149, 139, 129 mm, preserving joint limits and the 159 mm carry destination and retreat. A feasible plan is not a collision check.

All arms, physics, object fixtures, pose noise, and v0.21 `adapt_15` policy weights are unchanged. The stock planner and runtime default are unchanged. Only fallback episodes labeled bottle are eligible for the additional tuning, which stretches carry from 1.5 s to 2.5 s without changing the path, and raises the placement/release target by 10 mm. This is a known-object-category ablation, not evidence for unknown-category or real-robot deployment.

## Why the bottle failed

On development seed 4500101, a read-only 2 ms replay reproduced the original outcome. Both fingers lost sustained contact at 5.146 s. The bottle hit the desk at 5.286 s. The jaws touched each other at 5.670 s, which was the first contact to set the benchmark's collision flag. The comparison bottle, seed 4500301, had none of these events. Slowing carry alone avoided the drop in the failing scene but crossed the force limit during placement; combining the slower carry with a higher release target passed this development case. See [event records](contact_events.json). These times are dynamics evaluation times, before advancing the state.

The inherited collision flag excludes the object touching the desk. We retain the flag unchanged, report active object-to-desk contact during carry **separately**, and keep the original damage cutoff. A dropped object is not reclassified as a success.

## Paired design

- Development: 6 ordinary and 6 corner seeds, each run on five items. Used to choose settings, not estimate generalization.
- Holdout: 20 ordinary and 20 corner seeds, each run on five items. Corner selection uses the noisy estimate only: x > 402 mm, y < −132 mm, yaw > 9°. The corner quota deliberately overrepresents difficult poses. Each seed is shared by five items; there are 40 independent holdout fixture seeds, not 200.
- Each policy uses the identical per-case action. Report paired changes, collision flags, carry desk contacts, and damage separately. Even when no new collisions are observed, that does not establish an unchanged collision rate.
- The same SO-101 simulation supports all comparisons. No robot hardware was tested and no real-world recommendations follow from the threshold or timing.

## Reproduce

```powershell
python -m robot_grasp.so101.hover_reachability --split development --workers 3 --out __pycache__/hover_reachability/dev.json
python -m robot_grasp.so101.hover_reachability --split holdout --workers 3 --out __pycache__/hover_reachability/holdout.json
python -m robot_grasp.so101.hover_contact_trace
python -m unittest tests.test_robot_bench tests.test_transfer_ppo tests.test_continuous_transfer tests.test_slip_stress tests.test_hover_reachability
```

## Results

| Split / policy | Full placements | Collision flags | Carry object–desk contacts | Damage |
|---|---:|---:|---:|---:|
| Development / stock | 46/60 | 0 | 0 | 0 |
| Development / lower hover and lift | 59/60 | 1 | 1 | 0 |
| Development / lower + bottle adjustment | 60/60 | 0 | 0 | 0 |
| Holdout / stock | 157/200 | 0 | 0 | 0 |
| Holdout / lower hover and lift | 199/200 | 0 | 0 | 1 |
| Holdout / lower + bottle adjustment | 200/200 | 0 | 0 | 0 |

In the [holdout](holdout.json), the stock planner passed 95/100 ordinary and 62/100 corner cases. The full candidate preserved all 157 originally successful runs exactly and recovered all 43 approach IK failures across nine fixture seeds, always selecting 149 mm. The height-only policy's one holdout failure was a damaged bottle, seed 4600105. The full candidate had zero observed collisions, drops to the desk during carry, or damage in this split. Only 43 holdout cases changed their execution; these results do not guarantee a zero incident rate on future fixtures. [Development rows](development.json) are provided separately.
