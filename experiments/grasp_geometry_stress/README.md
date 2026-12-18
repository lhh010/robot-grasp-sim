# v0.25: grasp height and direction under a strong pulse

A controlled SO-101 MuJoCo experiment following v0.24. This experiment changes only the assumed grasp geometry, not force limits, nominal grip effort, or the controller. It uses the original v0.22 trajectory timing and learned 50 Hz controller; the v0.23 low-hover fallback and v0.24 fast residual are off for **both** sides. The policies know the object label and receive the same noisy pose estimate and `adapt_15` action, not ground-truth pose.

The adjustment is a vertical offset plus a rotation about the world vertical relative to the learned action. Horizontal offset and tool pitch/roll stay fixed. Raising/lowering the grasp height also raises/lowers the corresponding release waypoint under the stock planner. This is not a benchmark of handle-vs-body grasps, because the requested footprint is not translated horizontally.

## Method

- Development: eight separate fixture seeds for each item. At 1 N, run the baseline plus 12 prespecified alterations: individual ±4/8 mm heights, individual ±12/24° yaws, and four ±4 mm × ±12° combinations.
- Freeze one adjustment per item from development placements. Rank by hard-dose full placement, then smallest normalized change, then fewer damage and carry desk contacts. When no nonzero offset improves on the baseline, select zero.
- Holdout: 20 new fixture seeds (shared across the two objects), all with 0, 0.65 or 1 N for 180 ms. Compare the original and frozen adjustments on each seed. Report the complete-task denominator even if IK, slip, or damage prevents reaching the perturbation. Within a geometry, the pulse timing is controlled; between different geometries, the actual grasp state may differ. That difference is the intervention, not an identical-state controller ablation.
- Collision, damage, and load-bearing desk contact during carry are tracked separately. Damage may cut short an otherwise comparable exposure. A fall in the count of desk hits is not an improvement if a policy did not reach the pulse.

```powershell
python -m robot_grasp.so101.grasp_geometry_stress development --out __pycache__/grasp_geometry_stress
python -m robot_grasp.so101.grasp_geometry_stress holdout --out __pycache__/grasp_geometry_stress
python -m unittest tests.test_grasp_geometry_stress tests.test_fast_slip
```

## Results

All thirteen geometry choices (including the baseline) had **0/8 full placements** for both objects under the 1 N development condition: 208 runs across eight shared fixture seeds. All 104 bottle runs reached the pulse; 101/104 mug runs reached it. The three ineligible mug cases were at ±24°, not evidence of better retention. Some adjustments reduced carry desk hits by ending in damage instead. No offset was promoted, so the frozen independent batch verifies the **baseline only**, not the twelve rejected settings.

| Baseline on new fixtures | No pulse | 0.65 N | 1 N |
|---|---:|---:|---:|
| Bottle full placements | 18/20 | 18/20 | 0/20 |
| Mug full placements | 20/20 | 12/20 | 0/20 |

All new fixtures reached the pulse handover. At 1 N, bottles recorded 19 loaded carry desk contacts and one damage termination; mugs recorded 13 loaded carry desk contacts and seven damage terminations. Counts describe one simulator configuration, not a real robot safety limit. The result rules out promotion from this modest height/yaw sweep, not all geometry changes. A useful next test is to move the contact footprint sideways enough to compare physically different grasp areas while keeping force limits fixed.

[Development rows](development.json), [frozen selection](lock.json), [independent baseline rows](holdout.json).
