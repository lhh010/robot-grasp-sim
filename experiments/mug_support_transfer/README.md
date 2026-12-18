# v0.28: Does a lower transfer endpoint support a tilted mug before release?

[Cross-platform replay notes and Windows results](../REPRODUCIBILITY.md) · The figures below describe the archived runs.

This no-pulse diagnostic changes the **carry endpoint only** within the v0.27 +31 mm handle approach. Lowering the endpoint also changes the following descent's start. All paths retain their original timing, the learned closing controller, collision/damage limits, and release target. Nothing is attached to the gripper and the scene, fixture, and default behavior are unchanged. This is not a closed-loop support-seeking controller.

The passive evaluator distinguishes desk contact while both fingers still carry normal force from desk contact after grip loss. A sustained support event requires both fingers above 0.015 N, tilt at most 15°, bottom normal force >0.05 N with at least 80% of loaded desk force, for 10 consecutive 2 ms samples. This is an additional event metric, not the post-release upright score. An impact is neither upright support nor successful placement. The policy does not read the privileged object/desk contacts.

## Results

On [four development fixtures](development.json), compare stock 159 mm to 120/95/75 mm. At 95 and 75 mm, two trials each contacted the desk while still held; none had sustained upright bottom support. The frozen diagnostic choice was 95 mm, chosen by clean handle placement, then sustained upright support, then any desk contact while held, then damage/taller-endpoint tie breaks. No successful new strategy was selected.

| Target and TCP carry endpoint | Verified loaded handle | Loaded desk contact while held | Sustained upright bottom support while held | Full upright placement |
|---|---:|---:|---:|---:|
| Centered body, 159 mm | 0/12 | 3/12 | 3/12 | **11/12** |
| Handle side, 159 mm | 4/12 | 0/12 | 0/12 | 0/12 |
| Handle side, 95 mm | 3/12 | 0/12 | 0/12 | 0/12 |

All columns share the same 12 [new fixture seeds](holdout.json). The sole body failure occurred before motion in IK. The handle side at 159 mm had 7 damage outcomes and 5 collision outcomes. At 95 mm it had 8 damage and 4 collision outcomes. Collisions can coexist with primary damage. This does not support switching to a lower carry endpoint. A genuine support strategy needs to begin while the mug is still controlled and to make the bottom bear weight, or use a different pick part.

A v0.27 paired replay illustrates the difference without being part of those metrics. Seed 4950104 center loaded the bottom while both fingers held it at 7.190 s, before scheduled opening at 7.270 s. The handle-side trial instead lost both fingers at 6.980 s during carry, registered jaw-to-jaw collision at 7.054 s, and the first loaded desk contact was an impact at 7.102 s. The later successful opening of the empty jaws did not constitute a controlled release.

```powershell
python -m robot_grasp.so101.mug_support_transfer development --out __pycache__/mug_support_transfer
python -m robot_grasp.so101.mug_support_transfer holdout --out __pycache__/mug_support_transfer
python -m unittest tests.test_mug_support_transfer tests.test_upright_mug_trial tests.test_mug_footprint
```
