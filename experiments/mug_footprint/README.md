# v0.26: verify what the SO-101 fingers actually grip

This is a **zero-dose** part-verification experiment, not a result about 1 N disturbance tolerance. A handle-side target does not count as a handle grasp unless both fingers sustain loaded contact with handle geometry. The simulation uses the v0.22 path timing and learned controller; no faster force residual or lower hover fallback was enabled. The default planner is unchanged.

A pick target is translated on the mug's estimated local X axis, positive toward the handle. The offset modifies approach, lower, close and lift; the carry endpoint, place, release and retreat remain fixed. The object label and noisy pose come from the existing policy inputs. True simulated pose and geometry IDs are used only offline to describe contacts, not to select or adjust targets.

## Contact measurement

Before handover, a contact is counted only if its constraint is active and it carries more than 0.01 N of normal force. Sum normal impulse over the last 30 carry steps (60 ms) and label each finger as handle or body if that part accounts for at least 80%; otherwise mixed or none. Body pools non-handle mug geometry because the model has no separate rim collider. Also count frames when both fingers load the handle simultaneously. For unsuccessful trials, summarize any single- or two-finger handle contact during lower, close, lift or before the carry handover. A touch during lift is not a stable pinch.

## Results

- [Pilot](pilot.json): six new fixture seeds, eight translated positions each. Center succeeded in **6/6** with body contact on both fingers. Minus/plus 8 mm succeeded in **5/6** and **4/6**, respectively; their stable contact remained on the body. No offset of 16 mm or more in either direction placed the mug. Four trials across two fixture seeds had brief single-finger handle contact during lift, at +22/+28/+34 mm. No trial had any simultaneous loaded handle contact from both fingers.
- [Independent audit](audit.json): twelve fresh fixture seeds, paired center/+22/+28 mm, no tuning. Center placed **10/12**, with two IK failures. Both handle-side offsets had **0/12** and neither reached the carry handover. For +22 mm: eight IK failures, two damage, two collision. For +28 mm: ten IK failures, two collision. These approaches did not establish a handle pinch even without a pulse.
- Across both splits, every eligible trajectory still had body/body as its loaded footprint. No strong-dose follow-up was run for these candidates because none achieved a different stable grasp part. This is a limitation of translating this particular fixed-pitch grasp, not evidence that the arm or a real mug cannot be grasped by the handle. Next, compare a handle-aligned approach and a collision-checked retreat separately from a pure offset.

```powershell
python -m robot_grasp.so101.mug_footprint --split pilot --out __pycache__/mug_footprint/pilot.json
python -m robot_grasp.so101.mug_footprint --split audit --out __pycache__/mug_footprint/audit.json
python -m unittest tests.test_mug_footprint tests.test_grasp_geometry_stress tests.test_hover_reachability
```
