# v0.70 · Empty-scene visibility guard

R4b simulated known mug + SO-101. [Frozen protocol](PROTOCOL.md); base main 2e5ffad and exact v0.69 diagnostic source/test imported from verified [77f65e4](https://github.com/lhh010/robot-grasp-sim/blob/77f65e4782605cd763cddcda0713d9f1ff66b826/experiments/so101_local_depth_holes/README.md). v0.69 showed 37/48 and 48/48 obstacle scenes classified empty under paired localized 44/60-pixel holes. This independent study tests a single score to withhold empty decisions when the two views lack corresponding evidence. **No planning, arm motion, or default change.**

## Method

Sample a 2 mm lattice in the cup-relative obstacle ROI (XY ±65 mm, radius ≥23.5 mm, Z 8–55 mm). Project each point using both actual camera calibrations; among points in both camera images, compute the fraction whose two projected pixel measurements are invalid. This score uses estimated cup position, calibration, and actual masked finite-depth validity only. No truth, scene name, mask-position metadata, pre-mask image, obstacle fit, or label enters it. The observation wrapper intercepts the masked arrays actually evaluated by the unchanged `one_view`. The truth remains only in paired fault injection and scoring.

The guard applies **only** to the baseline fused status `empty`: simultaneous missing fraction above threshold changes status to `unknown_local_visibility` (not box); no jointly in-frame point also refuses. Nonempty statuses/fits are untouched. Score is a geometric missing-evidence proxy, not a free-space proof; a valid ray can terminate before a volume point and shared FOV is only part of the volume. No hardware claim.

Same v0.69 stationary capture pair, intact cup estimate, 44 and 60 squares in primary, secondary, both corresponding cameras and equal-area off-target both. Raw maps reused only as paired synthetic replay, no fresh-frame claim. New development 20 and holdout 60 fixtures × nine modes, including 16/48 true box fixtures and 4/12 truly clear fixtures. All assigned rows counted.

## Development threshold selection (20 fixtures)

Only development 5821000–03 used to choose one frozen threshold. Totals below are paired mode outputs, not independent scene counts. Control refusals are newly refused empty clear scenes in clean or corner controls; ambiguity refusals on truly clear targeted holes are separate.

| Threshold | False empty remaining / 29 | New control refusals | Clear target-hole refusals | Pass |
|---:|---:|---:|---:|---|
| 0% | 0 | 7 | 8 | No |
| 0.05% | 0 | 6 | 8 | No |
| 0.1% | 0 | 5 | 8 | No |
| 0.2% | 0 | 5 | 8 | No |
| 0.5% | 0 | 3 | 8 | No |
| 1% | 0 | 1 | 8 | No |
| 2% | 0 | 0 | 8 | Yes |
| 4% | 13 | 0 | 4 | No |

Largest passing candidate **2%** (strictly >). 44 both: 13/16 false empties → 0/16; 60 both: 16/16 → 0/16. Both cases become unknown, not detected boxes. Exact clean parity, source and state unchanged. Independent holdout run with only this threshold.

## Independent holdout: 60 fixtures, fixed 2% guard

| Mode | Baseline false empty (48 box fixtures) | Guard false empty | Guard unknown (box) | Guard correct empty (12 clear) |
|---|---:|---:|---:|---:|
| Clean | 0 | 0 | 0 | 12 |
| 44 primary | 0 | 0 | 48 | 12 |
| 44 secondary | 0 | 0 | 48 | 12 |
| 44 both | 36 | 0 | 48 | 0 |
| 44 corner | 0 | 0 | 0 | 12 |
| 60 primary | 0 | 0 | 48 | 12 |
| 60 secondary | 0 | 0 | 48 | 12 |
| 60 both | 48 | 0 | 48 | 0 |
| 60 corner | 0 | 0 | 0 | 12 |

- Both-view target masks: 84 previously false-empty **paired mode observations** across 48 physical box fixtures are now 0, all changed to unknown. 36/48 and 48/48 respectively. No new control refusals (all 36 clear clean/corner outputs pass); all 144 box clean/corner fits remain exactly unchanged. All 204 baseline unknown remain unknown. Single-view clear outputs remain 48/48 empty.
- Cost: 24/24 truly clear dual-target-hole observations now refused. This is intentional uncertainty, not detection or collision prevention by execution. The guard cannot tell whether a hidden obstacle actually exists.
- Both development and independent holdout pass the original frozen gate. No new underfit, no source mutation, no state change, no precheck movement, no missing cup, no full-frame threshold breach. No default switch or real-world safety claim.

Score ranges in holdout, % of jointly in-frame sampled volume:
| Mode | Min | Median | Max |
|---|---:|---:|---:|
| Clean + single camera faults | 0 | 0 | 0 |
| 44 both target | 2.620 | 2.774 | 3.222 |
| 60 both target | 5.009 | 5.274 | 6.057 |
| 44 both corner | 0 | 0 | 0.229 |
| 60 both corner | 0 | 0 | 1.704 |

87,124 volume samples per fixture; joint in-frame range 72,381–85,954. The score denominator excludes out-of-frame points, so this does not prove complete visibility. Original coverage and size gates unchanged. Fitted boxes with missing corners and points occluded behind valid surfaces remain distinct problems. 540 holdout mode decisions share 60 fixtures, and dual-hole comparisons share the same fixtures. Fault masks are centered by offline box truth, not natural fault frequency. 720 total mode decisions across both splits.

## Next

Retain 2% as an experimental, opt-in threshold. Stress its spatial scope on new seeds with smaller, partially overlapping or offset holes, **without retuning**. A whole-volume percentage may miss a compact blind region; distinguish asymmetric/complementary projected coverage from actual occlusion behind a valid ray. If failures emerge, a more local spatial check needs separate development and independent holdout. If the guard survives, evaluate route authorization for the tested perception cases under the original no-fault parity, without claiming it solves physical retention. Keep defaults unchanged.

## Reproduce

Linux cloud Python 3.12, MuJoCo 4.1.0, NumPy 2.5.5, EGL. From repository root:
```bash
python -m unittest -v tests.test_local_depth_holes tests.test_empty_visibility
python -m robot_grasp.so101.empty_visibility dev --out /tmp/v070-dev
python -m robot_grasp.so101.empty_visibility holdout --dev-summary /tmp/v070-dev/summary.json --out /tmp/v070-holdout
python -m robot_grasp.so101.empty_visibility dev --read experiments/so101_empty_visibility/dev_rows.json.gz --out /tmp/v070-read-dev
python -m robot_grasp.so101.empty_visibility holdout --dev-summary experiments/so101_empty_visibility/dev_summary.json --read experiments/so101_empty_visibility/holdout_rows.json.gz --out /tmp/v070-read-holdout
python -m unittest -v
```
Archives include per-scene/camera observation and mask audits, score numerator, denominator, grid size, source digests and original labels; threshold summary and decision outputs recompute byte-for-byte from raw assets. Independent holdout not used to change the threshold.

Focused tests 11/11. Full suite 270/271; sole saved-policy mismatch `tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs` (max absolute difference 0.00401751, 55/120) reproduced on pristine main. No Windows or hardware testing.
