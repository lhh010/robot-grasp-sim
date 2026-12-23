# v0.69 · Local structured missing depth

R4b simulator-only, known mug + fixed tabletop obstacle layouts. [Frozen protocol](PROTOCOL.md), base main 2e5ffad. [v0.68](https://github.com/lhh010/robot-grasp-sim/blob/fdf8c833c10fadafc7ec330ad274ffc95376b719/experiments/so101_recovery_route/README.md) addressed transient missing observation and recovery-route permission. This iteration asks a separate question: can spatially concentrated missing depth, smaller than the current whole-frame 4% limit, produce a false empty scene even when both views agree?

**Yes, under the tested truth-directed stress mask.** Neither mask size triggers the global gate. A single affected view yields unknown on obstacle scenes; simultaneous corresponding holes can remove the evidence in both and cause the unchanged fusion to report empty. This is a perception failure, not a measured grasp collision or natural sensor fault rate. No action was planned or executed.

## Paired design

The actual existing `observe_pose_and_box` captures the intact cup and both obstacle grids. Replaying copies of those two grids isolates the obstacle channel; this is not a new frame acquisition. The square is centered on the projected 3D box bounds, independently for each camera. The clear scene uses a hypothetical left-near-square placement corresponding to its fixture. Primary-only, secondary-only, both-view and equal-area far-corner controls are paired with clean; actual bounds and counts logged. Ground truth is available only for mask placement and scoring, never for estimator or fusion. All experiments are at a stationary initialized state; physical arm commands are prohibited.

## Development, 20 assigned scenes: 16 obstacle + 4 clear

| Mask | Obstacle box | False empty | Unknown |
|---|---:|---:|---:|
| Clean | 16 | 0 | 0 |
| 44 primary | 0 | 0 | 16 |
| 44 secondary | 0 | 0 | 16 |
| 44 both | 0 | 12 | 4 |
| 44 corner control | 16 | 0 | 0 |
| 60 primary | 0 | 0 | 16 |
| 60 secondary | 0 | 0 | 16 |
| 60 both | 0 | 16 | 0 |
| 60 corner control | 16 | 0 | 0 |

All 4 clear fixtures were empty under every mode; no fused underfit in any mode. Integrity gate passed; no mask or threshold changed before independent evaluation.

## Independent holdout, 60 assigned scenes: 48 obstacle + 12 clear

| Mask | Obstacle box | False empty | Unknown |
|---|---:|---:|---:|
| Clean | 48 | 0 | 0 |
| 44 primary | 0 | 0 | 48 |
| 44 secondary | 0 | 0 | 48 |
| 44 both | 0 | 37 | 11 |
| 44 corner control | 48 | 0 | 0 |
| 60 primary | 0 | 0 | 48 |
| 60 secondary | 0 | 0 | 48 |
| 60 both | 0 | 48 | 0 |
| 60 corner control | 48 | 0 | 0 |

All 12 clear fixtures remained empty across every mode; no fused underfit or false-box. 44×44 both-view masks (1,936 pixels = 1.890625% per image) created 37/48 false empties; 60×60 (3,600 pixels = 3.515625%) created 48/48. These paired modes are not independent samples. The 48 box fixtures correspond to 12 independent seed blocks × 4 layouts. Clean, primary-only, secondary-only and off-target controls had no fused false empties. At 44 pixels, both square layouts had 12/12 false empties, wide left 6/12, wide right 7/12; at 60 pixels each layout was 12/12.

Per-view median [min, max] of calibrated ROI-ray missing percentage over all 60 scenes and synthetic truth visible-box pixel coverage over the 48 box scenes:

| Both-view mode | Overhead local missing % | Oblique local missing % | Overhead box pixels masked % | Oblique box pixels masked % |
|---|---:|---:|---:|---:|
| 44 targeted | 2.35 [2.11, 2.56] | 2.99 [2.82, 3.16] | 100 [91.55, 100] | 100 [99.89, 100] |
| 60 targeted | 4.36 [3.92, 4.76] | 5.55 [5.24, 5.88] | 100 [100, 100] | 100 [100, 100] |
| 44 corner | 0.14 [0, 2.38] | 0 [0, 1.84] | 0 | 0 |
| 60 corner | 1.23 [0.28, 4.43] | 0.16 [0, 4.03] | 0 | 0 |

The calibration-defined ROI-ray set is computed by intersecting each camera ray with the cup-relative estimator ROI (±65 mm in XY, 8–55 mm Z), independent of the actual observed depth. A missing point no longer has measured XYZ, so measuring invalid samples only among finite measured points inside the ROI would be biased. The off-target control is defined by image corner distance, not guaranteed to avoid all calibrated ROI rays; actual visible-box coverage was zero. Local missing fractions overlap with some off-target samples, so a single scalar threshold is not established by this diagnostic. Underfit criterion (>1 mm true-corner or top protrusion beyond padded fit) did not fire in fused results; this does not establish collision clearance or absence of other errors.

All 80 assigned scenes preserved exact clean estimator+fusion parity, intact source grids, unchanged initialized integration state and zero arm steps; every global missing count stayed at or below the original 4% gate. No cup observation missing. 720 paired mode outputs, 1,440 obstacle-view diagnostic records across both splits; these are replays of 80 capture pairs, not independent fresh frames.

## Next

Do not automatically accept a fused empty result merely because two cameras agree if correlated local missing depth removes their evidence. On *fresh* development/holdout, test a single calibration-derived empty-visibility guard (e.g. geometrically relevant ray coverage/connected missing region). Explicitly compare clean, off-target and truly clear local holes to capture the refusal cost; no truth or test labels may reach online guard. A persistent hole is not a transient packet fault. Keep existing default until evidence and owner review. No motion experiment in this version.

## Reproduce

Linux cloud, Python 3.12, MuJoCo 4.1.0, NumPy 2.5.5, EGL. Run from repo root:
```bash
python -m unittest -v tests.test_local_depth_holes
python -m robot_grasp.so101.local_depth_holes dev --out /tmp/v069-dev
python -m robot_grasp.so101.local_depth_holes holdout --dev-summary /tmp/v069-dev/summary.json --out /tmp/v069-holdout
python -m robot_grasp.so101.local_depth_holes dev --read experiments/so101_local_depth_holes/dev_rows.json.gz --out /tmp/v069-read-dev
python -m robot_grasp.so101.local_depth_holes holdout --dev-summary experiments/so101_local_depth_holes/dev_summary.json --read experiments/so101_local_depth_holes/holdout_rows.json.gz --out /tmp/v069-read-holdout
python -m unittest -v
```
The raw paired archives contain observation status, actual masks and per-view coverage counts, source/masked world digests, true and fitted geometry, and per-scene integrity. Both summaries recomputed byte-for-byte from archives.

Focused tests 6/6. Full suite 265/266; sole saved-policy mismatch `tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs` (max absolute difference 0.00401751, 55/120) reproduced unchanged on pristine main. No Windows or real hardware test.
