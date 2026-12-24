# v0.71 · Spatial stress of frozen 2% empty guard

[Protocol](PROTOCOL.md), SO-101 simulated known mugs, base main 2e5ffad. Imported exact v0.69/v0.70 modules/tests from verified [v0.70](https://github.com/lhh010/robot-grasp-sim/blob/6f234c57273c13706e0d004698493c4f181ebde9/experiments/so101_empty_visibility/README.md), not its archive. The prior common missing-volume guard passed 44/60 px stress. This iteration preserves its 2% cutoff, grid, camera calibration, cup estimator and obstacle fusion; no fitting or threshold selection. It asks whether smaller or displaced holes can leave a false empty.

**Yes.** New box fixtures have residual false-empty after the same guard in 32 and 36 pixel cases. Do not progress to route integration or change the default. No motion ran.

## Paired diagnostic

Ten declared modes on each intact stationary capture pair, 20 development fixtures and 60 new holdout fixtures, each seed across five layouts. Novel symmetric 28/32/36 px centered holes and 44 px opposite horizontal shifts (overhead +8/oblique −8, or +12/−12) take the same truth-directed stress approach, not natural hardware fault frequencies. The opposite shifts refer to image columns, not one world translation. Source arrays untouched and reused only for mask replay. Actual box truth only used in injection and scoring; original v0.70 score sees masked validity + estimated cup center/calibration. The score measures jointly missing projected grid points, not occupied/free-space proof. Clean/44/60 corner references and original 44/60 both positive references separate from new modes.

## Development, 16 box + 4 clear fixtures

| Mode | Baseline false empty | Guard blocked | Residual | Box→new underfit | Clear new refusal |
|---|---:|---:|---:|---:|---:|
| Clean | 0 | 0 | 0 | 0 | 0 |
| 44 both (reference) | 13 | 13 | 0 | 0 | 4 |
| 60 both (reference) | 16 | 16 | 0 | 0 | 4 |
| 44/60 corners (each) | 0 | 0 | 0 | 0 | 0 |
| 28 both | 0 | 0 | 0 | 0 | 0 |
| 32 both | 0 | 0 | 0 | 0 | 0 |
| 36 both | 3 | 0 | 3 | 0 | 0 |
| 44 shift ±8 | 2 | 2 | 0 | 0 | 4 |
| 44 shift ±12 | 0 | 0 | 0 | 0 | 0 |

Integrity passed; route admission failed. Holdout is a fixed diagnostic, not adoption validation. No tuning after dev.

## Holdout, 48 box + 12 clear fixtures

| Mode | Baseline false empty | Guard blocked | Residual | Box→new underfit | Clear new refusal |
|---|---:|---:|---:|---:|---:|
| Clean | 0 | 0 | 0 | 0 | 0 |
| 44 both (reference) | 36 | 36 | 0 | 0 | 12 |
| 60 both (reference) | 48 | 48 | 0 | 0 | 12 |
| 44 corner | 0 | 0 | 0 | 0 | 0 |
| 60 corner | 0 | 0 | 0 | 0 | 0 |
| 28 both | 0 | 0 | 0 | 0 | 0 |
| 32 both | 7 | 0 | 7 | 0 | 0 |
| 36 both | 10 | 2 | 8 | 0 | 0 |
| 44 shift ±8 | 17 | 17 | 0 | 0 | 12 |
| 44 shift ±12 | 0 | 0 | 0 | 0 | 1 |

Novel modes: 34 baseline false empties across paired outputs, 19 blocked, 15 residual. These counts represent outputs for repeated modes on 48 box fixtures, not 34 independent physical scenes. All residual events occurred in right-near-square layout (7/12 for 32 px, 8/12 for 36 px). 28 px and shift ±12 produced zero baseline false empties (all 48 box cases already unknown), so the empty guard was **not exercised** there; not proof of protection. Shift ±8 blocked all 17 misses. The larger original reference successes are reported separately and cannot mask the novel failures.

Clean and corner: 144 unchanged box fits (max padded protrusion 0 mm) and all 36 clear outputs remained empty. No novel mode produced a fused box, nor did any new underfit occur. This is not evidence against partial crop underfit in general; no applicable fused box existed under the novel masks. Original unknown statuses exact, only empty changed; true clear targeted hole refusals 13 paired novel outputs (12 shift8, 1 shift12). Guard outcomes label unknown, not recovered boxes.

| Mode | Joint missing score min–max % | Median box pixels missing overhead/oblique % |
|---|---:|---:|
| 28 both | 0.967–1.211 | 71.1 / 86.1 |
| 32 both | 1.311–1.574 | 83.5 / 96.3 |
| 36 both | 1.722–2.097 | 92.6 / 99.9 |
| 44 shift8 | 2.037–2.648 | 97.0 / 96.9 |
| 44 shift12 | 1.540–2.019 | 88.1 / 86.5 |
| 44 both reference | 2.636–3.182 | 100 / 100 |
| 60 both reference | 5.047–6.036 | 100 / 100 |

Both 32 and 36 px can cover most visible obstacle evidence while falling below the volume gate. 60 corner maximum score reached 2.617% across all layouts but did not newly refuse a true clear control; the guard affects only empty, so this does not establish universal threshold separation. Full per-camera raw numerator/denominator, actual bounds and shifted center retained. Zero visible denominator is omitted from coverage ratios rather than encoded as 0%.

All 80 fixtures passed integrity: mode manifest exact, source and integration state unchanged, no arm commands, cup missing, no joint FOV, or >4% global depth invalid. 800 paired mode records and 1,600 view audit records, not fresh frames. New underfit independently checked: max clean/control protrusion 0, novel no fused fits. Both dev and holdout fail integration gate owing to residual false-empty. No default or physical adjustment.

## Next

Test a single localized common-missing metric on fresh independent development/holdout, rather than lower the global 2% threshold from v0.71 results. Use only camera geometry, masked validity, estimated cup center; predeclare spatial partition/candidate threshold set on development; quantify rejection on clear clean and off-target. Keep prior frozen 2% comparator, original large controls, small/shifted families, and separate underfit diagnostics. Local-cell density must use a meaningful minimum in-frame denominator to avoid tiny edge-cell artifacts. No route execution until independently verified, and no claim that valid rays establish free space.

## Reproduce

Linux cloud Python 3.12, MuJoCo 4.1.0, NumPy 2.5.5, EGL. Root:
```bash
python -m unittest -v tests.test_local_depth_holes tests.test_empty_visibility tests.test_visibility_spatial
python -m robot_grasp.so101.visibility_spatial dev --out /tmp/v071-dev
python -m robot_grasp.so101.visibility_spatial holdout --dev-summary /tmp/v071-dev/summary.json --out /tmp/v071-holdout
python -m robot_grasp.so101.visibility_spatial dev --read experiments/so101_visibility_spatial/dev_rows.json.gz --out /tmp/v071-read-dev
python -m robot_grasp.so101.visibility_spatial holdout --dev-summary experiments/so101_visibility_spatial/dev_summary.json --read experiments/so101_visibility_spatial/holdout_rows.json.gz --out /tmp/v071-read-holdout
python -m unittest -v
```
Archive recomputes summary byte-for-byte. Threshold and mode manifest unchanged after development.

Focused 14/14 passed. Full 273/274; sole saved-policy discrepancy `tests.test_mug_thread.ThreadingTests.test_saved_policy_and_pairs` (max 0.00401751, 55/120) reproduced on pristine main. No hardware or Windows test.
