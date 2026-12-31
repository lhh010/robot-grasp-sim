# Alpha.61 late tactile reference, predeclared before development

Base main 5d7bdfc; verified prior alpha.60 source a8cb519, reuse only
the sensor-only observer and actual fixed .95 N collector; no old archives.
Question: a closer and longer open-gripper reference, with or without bounded
drift projection, can improve conservative physical mass screening?
No actual downshift, no controller change, no hardware.

Fresh 48 development = four 9181* seeds × three new geometries × two
masses (135/155g) × two surfaces (1.0/1.10). Conditional 240 independent
holdout = twelve 9180* seeds × five distinct geometries × both masses ×
1.0/1.20. No training set or learnable model: these are fixed physical scores;
do not tune on dev or open holdout if no candidate passes. One additional
observer/control same-path replay exactly equal.

Use all signed pad contacts without true object/desk identity filtering;
same-solve cached wrench and causal wrist vertical second difference,
integrated aperture; 20 ms sampled, 40 ms extra packet lag and alpha.60
label-independent synthetic packet/noise design. Streams distinct seeds:
delivered; pressure (2x shear, vertical, bias, acceleration noise); pressure
linear drift (per pad clipped ±.03 N/s, SD .015); early visible contamination
(+.25N normal and +.12N tangent/total first pad during first 800ms);
late visible contamination (same offset in final 1s open lower window);
late reference blackout (drop all those packets). These are sensor
perturbations, not true contacts. All arrays fixed length 500, no label,
friction or suffix dependencies.

Compare four fixed upper scores at +200/+400 ms (primary +400):
raw; alpha.60 early 0–400ms (≥8 packets); late final 1000ms of the
commanded open lower phase (≥16, span ≥700ms from first to end,
last source ≤100ms before phase end); bounded drift extrapolation using
additional initial 0–800ms approach (≥16, first within 200ms and last
within 100ms) and late references, median source clocks separated ≥.8s.
Late actual delivered phase must be lower; no true unloaded state input.
Only arrivals by each window end+21; decision must follow late delivery.
Reject entire reference for wrong phase, any normal >.12N, absolute
tangent >.35N, total vertical IQR >.30N, missing/short/old reference.
Late latest source age at decision ≤1.5s. No use of post-close data to
estimate zero bias. Median per-pad total; slope clipped ±.03N/s per pad.
Early and late same per-pad bias subtract. Drift projects from late
median timestamp to each actual delivered decision sample. Uncertainty:
SE = 1.4826×MAD(sum of vertical)/sqrt(n); late/early allowance
2SE/9.81; drift allowance 2×hypot((1+r)SE_late,r SE_early)/9.81 with
r projected time / reference timestamp separation. This is a heuristic,
not a certified statistical interval or drift guarantee.

Every lane same actual 300ms close/lift window with ≥3 packets and
no early open/abort/stop before decision; raw can continue if reference
invalid, calibrated lanes fail closed. Apparent mass = total vertical /
max(2,9.81+backward wrist acceleration); upper = median + half IQR +
reference allowance (zero for raw), fixed <=.145kg decision. Median-only
is diagnostic. No mass labels, desk support, future samples, or hidden
object states in any score.

Predeclare two candidate alternatives (late and drift upper). A candidate
passes dev only if +400ms zero heavy-as-light and light coverage >=half
in delivered and stress, >=quarter in drift, at least one improvement vs
raw upper in errors or coverage, and all late contamination/blackout
references invalid and candidate abstained. Early contamination is a
diagnostic of refreshing a dirty old reference. No switching to another
time/median to rescue a failed gate. If any passes, freeze exact code,
protocol, tests, raw dev and summary/selection before executing 240 held
contexts. Evaluate both candidates and baselines with fixed rules; no
selection from holdout. If none passes, stop at dev; archive negative
findings and no holdout. Fixed .95N success is NOT a drop-in lower force
outcome. All safety counts and branch-only updates retain original policy.
