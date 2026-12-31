# Alpha.60: causal open-approach zero calibration (predeclared)

Independent from main 5d7bdfc, reuse only the verified alpha.59 observer/
fixed-drive collection code (source e6f5839), not old archives or seeds.
Question: can contact-independent causal pre-grasp calibration and a direct
physical conservative apparent-mass score avoid heavy-as-light under
pressure while retaining light coverage? This is a simulation-only shadow
comparison. No force switch or physical controller change, fixed 0.95 N after
original 0.85 N closure, same guard and path/perception. One matched actual
observer/control smoke replay must be exactly equal.

Actual 80 train / 48 dev / conditional 240 holdout, separate seed families
9172*,9171*,9170* and geometries, 135/155 g, original friction +1.15 train,
+1.10 dev, +1.20 holdout. No use of holdout before frozen dev gate. No target
identity, true object position, mass, desk support or future state features.
Record every pad wrench sign, all contacts, known wrist kinematics and
integrated aperture, same solve/time convention as alpha.59. Sample every
20ms. Physical outcome is not the result of a hypothetical downshift.

Observation per source: 40 ms additional delay, 25% random packet drop,
4% per-index 3–6 packet burst onset; normal N .012 SD + .02 bias;
tangential N .04 SD per finger, persistent .025 N SD per-finger bias;
additional normal-vertical .02 N SD, aperture .25mm, accel .15 m/s².
Independent pressure stream doubles tangential/vertical/accel noise and
persistent bias; drift stream additionally has linear independent
per-finger zero drift N/s normal SD .015 clipped ±.03. Contamination
stream is pressure plus a persistent synthetic .25 N normal and .12 N
tangent/total increment on one finger during first 400 ms only. This is
synthetic sensor contamination, NOT physical contact. Noise, packet seed,
and fixed draw length 500 independent of label, surface, outcome, suffix.

Lock zero reference using only delivered source steps <=200 (first 400ms,
arrivals<=221), actual approach phase, >=8 packets, last source >=150.
Entire reference rejected if any available normal >.12 N, absolute
tangential >.35 N, or total-sum IQR >.30 N. No truth-based forcing unloaded,
no selecting only convenient samples or subsequent recalibration.
Reference is per-pad median tangent and total. Evaluate raw/zeroed lanes
on same available close/lift packet grid with the same original 300ms
window, >=3 packets, no abort/early open/stop at deadline (+200/+400 ms).
Zeroed lanes fail closed if calibration unavailable/dirty; raw lanes
remain independently evaluable. Use backward wrist differences only.

Direct apparent mass = total signed vertical / max(2, 9.81+causal wrist
acceleration). Two physical scores for each raw and zeroed lane: median,
and median + half-IQR, with zeroed upper additionally adding 2 times
median-absolute-deviation reference SE /9.81. SE is a heuristic uncertainty
allowance (not a certified confidence interval). Fixed physical midpoint
limit 0.145 kg, no tuning. Diagnostic 15NN raw vs zeroed uses same 16
median/IQR features as alpha.59, trained separately on delivered train,
standardized on train only, thresholds on delivered dev max zero-heavy
cutoff <=7; stress/drift use delivered model and threshold, no tuning.

PRIMARY is zeroed_upper at +400ms. Proceed to holdout only if it has
zero heavy-as-light across delivered, pressure, drift, true-light
coverage >=half in delivered/pressure and >=quarter in drift, some
advantage over raw_upper in error or coverage, and no contaminated
reference accepted. If gate fails, archive actual dev evidence and do not
run holdout. If passes, freeze code/test/protocol, train+dev data, model
and gate hashes, then execute 240 independent holdout, report all
misses and errors, including per-surface. Do not use +200ms or another
diagnostic rule to rescue a failed primary gate.
