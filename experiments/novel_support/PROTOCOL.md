# v0.75 R5: support-relative placement metric, frozen before simulation

Question: can a separate geometry-aware placement evaluator accept a genuinely supported
tall object without changing the fixed-height known-cube baseline? This is an interface
and metric experiment, not grasp-policy training or novel-object grasp success.

Base main e7f1a4a. Development seeds 5871000–5871003, holdout 5870100–5870111
(disjoint; no tuning on holdout). Seed is the unit; conditions share seed. Fixture-only
mini-scene uses gravity, a 0-height desk, free joint, box geom compiled with mass 50g,
2ms step. Known cube (40×40×40 mm); one novel procedural cuboid (32×40×62 mm).
Yaw uniform ±30° and goal jitter ±10mm, fixed per seed. Initialize using projected
half extents +2mm clearance; yawed upright or 90° side (height derived from rotation).
Positive controls: cube/tall upright. Negative controls: tall wrong face (actually
settled), off-goal (shift 80mm X), airborne (start 250mm above support, free fall for
50 steps, deliberately not settled), and tall physically settled but release flag false
(metadata negative, not a physical pinch). 800 physics steps for other conditions;
last 50 samples form dwell. No camera, policy or arm in these fixture-only conditions.

Placement-only accept iff release flag and complete 50 consecutive 2ms samples;
each has permitted face up within 15°, actual solver-active desk normal load >0.05 N,
abs(min surface-to-desk distance) <=1mm, center XY error <35mm, world linear speed
<0.03m/s, angular speed <0.15rad/s, actual jaw normal load <0.01N. Cube permits
all six stable faces; tall permits +local Z only. Reject nonfinite measurements.
Contact with geom desk, not arbitrary world support. Thresholds carried from mug
upright evaluator except projected surface tolerance, fixed here. Legacy placement-only
comparison uses final origin |z-20mm|<5mm, speed<0.03m/s, XY<35mm and released;
not equivalent to end-to-end legacy score.

Separately run exact stock cube pick/place with noise enabled on Panda and SO-101,
same seeds, fixed default grip 0.435. Plain and observed trials are paired (no action
changes). Compare legacy score, initial state, final state and SHA256 of qpos/qvel/ctrl
at every measure, plus per-rollout placement-only old/new, full legacy success and
collision/release. Observer sees evaluator-only geometry; no feedback to control.
No novel-body arm rollout; no category result, no trained weights, no new default.
Dev gate: all controls as expected, no initial penetration, exact legacy parity both
arms and complete finite dwell on executed retreats. Any disagreement in new vs
old placement score is reported, not tuned away; stop on integrity failure.
If dev passes, holdout all 12 seeds with identical configuration; report counts for
each control and arm, no selection. Preserve JSON rows + recompute summary.
