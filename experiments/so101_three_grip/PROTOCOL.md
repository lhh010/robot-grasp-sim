# v0.96 — three causal late grip actions, new material parameter grid

Start main 103d7a8c10637f792552283c1d0ac5eef3afea9e (v0.95). SO-101 replacement
parallel tool, rigid boxes, v0.95 H13/D+7, cubic, 64mm, no default or exit changes.
All three actions start .60 N; keep .60 or at exactly end of first 100 ms
of lift choose .75/.85 N (applied next step). Actual action lanes, same
observation/path/reset/early physical prefix, exact post-switch drive.
Record contact parameters (fixed box/table 1.6; jaw/box configured), all
strict outcomes, peak, bilateral object normal integral (N*s, NOT damage),
actual closed-axis generalized drive integral. No material truth for decision.
Five predeclared mass/friction groups: 50g/1.6,65g/1.0,85g/1.3,100g/1.0,
115g/1.0. New shape+seed cohorts: dev (58,23,18),(55,28,21),(61,33,23),
(66,37,26) ×6071000–03; hold (57,24,20),(54,26,19),(62,31,22),
(67,35,24),(70,39,28) ×6070100–11. 16/60 scenes ×5 groups×3 actual lanes;
1,140 executions possible. No test selection, all refusals retained.
Causal shear 5 samples at 20,40,60,80,100 ms. Reuse v0.93 channel exactly:
only earliest 3 due by deadline, fixed per-context Gaussian bias/noise,
25% independent drop, no zero equivalence. Explicit simple rule: median
> .98 -> .85, > .735 -> .75, else .60; ideal uses last3, disturbed uses
available due packets, empty -> .85. No threshold fitting. Train softmax
regression on dev only: target is smallest action with strict and no high
load/finger-desk; otherwise choose minimum harm count then smallest if
no clean strict. Inputs availability, mean, median, std of received samples
+ visible depth top/span/anisotropy; no identity, seed, mass, friction,
future outcome or ideal late signal. 128 channel draws per dev context,
fixed training seed, 600 gradient steps, L2 .01, lr .12. Freeze model before
holdout. Empty packets fallback .85 also for learned. For evaluation
128 independent deterministic perturbations per actual context, matched
draws between rule and model. The outcomes are exact single-switch
trajectory lookup, not extra independent physics. Confirm actual online
rule+learned policy parity on the prespecified first heldout geometry and
first seed, all five domains, one canonical draw (draw0), re-executed
after frozen policy evaluation; compare complete results and prefix.
Report fixed actions/strict-only hindsight union, clean-strict union,
pair increments, peak/integral change and learned vs simple/fixed.
No claim of real damage or safety based on >2N; no default selection.
