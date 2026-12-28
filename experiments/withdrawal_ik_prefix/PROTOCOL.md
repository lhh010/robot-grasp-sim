# alpha.18 — first withdrawal IK diagnostic and bounded lower endpoint
Base origin/main 4d6191918329024645a92ecf7b07bf57ae7a6810 includes alpha.16/17.
Simulation only; alpha.15 instantaneous stop/open + initial withdrawal reference,
unchanged timeout behavior (do not combine alpha.17 recovery).
New independent dev 38×40 and 49×48 mm, seeds6281000–6281003; holdout 37×35,
43×44,48×46,52×54,57×58 mm seeds6280100–6280111, box/native cylinder, six masses
90/135/145/155/175/210g, μ1.0. 96/720 contexts paired, all included.
Only when original first vertical path fails IK, replay from identical measured
start q/XYZ/yaw with original 12 increments and original solver, stop at first
failed waypoint. Record first failure index, XYZ, previous successful q,
position/orientation residual at last evaluated scratch IK state, joint margin;
160-step nonconvergence is not proof that pose physically impossible.
One candidate = longest already successfully solved prefix (same step spacing,
same yaw and Cartesian x/y); reject if prefix vertical length <20mm.
No additional IK seed search, no changes to original successful paths or other
denials; no extending target or weakening thresholds. Smooth same prefix over
original 325-step/650ms duration, original time reserve, 1.5rad/s/.005rad bounds,
same static preflight (desk >=2mm). Candidate is evaluated in both paired lanes
but only experimental lane executes. Source/encoder gating and fail-close timeout
remain identical to alpha.15. If original denied for anything other than IK, no
fallback. Do not re-calculate after motion. Report pure prior-clearance failure,
prior collision and all baseline safe denials separately; every pair strict,
collision, high-load >2N, release, safe exit, candidate admission, physical motion,
post-motion contact, clearance, and command/response. Dev then frozen holdout;
no test tuning, no default. Preserve true object information for evaluator only.
