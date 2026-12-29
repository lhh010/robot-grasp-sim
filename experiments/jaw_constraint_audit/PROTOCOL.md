# alpha.20 — signed generalized jaw-contact attribution (observer only)

Base main 4d6191918329024645a92ecf7b07bf57ae7a6810. Original alpha.15 withdrawal
and alpha.14 immediate phase alarm under unchanged mixed sensor channel. Independent
alpha.19 diagnosed persistent contact despite +2 jaw command; no candidate controller.
Compare unchanged original (control) and observer with the same physical trajectory,
require exact equality of every original field and trajectory digest. No gate/force
changes, no replan combination, no hardware. SO-101 project-local parallel80 sliders,
not a vendor-native gripper.

Dev (40,42),(52,51) mm seeds6301000–6301003; holdout (39,37),(43,46),(48,49),
(54,56),(57,58) seeds6300100–6300111, box/native cylinder, six masses
90/135/145/155/175/210g, mu1.0. 96 +720 contexts; explicit complete-frame-0 gate
rejects both lanes without motion, retained in denominators. No replacement.
Separately replay the three exact alpha.19 diagnosed examples as historical
mechanism checks (not independent new evidence). No selection on holdout.

Instrument the innermost real arm.step, after all original command mutations,
immediately before and after mj_step, no mj_forward on live data. Verify actual
single-step implicitfast integrator (2ms): solve time, pre-step slider positions and
velocities separate from post-integration time and motion; cached contact and
constraint/actuator terms correspond to the solve. Sample every 20ms plus first
and last phase steps after alarm, during release and retreat even without alarm.
Original release score (post geometry plus same-solve force) remains unchanged.
Preserve exact release and terminal score measurements. Track why opening is low,
not merely aperture. Use actual model joint DOF addresses, positive opening axis,
generalized actuator/constraint/bias/passive/smooth forces, qacc, contact world
position/normal and local wrench, both jaw axes, actual commanded effort.
For each active mj contact group its constraint rows by efc_type/efc_id and project
J^T f via mj_mulJacTVec for sparse/dense support. Retain jaw-object, jaw-jaw,
jaw-desk, object-desk, other contact and non-contact constraint groups separately;
per-contact signed projection and local force, all-DOF reconciliation to cached
qfrc_constraint. No scalar subtraction of normal load from command. Test sign with
simple moving slide/contact and no-contact command controls under same integrator.
Do not claim exact mechanical cause from observed sign alone; distinguish contact
opposition from gravity/passive/actuator/joint limits and inertial coupling.
Fixed descriptive endpoint summaries, plus saturated-opening windows (ctrl>=1.999,
pre aperture<60mm) sampled, not continuous counts. Report release failures with
and without abort, no-window cases, contact projection signs and motion endpoints,
all ordinary strict/collision/high-load/safe scores. Record paired actual counts.
Freeze protocol/code/dev summary before holdout; no parameter tuning.

Before new holdout freeze, add offline contact-frame decomposition (no physics
changes): force on geom0 is minus, geom1 plus; normal and tangential world forces
dot each jaw slide's world axis. Confirm per-contact sum exactly matches signed
constraint-Jacobian projection (<1e-8 N), including reversed pair orientation.
Report both normal and tangential components for every sampled jaw/object contact.
Descriptive tangential-opposition dominance: signed tangential < -0.01 N and its
opposing magnitude exceeds that of the normal component; count any/both jaws
within the already fixed saturated-opening sample set. This is an analysis tag,
not a controller threshold. Historical check found tangential opposition in all
three prior no-window examples; fresh holdout remains unchanged and unexamined.
