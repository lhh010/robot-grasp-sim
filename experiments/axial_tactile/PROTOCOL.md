# Alpha.59 preregistered protocol (simulation only)

Question: fixed 0.95 N post-close, can signed vertical support on all simulated
finger-pad contacts improve mass screening compared with pad-normal and opening
alone? No control intervention, no true object state/mass or desk support input.
Use latest main 5d7bdfc, original closure/guard, separate observer-only branch.

First validate two mirrored static 135/155 g loads, positive pad-on-other
tangential convention (contact frame rows, positive force on geom[1]), and
two independent original/observer equal-run replay comparisons. Sample at
time0's cached solve after implicitfast step, aperture at time1. Aggregate BOTH
pad contacts without target identity; sum signed components before median.
Hands' vertical position is known kinematic feedback; backward finite difference
only at the 20-ms sample grid. No object coordinates or hidden desk force
in features. Estimated apparent mass = total vertical / max(2, g+acc).
It is not a mass sensor when support or relative movement exists.

Predeclare train (4 seeds × 5 geometries × 2 masses × 2 surfaces = 80),
dev (4×3×2×2=48), holdout (12×5×2×2=240) with separate new seed families
and geometries, actual physical matched friction runs, fixed modes.
Training original/1.15 surface, dev original/1.10, holdout original/1.20.
Independent matched acquisition streams: ideal, 40-ms additional delivery,
25% random loss and burst loss, normal .012 N noise +.02 N bias,
signed tangent .04 N (stress .08) plus independent per-pad .025 N bias
(stress .05), extra vertical-normal .02 N (stress .04), opening .25 mm noise,
acceleration .15 m/s² (stress .30). Synthetic noise, not calibrated hardware.
Ideal has no extra delay or loss; compare matched feature lanes within stream.
300 ms causal window, >=3 delivered packets all lanes, no early open/abort/stop,
at +200 and +400 ms. Train standardized 15-NN separately for ideal and delivered;
stress reuses delivered model. Normal median/IQR of opening + low/high pad normal;
tangent adds summed signed tangential and total vertical median/IQR; motion adds
wrist vertical velocity and acceleration median/IQR; compensated adds apparent
mass median/IQR. Dev zero-heavy-accept calibration for each lane (max vote
cutoff <=7, -1 accepts none); freeze source, dev + train, and model before holdout.
Primary gate at +400 ms requires zero heavy-as-light and strictly greater actual
light coverage than normal-only in BOTH delivered and independent stress
streams. Inspect all lanes without selecting from holdout. If none passes,
stop at dev, archive negative evidence, no holdout or action. If passes, test
the frozen model on 240 fresh holdout contexts without any adaptation.
Report heavy-as-light, light coverage, abstention/missing, per surface, physical
strict/collision/high/release; fixed drive outcomes are not delayed-switch outcomes.
