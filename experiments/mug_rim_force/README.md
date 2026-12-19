# v0.30: SO-101 cup-rim support and toe-friction probe

The [v0.29 run](https://github.com/lhh010/robot-grasp-sim/tree/v029-so101-rim-contact)
showed that confirming contact near the rim did not imply a completed placement.
This paired MuJoCo comparison tests whether higher toe sliding friction alone
prevents airborne loss. It follows the reorganized project layout and ports only
the rim detector and its tests, not the previous archived results.

**Conditions.** Two development fixtures (5020100 and 5020101), then 12 fresh
fixed fixtures (5080100–5080111), each replayed in four modes. The existing
1× mug, learned adapt_15 action, symmetric Parallel80 simulation tool, planner,
force control and guard thresholds are unchanged. Centered body uses the
learned pick height; rim uses the v0.29 42 mm TCP and 49 mm place/release.
For the variant, only the distal finger boxes' sliding coefficient is set to
1.8; logged resolved toe–cup coefficients confirm 1.38 stock and 1.8 variant.
Neither a physical gripper nor a different material was tested.

| Fresh paired fixtures | Strict rim label | Clean upright placement | Airborne two-jaw loss |
| --- | ---: | ---: | ---: |
| Body, baseline friction | 0/12 | 11/12 | 1/12 |
| Body, higher friction | 0/12 | 11/12 | 1/12 |
| Rim target, baseline friction | 12/12 | 0/12 | 12/12 |
| Rim target, higher friction | 9/12 | 0/12 | 12/12 |

Rim-target drops occurred later in **12/12** paired trials (median +134 ms,
range +70 to +936 ms). Three stock losses were during carry; every higher-friction
loss was during the place descent. All rim-target trials nevertheless tripped
the damage guard; increasing friction alone did not rescue any placement and
also reduced upper-band contact validity. The strict rim label tracks the loaded
upper band in cup coordinates, including compliant face contacts, not a
separate rigid collider.

**Force audit.** At the 2 ms simulation step, log normal and tangential
world-Z forces on the cup, per jaw, using the contact frame and contact geom
ordering. Report observations over the 20 ms preceding first sustained
airborne two-jaw loss. Every rim-target trial in either friction condition had
at least one such frame with combined normal Z below -0.1 N, and at least one
loaded contact with modeled elliptic cone utilization at or above 0.98
(including rolling/torsion when present). These need not be the same frame.
The failed body control also had high utilization, but not that downward normal
threshold in the pre-loss window. The diagnostic does not establish causal
order or a predictor: the window is selected retrospectively around loss.
The result argues against treating friction alone as a fix. It does not rule
out interventions that change contact geometry or the way the cup is supported.

## Reproduce from the repository root

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
python -m robot_grasp.so101.mug_rim_force development --out replay/mug_rim_force
python -m robot_grasp.so101.mug_rim_force holdout --out replay/mug_rim_force
python -m unittest tests.test_mug_rim_force tests.test_mug_rim_contact tests.test_mug_support_transfer
```

Compare by seed, grasp target and friction override. Contact counts and
terminal causes are not expected to be bit-exact across simulator runtimes.
