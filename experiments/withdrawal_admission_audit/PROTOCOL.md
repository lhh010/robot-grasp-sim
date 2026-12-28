# alpha.19 — withdrawal admission and release attribution (observer only)

Base verified main 4d6191918329024645a92ecf7b07bf57ae7a6810. Alpha.18 independent
defe8f98 established that the 178 IK denials were near joint 4 upper limit; its
prefix motion did not improve safe exits. This experiment is a NEW physical cohort
on the original alpha.15 withdrawal, without alpha.17 recovery or alpha.18 prefix.
Hypothesis: no-window/time-budget and failed release may reflect insufficient
physical jaw opening, persistent contact, settled-arm conditions, lack of causal
packets, or simultaneous gate overlap. We distinguish these, not relax them.

96 dev contexts: (39,41),(50,49) mm, seeds 6291000–6291003.
720 holdout: (38,36),(44,45),(49,47),(53,55),(58,59) mm, seeds 6290100–6290111;
box/native cylinder, masses 90/135/145/155/175/210g, friction 1.0.
Both lanes run original alarm/immediate stop/open and original one-shot withdrawal;
observer only, all outcomes must be exactly identical including trajectory digest,
forces, planned path, timing and collision/score. No changes to defaults.
Channel unchanged: 20ms sample, 40ms latency, 25% loss plus bursts, noise/bias.
No selection or tuning on holdout; freeze source and dev result before collecting it.

Before each actual command while abort set and before first attempt, capture all
gates independently at physics step n (after n-1 physics). Run-length encode the
exact bitmask by consecutive steps: age >=200ms; 21 joint-history samples;
40ms net velocity <=.025rad/s; current velocity <=.25rad/s; aperture >=60mm;
remaining time >=800ms; two causal packets; both force <=.055N and both aperture
>=58mm. Packet windows strictly use source after alarm and arrival <=n-1,
age <=40 steps from delivery, allowed phase and keep bit. Separate pre-deadline
and post-deadline windows; original priority is physical gates, then time budget,
then packets. Verify exact first attempt and prior gate history against original.
Force and aperture packet bits are false for fewer than two packets, so also
report grouped packet gate separately; absence of packet is not evidence of contact.
At each new mask or 20ms collect measurements and two packet sources/arrivals.
Record post-step 20ms actual jaw aperture, positions/velocities, command effort,
true normal loads, desk load, object rise, and actual contact flags; at original
release endpoint and terminal store exact evaluator-only separation and summed
normal load. Original release score requires endpoint distance >1mm and summed
normal load <.01N. Terminal safety further requires final separation >=50mm,
stable rest and no collision. Terminal aperture is NOT finger-object separation.
No truth measurements feed control. Do not infer a jam from an opening value alone.

All contexts retained including no abort and rejection. Compare strict, collisions,
high load, release failure, safe exit; partition unsafe by withdrawal status and
flags. Report no-window missing gate combinations, earliest/longest intersection,
terminal release evidence and source freshness. Counterfactual gate counts only
diagnostic; not evidence that changing limits would be safe. No action candidate,
training or hardware test. Targeted tests cover masks, timing, release thresholds,
and archived exact paired parity; full suite compared against pristine main.
