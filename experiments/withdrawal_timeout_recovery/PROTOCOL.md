# alpha.17 — bounded recovery after withdrawal source timeout
Base verified main 665c5d547a8645e4e1e93399250b1ef0cab6dc9a. alpha.16's negative result
(0b13557 remote) is not a code dependency. All simulation only, no default change.
Freeze before collecting dev/holdout. Paired two lanes: unchanged alpha.15 withdrawal,
and same physical prefix until original source timeout followed by at most one
re-observation and replan. Original alarm, stop/open, initial path, scoring horizon
and all prior protection unchanged. No changes for other stop reasons or denied plans.
Original target is original planned TCP XYZ, NOT another +60mm request.
Dev: (37,39),(48,50) mm, seeds6271000–6271003. Holdout (36,34),(42,43),(47,46),
(51,53),(56,57) mm, seeds6270100–6270111; box/native cylinder, 90/135/145/155/175/210g,
friction 1.0. Same deterministic alpha.14 channel: 20ms sample,40ms delay,
25% loss + bursts, force and gap noise. 96 and 720 contexts, all in denominator.
After timeout park measured joints. Two newest distinct eligible packets with source
strictly > stop, received by n-1, from original c.MONITOR/release/retreat, recent per
alpha.15; both <=.055N and aperture observation >=58mm; actual encoder >=60mm.
Require same 40ms settled joint criterion and instantaneous speed <=.25rad/s.
Any positively renewed force >.12N or actual opening <54mm after timeout permanently
stops. Missing alone never authorizes motion. No late/unsourced data accepted.
One new attempt. Original goal XYZ/yaw exact; require upward remainder >=3mm and
lateral discrepancy <=5mm. Straight remaining XYZ interpolated through 12 IK
waypoints. Duration at least 240ms, proportional to remaining 3D distance / original
vertical length times 650ms, no more than 650ms. Same speed<=1.5rad/s, joint margin
>=.005, static desk clearance>=2mm, sampled actual and command path preflight.
Require >=150ms scoring/settle reserve after second segment in unchanged horizon.
Deny insufficient time/short remainder/IK separately. Stop permanently if repeated
source timeout (>160ms source age), renewed force or opening drop; no third attempt.
Actual motion begins after first changed command; audit first and second segments
and true object contact/clearance as evaluator-only. No true pose or collision input.
Report paired strict, collision, high-load >2N, release failure, safe abort, safe losses/
gains, timeout subset and actual replan reasons. Natural holdout not stress-selected.
Synthetic tests check source-vs-arrival, exact goal, budget and repeat stop; if dev
has zero replan, separately archive labeled dev stress only, never alter holdout rule.
Previous alpha.15 clearance-only timeouts are diagnosis, not tuning. Frozen choice
unchanged even if no benefit. No adoption without fresh repeat and zero new risk.
