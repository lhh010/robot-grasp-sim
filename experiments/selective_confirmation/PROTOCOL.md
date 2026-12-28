# alpha.16 — 搬运/放置因果选择性确认

Base main: 665c5d547a8645e4e1e93399250b1ef0cab6dc9a.
Physics simulation only; same RGB-D candidate, alpha.12 lift median protection,
alpha.14 phase detector and alpha.15 bounded withdrawal. Never change default.
Three matched physical lanes: base (lift protection only; carry alarm shadow),
immediate (alpha.15 stop/open + withdrawal), selective (identical exit upon confirmed alarm).
Any decision uses only delivered noisy finger normal forces and encoder opening,
source timestamps and commanded phase. Truth is evaluation only.

Dev: box and native cylinder; dimensions (36,37),(47,49) mm, seeds 6261000–6261003.
Holdout (35,33),(41,42),(46,45),(50,52),(55,56) mm, 6260100–6260111.
Each 90/135/145/155/175/210 g, friction 1.0. 96 dev, 720 holdout contexts.
These seeds/dimensions independent of earlier experiments. Same alpha.14 deterministic
20ms sensor, 40ms latency, 0.02N bias, 0.012N noise, 0.25mm noise, 25% packet loss plus bursts.
No change in downstream controller or scoring. Retain rejected contexts.

Prespecified candidate grid (development replay only): place or both monitored phases;
affirmative recovery either bilateral >0.06 N or one finger >0.15 N and other >0.035 N;
in all cases no current gap alarm and measured opening above frozen reference minus 3mm
if available. Candidate is only original bilateral alarm with no gap signal and matching
source/current phase. Urgent gap or boundary alarm is immediate. Max 40ms from arrival.
A newly delivered distinct post-candidate source packet in the same monitor phase may
cancel with affirmative recovery; missing/stale/nonmonitor is never evidence. If no
affirmative evidence, fire by 40ms or immediately on urgent gap or boundary.
After cancellation clear streaks; subsequent alarms independent. Fixed source times.
All variants share exact same prefix until original alarm. Choose on dev by zero
lost pre-collision alarms, then fewest successful contexts interrupted, then largest
timely count, then fewer delayed short-lead cases, then listed order. Even if none improve,
record the selected negative control; do not claim benefit. Candidate exact rule frozen
before holdout. Every eligible scene physically executes each lane; dev replay not
substitute for such execution. No holdout tuning. Report short (0–100ms) lead cases
separately; safety/new strict losses, release failure, high load >2N, safe exit with
same scoring, actual command/response timestamps and candidate cancel/timeout counts.
Holdout comparisons paired by complete scene key and shared prefix. No default adoption
without independent repeat and no new regressions.
