# Collection exception: preserve rejects, not tune the policy
Initial frozen holdout collection stopped at "unexpected clean observation".
The frozen protocol explicitly retains rejects in denominators. The existing
guard requires complete frame 0 before any motion; that guard is unchanged.
The runner now archives a clean-observation rejection (reason, frame and depth
hash), both lanes execute zero arm trajectories. No attempt to recover/reselect
such cases, no geometry/seed replacement and no control or threshold change.
Resume only missing shards; existing atomic archives unchanged. No partial
holdout outcome analysis before this correction. The exact change is preserved as
rejection_bookkeeping.patch; reverse it to restore FROZEN.sha256 source hash.
Dev summary remains unchanged under re-read. Keep separate initial failure log.
