# Tier 0: cases with hand-computed answers

Each file is one instance (see `cloudsim_gym/instances.py`) plus the expected
outcome of one or more policies. Run them all with `python -m validation.tier0`.

## Timing model used in the hand calculations

The simulator decides only at placement windows, so the hand calculations use
its timing rather than continuous time:

- Every job arrives at t = 0. The first window is at t = `schedulingInterval`
  (10 s) and a placed job starts 0.01 s later (CloudSim's acknowledgement delay).
  The runner subtracts this offset (10.01 s), so the expected waits below count
  from the first window.
- `cpuSeconds: 0` leaves a 0.02 s CPU phase (the shortest CloudSim handles).
- A job arriving exactly at a window is queued for it, except at the first window: CloudSim runs events
  of equal time in the order they were scheduled, and the first window is scheduled before the arrivals
  (found by replaying the optimum in `validation.tier1`, check 5).
- A job's GPUs are freed a little after start + duration (0.14 s after the CPU
  phase and the run: the start delay and the copy of the GPU task's data to and
  from the GPU, see `validation/optimum.py`), and the next job can start only at
  the next window. Durations are therefore chosen as kW - 5
  (95, 5, ...): a job started at a window frees its GPUs just before window
  start + kW, so it **occupies exactly k windows**. A duration of exactly kW
  would occupy k + 1 windows, because the release comes just after the window.
- Makespan is checked on the window grid: the hand value M (end of the last
  occupied window, from the first window) must satisfy M - W < measured - offset <= M.

Every run also asserts that the allocation invariants (gang, capacity, disjoint
SMs) were checked at least once and never violated.
