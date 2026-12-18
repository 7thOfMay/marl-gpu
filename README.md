# MARL-GPU-Scheduler · Thesis Project 064

**Multi-Agent Reinforcement Learning for GPU resource scheduling in AI hyperscale data centers.**

Reinforcement-learning agents written in Python (PyTorch, Gymnasium, PettingZoo) drive the **GPUCloudSim** simulator (CloudSim 7G with GPU extensions, Java) through **Py4J**. The goal is to replace hand-tuned scheduling heuristics (FCFS, Best-Fit, …) with **hierarchical MAPPO**, evaluated on real traces: Microsoft Philly (training jobs) and Alibaba GPU v2025 (inference services), alone and mixed.

```
 Python (marl/)                                   Java (modules/)
 ┌──────────────────────────────┐   Py4J    ┌────────────────────────────────────┐
 │ MAPPO trainer · BC           │  byte[]   │ CloudSimGymEnv (Py4J entry point)  │
 │ GpuClusterMAEnv (PettingZoo) │ ◄───────► │ RLGpuDatacenter: window + queue    │
 │ CloudSimGpuEnv (Gymnasium)   │           │ GPUCloudSim: hosts, vGPUs          │
 └──────────────────────────────┘           └────────────────────────────────────┘
```

## Contents

1. [Highlights](#highlights)
2. [Preliminary results](#preliminary-results)
3. [Repository layout](#repository-layout)
4. [Installation](#installation)
5. [Data](#data)
6. [Running](#running)
7. [Validation](#validation)
8. [Simulation environment](#simulation-environment)
9. [Multi-agent RL](#multi-agent-rl)
10. [Technical notes](#technical-notes)
11. [Not in this repository](#not-in-this-repository)
12. [Built on GPUCloudSim](#built-on-gpucloudsim)
13. [References](#references)

## Highlights

- **Python ↔ CloudSim bridge.** CloudSim is event-driven and has no `reset()/step()` loop. The bridge reuses GPUCloudSim's existing *placement window*: every window with waiting jobs is one step of the RL environment. It runs at about 500–2,000 decisions per second.
- **Gang scheduling.** A multi-GPU job is placed on a single host all at once, or not at all.
- **Job priority.** Each job has a priority weight, seen by the agents and used in the reward and the score; makespan is reported too.
- **A GPUCloudSim bug fix.** `VgpuSchedulerSpaceShared.isSuitable` checks SMs by index instead of checking the free SMs, so each pGPU could hold only one vGPU. The fix is a subclass, `PartitionedVgpuScheduler`; the core code is untouched.
- **MARL.** A multi-agent environment with two coordination schemes (claim and auction), MAPPO with a centralized critic, behavior cloning from heuristics, and BC regularization during fine-tuning.
- **Dashboard.** Three screens (training monitor, baseline comparison, run details), generated automatically from experiment results.

## Preliminary results

Setup: Philly trace, a simulated cluster of 16 hosts × 8 pGPUs, 4 agents, 4-hour slices. Every job has a priority (0.5 low, 1 normal, 2 high). **Score** is the priority-weighted mean waiting time (seconds) over all jobs; a rejected job (waited more than 24 h) counts as 24 h. Lower is better.
- **Validation:** 8 slices from 20–30 Nov 2017 at load 1.0, measured during training.
- **Test:** 20 slices from December 2017, never used for training or checkpoint selection; MAPPO runs 2 seeds per slice; several effective loads.

| Policy | Validation | Test, load 0.8 | 1.0 | 1.3 | 1.6 |
|---|---|---|---|---|---|
| WSJF-BestFit | 247 | 59 | 101 | **195** | **257** |
| SJF-BestFit | 259 | 59 | 101 | 200 | 263 |
| Priority-BestFit | – | 59 | 100 | 206 | 277 |
| BestFit | 343 | 59 | 101 | 225 | 350 |
| FCFS | – | 59 | 119 | 381 | 464 |
| **MAPPO** (BC from WSJF-BestFit → PPO + BC reg.) | **235** | 78 | 145 | 375 | 468 |
| BC | 365 | 84 | 143 | 437 | 496 |

At load 1.3, the makespan is 13.2 h for MAPPO and 12.3–12.4 h for the heuristics; high-priority jobs wait 160 s with Priority-BestFit, 229 s with BestFit and 338 s with MAPPO.

**Interpretation:**
- **Validation:** MAPPO beats BestFit by 31% and WSJF-BestFit by 5%.
- **December test:** MAPPO **loses at every load**. At load 1.3 it loses to BestFit on 19 of 20 slices (Wilcoxon, p < 0.001).
- **Causes** (found with dashboard D3, on the most congested test slice):
  - the policy makes 78% of 8-GPU jobs wait even when a host has room (BestFit: 18%), so GPU utilization drops from 67.8% to 45.6% and the makespan grows from 16.2 h to 24.1 h;
  - the Philly workload shifts from month to month: in December, 91% of the GPU work is in long jobs, versus 74% in the training set.
- On a training-only workload, WSJF/SJF ordering is close to the best a scheduler can do, which leaves little room for a learned policy.

**Mixed workload** (test, priority-weighted score in seconds; MAPPO trained on the mixed workload):

| Scenario | Load | WSJF-BestFit | BestFit | RandomValid | MAPPO | MAPPO wins vs BestFit / WSJF (of 20) |
|---|---|---|---|---|---|---|
| Mixed | 1.3 | **533** | 639 | 693 | 611 | 10 / 3 |
| Mixed | 1.6 | 1,963 | 2,714 | 2,011 | **1,861** | 18 / 8 |

- **Mixed:** inference jobs (1 GPU, high priority) and training jobs (up to 8 GPUs on one host) conflict: packing leaves whole hosts for big jobs but makes inference wait, spreading does the opposite. This is the one scenario where MAPPO beats the heuristics on the test set (load 1.6: −31% vs BestFit, −5% vs WSJF-BestFit). The BC actor alone scores 1,789 s there.
- At loads 0.8 and 1.0, the heuristics are close to one another and MAPPO is worse in both scenarios.

**Next steps:**
1. Train on a wider range of workloads (shares of inference, loads) to close the validation–test gap.
2. Scalability at 16, 32 and 64 hosts, including one agent per node.
3. Move to **hierarchical MAPPO**: a global agent picks a pool, a local agent picks the GPU.

## Repository layout

```
modules/cloudsim/                 GPUCloudSim (CloudSim 7.0.1 + GPU extension)
modules/cloudsim-examples/        original CloudSim and GPUCloudSim examples
modules/cloudsim-gym/             Py4J environment for RL (new)
  RLGpuDatacenter                 placement window + queue, calls the agent every window
  CloudSimGymEnv                  Py4J entry point: reset, step, spec, loadJobs, set
  ClusterFactory, Workload, Job   builds A16 clusters, job → VM + vGPUs
  PartitionedVgpuScheduler        the isSuitable bug fix
  InvariantChecker                gang, capacity and disjoint-SM invariants, checked after every event
  GymServer                       standalone JVM (for debugging)
marl/
  cloudsim_gym/env.py             CloudSimGpuEnv (Gymnasium)
  cloudsim_gym/marl_env.py        GpuClusterMAEnv (PettingZoo), claim / auction coordinators
  cloudsim_gym/capacity.py        capacity bookkeeping within one window
  cloudsim_gym/baselines.py       FCFS, FirstFit, BestFit, SJF-BestFit, Priority-BestFit, WSJF-BestFit, WorstFit, RandomValid,
                                  PABFD, WSJF-StrandFit
  cloudsim_gym/traces/            Philly (training) and Alibaba 2025 (inference) trace loaders
  cloudsim_gym/instances.py       hand-written instances (YAML) for the validation cases
  mappo/                          model, train, bc, evaluate, sweep, workload, vec_env
  dashboard/                      build.py, template.html, trace_run.py
  experiments/philly_baselines.py
  validation/tier0/               cases with hand-computed answers (YAML) and their timing model
  validation/tier0.py             runs them: [PASS]/[FAIL] per check, exit code 1 on failure
  validation/invariants.py        invariant sweep over many synthetic episodes
  validation/smith.py             one host, all jobs at t=0: every policy vs Smith's-rule optimum
  validation/one_gpu.py           1-GPU jobs: policies differing only in host choice must coincide
  validation/reward_identity.py   the undiscounted return is minus the weighted wait, up to a constant
  validation/optimum.py           window-grid model of the simulator, CP-SAT and brute-force optimum
  validation/tier1.py             tier 1: exact optimum, simulator schedules and replayed optimum vs the model
  validation/tier2.py             tier 2: Philly slices, ratio of each policy to CP-SAT and its lower bound
  validation/learned.py           MAPPO / BC checkpoints as policies in tiers 1-2
  validation/algorithms.py        baselines vs reference implementations; masks, auction, GAE, PPO loss, BC targets
  validation/learnability.py      the trainer on small instances with a known optimum
  validation/queueing.py          M/M/1 and M/M/c against an exact FCFS recursion and queueing formulas
  validation/tier3.py             tier 3: the report's experiments on many slices, with CIs and paired tests
  validation/energy.py            the simulator's energy against the power formulas, recomputed from the schedule
  cloudsim_gym/traces/models.py   survey of LLM inference / training tasks on an A16 pGPU (roofline, datasheet)
  cloudsim_gym/traces/openb.py    Alibaba GPU-sharing trace v2023: jobs asking for a share of a GPU, LLM token rates
  experiments/energy.py           energy vs waiting time of every policy, always-on and power-saving
  experiments/sharing.py          no-share vs share on the same jobs: wait, energy, tokens per minute
  experiments/per_server.py       one agent per server (IPPO, MAPPO) on 16-64 hosts
  experiments/burst.py            arrival bursts (x2, x4, x8 in one hour) on the mixed test slices
  experiments/multi_objective.py  reward weights for waiting time, utilization and energy (--wait/util/energy-weight)
  experiments/power_of_d.py       decentralized power-of-d placement on CloudSim, one agent per server, N = 4 ... 256
  experiments/temporal.py         time scale: window length W = 10 ... 120 s, 4 h against 24 h slices
  tests/                          the tier-0 cases as pytest tests
```

## Installation

Requirements: **Java 21 or newer**, Maven 3.9, Python 3.11 or newer.

```bash
# 1. Build the Java side: produces modules/cloudsim-gym/target/cloudsim-gym-7.0.1-jar-with-dependencies.jar
mvn -q -DskipTests install

# 2. Python environment (Linux/macOS: use .venv/bin/python instead of .venv/Scripts/python)
cd marl
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-train.txt   # requirements.txt alone: validation only, no torch

# 3. If the default java is older than 21, point to a JDK 21+
export CLOUDSIM_JAVA="/c/Program Files/Java/jdk-23/bin/java.exe"
```

- `py4j` must be exactly 0.10.9.9, matching the dependency in `modules/cloudsim-gym/pom.xml`.
- Python looks for `java` in `CLOUDSIM_JAVA`, then `JAVA_HOME`, then `PATH`.

### Docker

The image builds the jar (Maven, Java 21) and installs the pinned Python packages, so neither is needed on the host. One container holds both sides: each environment launches its own JVM through Py4J.

```bash
docker compose build                                   # TRAIN=0 docker compose build: validation only (~0.6 GB instead of ~2 GB)
docker compose run --rm marl                           # tier-0 validation
docker compose run --rm marl python -m pytest -q tests
docker compose run --rm marl python -m mappo.train --iters 400 --workers 4 --name run1
```

- Commands run in `marl/` inside the container; `marl/data/` and `marl/runs/` are mounted from the host, so the traces are prepared once (see [Data](#data)) and results stay on the host.
- torch is the CPU build. The JVM may use up to half of the container's memory (`JAVA_TOOL_OPTIONS` in `docker-compose.yml`).
- `dashboard.panels` needs a local Chrome and runs on the host only.

## Data

The repository contains no trace data. Run the commands below in `marl/`; they write to `marl/data/`.

**Philly** (https://github.com/msr-fiddle/philly-traces):
- The data is 1.06 GB and stored with Git LFS.
- The zip from the "Download ZIP" button does **not** contain the data, only a 135-byte LFS pointer.
- If the download is interrupted (curl error 18), rerun the same `curl` command; `-C -` resumes where it stopped.

```bash
mkdir -p data/raw
curl -L -C - -o data/raw/trace-data.tar.gz https://media.githubusercontent.com/media/msr-fiddle/philly-traces/master/trace-data.tar.gz
sha256sum data/raw/trace-data.tar.gz   # 2037ccf63a725a02be718b0e1aeee6142c90b7f62d0d849295120e9f6ba13d2c
# ~15 s: reads cluster_job_log from the archive (without extracting 6.6 GB), one row per job
.venv/Scripts/python -m cloudsim_gym.traces.philly prepare data/raw/trace-data.tar.gz data/philly_jobs.csv
```

**Alibaba GPU v2023** (same repository, folder `cluster-trace-gpu-v2023`): GPU-sharing tasks (ATC'23). Copy `csv/openb_pod_list_default.csv` to `data/openb_pod_list_default.csv`; `experiments.sharing` and `experiments.power_of_d` read it.

**Alibaba GPU v2025** (https://github.com/alibaba/clusterdata, folder `cluster-trace-gpu-v2025`, included in that repository's zip): 31 days of online DLRM inference (NSDI'25). Take `disaggregated_DLRM_trace.csv` (2 MB), then run:

```bash
.venv/Scripts/python -m cloudsim_gym.traces.alibaba2025 prepare <path>/disaggregated_DLRM_trace.csv data/alibaba2025_inference.csv
```

## Running

Run every command in `marl/`. Results, checkpoints and logs go to `marl/runs/`.

```bash
# Quick check of the environment with Gymnasium's API checker
.venv/Scripts/python -W ignore -c "from gymnasium.utils.env_checker import check_env; from cloudsim_gym import CloudSimGpuEnv; e = CloudSimGpuEnv(); check_env(e); e.close(); print('ok')"

# Baselines on a Philly slice (the host count is chosen so that the load ≈ --load)
.venv/Scripts/python -W ignore experiments/philly_baselines.py --start 2017-10-02 --days 3 --load 0.9

# Training: behavior cloning from WSJF-BestFit, then MAPPO fine-tuning (auction scheme)
.venv/Scripts/python -W ignore -u -m mappo.bc --name bc_prio --coord auction --teacher WSJF-BestFit --episodes 60 --epochs 30
.venv/Scripts/python -W ignore -u -m mappo.train --name ftbc_prio --coord auction --init runs/bc_prio/best.pt \
    --teacher WSJF-BestFit --bc 1.0 --bc-decay 0.995 --critic-warmup 10 --lr 1e-4 --ent 0.001 --clip 0.1 \
    --iters 250 --workers 4 --eval-every 10

# Evaluation on the test set (20 December slices) at several loads
.venv/Scripts/python -W ignore -m mappo.sweep runs/ftbc_prio/best.pt runs/bc_prio/best.pt --loads 0.8 1.0 1.3 1.6 --out sweep_priority.json
# A larger cluster: the actor does not depend on the number of hosts
.venv/Scripts/python -W ignore -m mappo.evaluate runs/ftbc_prio/best.pt --hosts 32 --hosts-per-agent 4

# Dashboard: record one run in detail, then build marl/dashboard/dashboard.html
.venv/Scripts/python -W ignore -m dashboard.trace_run runs/ftbc_prio/best.pt --load 1.3
.venv/Scripts/python -m dashboard.build
```

**Dashboard:** open `dashboard.html` directly in a browser; no server needed.
- Append `#d1`, `#d2` or `#d3` to the URL to open a screen directly.
- Append `.light` or `.dark` to force a theme, e.g. `dashboard.html#d2.light`.

**Using the environment from code:**

```python
from cloudsim_gym import CloudSimGpuEnv
from cloudsim_gym.baselines import BestFit

env = CloudSimGpuEnv(config={"numHosts": 4, "numJobs": 300, "meanInterarrival": 15})
policy = BestFit(env)
obs, info = env.reset(seed=42)
done = False
while not done:
    obs, reward, done, truncated, info = env.step(policy(obs))
print(info["episode_stats"])   # avg_wait, avg_jct, avg_gpu_util, makespan, energy_j, ...
env.close()
```

To use a trace instead of the synthetic workload, pass `CloudSimGpuEnv(jobs=table)`, where `table` has shape `(N, 8)` with columns `[arrival_s, num_gpus, sms, mem_mb, duration_s, priority, cpu_cores, ram_mb]`; `sms` and `mem_mb` are per GPU, `cpu_cores` and `ram_mb` are the whole job's VM. A `(N, 6)` table gets 4 cores and 16 GB of RAM per GPU (`cloudsim_gym.env.with_resources`), and a `(N, 5)` table also gives every job priority 1.

## Validation

Run before any experiment; a red check invalidates every result built on top of it. Run in `marl/`:

```bash
.venv/Scripts/python -W ignore -m validation.tier0        # 6 hand-checked cases, 14 runs
.venv/Scripts/python -W ignore -m validation.invariants   # 9 policies x 5 seeds, invariants after every event
.venv/Scripts/python -W ignore -m validation.smith        # degenerate case with a known optimum (Smith's rule)
.venv/Scripts/python -W ignore -m validation.one_gpu      # 1-GPU jobs: host choice must not matter
.venv/Scripts/python -W ignore -m validation.tier1        # 2 hosts x 4 GPUs, 5-8 jobs: brute force = CP-SAT optimum, policies vs it
.venv/Scripts/python -W ignore -m validation.tier2        # Philly slices of 50-200 jobs vs CP-SAT (needs data/philly_jobs.csv)
# tier1/tier2 also run runs/ftbc_prio/best.pt (MAPPO) and runs/bc_prio/best.pt (BC) when present (needs torch);
# --checkpoints NAME=path ... picks others, --checkpoints with no value runs the baselines only
.venv/Scripts/python -W ignore -m validation.reward_identity  # return = -(weighted wait) + constant
.venv/Scripts/python -W ignore -m validation.algorithms   # baselines vs their definitions, MAPPO parts (mask, auction, GAE, PPO)
.venv/Scripts/python -W ignore -m validation.learnability # PPO on small instances with a known optimum (~15 min)
.venv/Scripts/python -W ignore -m validation.queueing     # M/M/1, M/M/c: exact FCFS recursion and Erlang C / Pollaczek-Khinchine
.venv/Scripts/python -W ignore -m validation.tier3        # the report's setting on 60 slices per cell: CIs, Wilcoxon (~2 h)
.venv/Scripts/python -W ignore -m validation.energy       # energy = power formulas recomputed from the schedule (48 episodes)
.venv/Scripts/python -m pytest tests -q                   # the tier-0 cases, the solvers, the algorithm checks and power-of-d as pytest tests
```

- **Tier 0** (`validation/tier0/*.yaml`): one or two hosts and 2–5 jobs, with answers computed by hand: queue order (FCFS vs SJF), weights (WSJF vs SJF), fragmentation (BestFit vs WorstFit), the gang invariant (a 5-GPU job on 4-GPU hosts), the capacity invariant, and two vGPUs sharing one pGPU (the regression test of the `isSuitable` fix, plus the original scheduler's behavior). `validation/tier0/README.md` gives the timing model the hand calculations use.
- **Invariants:** after every placement, refused placement, release and window, `InvariantChecker` checks that every vGPU of a running job is on the job's host (gang), that CPU, RAM, SMs and memory fit (capacity), and that the SM sets of the vGPUs are disjoint and match the busy SMs (no leak). The counts are in `episode_stats["invariants"]`. Last sweep: 45 runs, 75,603 checks, 0 violations. The checks cost about 13% of the throughput; `checkInvariants: 0` turns them off.
- **Smith's rule** (`validation/smith.py`): one host, whole-host jobs released at t = 0, where ordering by duration / weight is optimal. On random instances it checks that brute force finds nothing better, that every policy's waits match the window timing model, that no policy beats the optimum, and that the placement-only policies coincide. WSJF-BestFit reaches the optimum on 18 of 20 instances; on the other two, deciding at windows costs 1.2–1.4 s.
- **1-GPU jobs** (`validation/one_gpu.py`): the six policies that keep arrival order give identical waits, job by job; only SJF and WSJF differ. This is the reason the inference column of the results has ties.
- **Reward identity** (`validation/reward_identity.py`): with no rejection, −W·K·Σr equals Σ w_j (wait_j − δ_j − 0.01), where δ_j (arrival to the first window) depends only on the arrival time. Maximizing the undiscounted return is therefore exactly minimizing the score; 15/15 episodes match.
- **Algorithms** (`validation/algorithms.py`): every baseline takes exactly the decisions of a reference written from its definition, on 5,000 random and 2,488 recorded Philly windows; no baseline over-commits a host, and all but FCFS leave no fitting job deferred. For MAPPO: masked pairs have probability exactly 0, the auction combines the agents' scores as specified, the coordinator places a job iff it still fits, behaviour-cloning targets reproduce the teacher's placements, GAE equals its definition, the clipped surrogate has PPO's gradient, and the update recomputes the stored log-probabilities exactly. 41/41.
- **Learnability** (`validation/learnability.py`): PPO from scratch improves on 6/6 small instances but reaches the optimum on 2/6 (the queue order is a local optimum Smith's order is hard to reach from). Cloned from WSJF and trained by PPO alone, the actor keeps the optimum in 9/9 runs with the report's fine-tuning settings (lr 1e-4, clip 0.1) and loses it in 9/9 with lr 1e-3, 6 of them collapsing to placing no job at all.
- **Queueing theory** (`validation/queueing.py`): 1-GPU Poisson jobs with exponential run times under FCFS. Every one of 1.2 million jobs starts at the window an FCFS recursion on the grid gives it (10 a window late, behind a release GpuDatacenter noticed up to 0.03 s late), and the mean waits match Pollaczek–Khinchine (M/M/1) and Erlang C (M/M/8, M/M/16 on 4 hosts) within their 95% intervals. This check found two simulator facts the smaller tiers had missed: the GPUs are released 0.140 s after the run, not 0.03 s (the GPU task's 1,024 MB are copied in and out over PCIe 3.0 x16), and a GPU run of 0.01 s or less never ends, so `ClusterFactory` now raises it to 0.02 s. Neither changes a published number: trace jobs last at least 1 s, and no tier-1/2 job's occupancy changes.
- **Energy** (`validation/energy.py`): GPUCloudSim adds P(t)·Δ every scheduling interval, with 118 W + 515 W × (cores held / 80) per host and 12.5 W + 50 W × (busy SMs / 10) per A16 pGPU. Recomputed from the placements, start and finish times, the formula matches the simulator on 48/48 episodes, with idle hosts powered or off (`powerSaving`) and idle pGPUs powered or gated (`gpuPowerGate`). A GPU task's SMs compute between two 0.065 s PCIe copies.
- **Tier 3** (`validation/tier3.py`): the report's setting on 60 test slices per workload and load (1.0, 1.3, 1.6), with bootstrap intervals and Wilcoxon tests. MAPPO is worse than WSJF-BestFit on training workloads at every load (p < 1e-10); on the mixed workload it beats BestFit at loads 1.3 and 1.6 (−153 s and −711 s, p < 0.01) and is level with WSJF-BestFit (difference within ±125 s, not significant), at a lower GPU utilization.

## Simulation environment

| Component | Value |
|---|---|
| Host | Dual Xeon 8380 with `cardsPerHost` × NVIDIA A16 (each card: 4 pGPUs × 10 SMs, 16 GB) |
| Job | 1 VM (its own CPU cores and RAM, or 4 cores and 16 GB per GPU) + N vGPUs (space-shared: each owns its SMs and memory) + N GPU tasks in parallel; a job ends when its last task ends |
| Synthetic workload | Poisson arrivals; profiles 2 SM/4 GB (50%), 5 SM/8 GB (30%), 10 SM/16 GB (20%); log-uniform durations of 60–1,800 s |
| Decision epoch | Every `placementWindow` seconds (default 10) while jobs are waiting |
| Job priority | A weight per job: 0.5 (low), 1 (normal) or 2 (high); it weighs the job's waiting time in the reward and in the score |
| Observation | `hosts (H×5)`, `queue (K×7)` (including the job's priority), `mask (K×H)`, `stats (15)`; the mask is 1 when **all** of a job's vGPUs and its VM's CPU and RAM fit on the host. Two more arrays, `host_ram (H)` and `demand (K×2)` (CPU and RAM of each queued job), are not agent features: the baselines use them to track CPU and RAM within a window |
| Action | `MultiDiscrete([H+2]*K)`: host `0..H-1`, `H` = wait, `H+1` = reject |
| Reward | −(priority-weighted waiting time accrued in the window) / (window · K) − 10 · rejected jobs; summed over an episode, this is minus the total weighted waiting time |
| Termination | When every job has finished or been rejected; a job waiting longer than `maxWait` is rejected |

Configuration keys (see `GymConfig.java`): `numHosts`, `cardsPerHost`, `numJobs`, `meanInterarrival`, `minDuration`, `maxDuration`, `placementWindow`, `queueSize`, `maxWait`, `schedulingInterval`, `seed`, `quiet`, and for validation:
- `cpuSeconds` (default 1): CPU phase of a job before its GPU task. 0 is raised to 0.02 s: a CPU phase shorter than CloudSim's minimum time between events (0.01 s) never ends, so the job never starts its GPU task.
- `pgpusPerCard` (default 4): pGPUs per A16 card, 1–4, for hosts of 1–3 GPUs.
- `allowOversize` (default 0): accept jobs asking more GPUs than a host has; they are never placed and are rejected after `maxWait`.
- `partitionedVgpu` (default 1): 0 restores GPUCloudSim's original vGPU scheduler and its `isSuitable` bug.
- `checkInvariants` (default 1): check the allocation invariants after every event.

`CloudSimGymEnv.placements()` returns each placement (job, time, host, pGPU of each vGPU) as JSON.

**The Philly trace in the environment:**
- Each Philly GPU becomes one whole A16 pGPU.
- With `--cards 2`, each host has 8 pGPUs, like Philly's 8-GPU servers.
- 1-, 2-, 4- and 8-GPU jobs are gang-scheduled on one host.
- Jobs with 16 or more GPUs span several servers and are dropped. They are about 0.6% of the jobs but 7.7% of the GPU-hours.
- Philly records no priority, so each job gets a level from a hash of its job id: low 0.5 (30%), normal 1 (50%), high 2 (20%).

**Workload scenarios** (`--workload` of `mappo.bc`, `mappo.train`, `mappo.sweep`, `mappo.evaluate`):
- `training`: Philly slices only.
- `mixed`: a Philly slice plus inference jobs spread over the same span; inference brings `--inference-share` (default 0.3) of the target load. When a Philly slice is too light to reach its share, inference jobs make up the difference, so the total load stays on target.
- `inference`: Alibaba 2025 inference jobs only. Every job takes 1 GPU, so the host choice does not matter; only the queue order does.
- Inference jobs come from the Alibaba 2025 GPU instances: each of the 4,263 instances created during the trace becomes a 1-GPU job with priority 2 (latency-sensitive) and the instance's own CPU and RAM request (median 8 cores, 40 GB; rerun `traces.alibaba2025 prepare` on a CSV prepared before these columns existed); its run time is deletion − scheduling time, censored at the trace end for the 24.5% still alive, and capped at 12 h. The 31 days are split by time: train days 0–21, validation 21–24, test 24–31.

## Multi-agent RL

**Agents and coordination:**
- Each agent manages `hosts_per_agent` hosts.
- Every window, an agent sees its own hosts, the first K jobs in the queue and a summary of the other groups.
- Two coordination schemes (the `coord` option):
  - **claim:** for each job, an agent picks one of its hosts or abstains. The coordinator gives the job to a claiming agent whose host still has room. *Problem:* when a job fits hosts of several groups, an agent cannot tell whether it is the group that should take it, so claims become random.
  - **auction:** each agent scores (bids on) its own hosts. The coordinator combines every agent's bids and a "wait" score into one distribution per job. This coordinates clearly better.

**MAPPO:**
- The actor shares its parameters across agents and scores every (job, host) pair, so it does not depend on the number of hosts or agents.
- A centralized critic sees the global state.
- All agents share one reward.
- Training uses clipped PPO, GAE and value normalization.
- Training from scratch does not converge, so the procedure is behavior cloning from WSJF-BestFit, then MAPPO fine-tuning with a decaying BC regularization term.

**Evaluation:**
- Philly slices are split by time: training 1 Oct–20 Nov 2017, validation 20 Nov–1 Dec, test December.
- Each slice's arrival times are rescaled to a target *effective load*: the GPU work that falls inside the arrival window, divided by (window length × number of pGPUs).
- The baseline to beat is **WSJF-BestFit** (weighted shortest job first, Smith's rule), because it uses job durations and priorities, which the agents also observe.

**Next design: hierarchical MAPPO** (following Jayanetti et al., TPDS 2024):
- A global agent picks a pool; a local agent picks the GPU within the pool.
- The global agent's reward includes the local agent's reward.
- Each agent's critic receives only information from its local neighborhood.

## After the advisor's feedback

The advisor asked for energy as a criterion, GPU sharing (the leftover capacity of each GPU) with tokens per minute, a survey of the models such a data center hosts, agents working per server, and many agents. Results (details and Vietnamese write-up in `docs/`, not in this repository):

- **Energy** (`experiments.energy`, 16 hosts, load 1.3): with every host always on, energy is static power × makespan plus a fixed amount of work, so policies differ only through the makespan. With idle hosts off and idle pGPUs gated, energy falls 32–34% (training) and 12–16% (mixed); WSJF-BestFit has both the lowest wait and the lowest energy, MAPPO uses 3–5% more (p < 0.001). Each run also reports the SLA violation rate (a job rejected or waiting longer than max(120 s, its run time)) and ESV = kWh x that rate; WSJF-BestFit has the lowest ESV. The power-aware baseline PABFD (largest job first, on the host whose power grows least) saves no energy over BestFit: with this linear power model, packing already avoids waking hosts.
- **Survey** (`cloudsim_gym.traces.models`): 0.5–3B models need 2–6 of a pGPU's 10 SMs to serve 50 tokens/s; 7–14B models fit in INT8/INT4.
- **Sharing** (`experiments.sharing`, Alibaba 2023 tasks with their GPU share, CPU and RAM; 44% of 1-GPU tasks ask for part of a GPU): at load ≥ 1.0, giving each job its share instead of whole pGPUs cuts the weighted wait by 18–36% and energy by 6–7%, and raises tokens per minute by 1–5%. The gain is capped by the CPU: a 1-GPU task asks for 10 cores (median), and while sharing, a fifth of the hosts have run out of cores with two or more GPUs' worth of SMs left (the fragmentation Prism, NSDI'25, describes). With the jobs' CPU set to the old fixed 4 cores per GPU the same experiment gave 40–75%.
- **Per-server agents** (`experiments.per_server`): one agent per host, with a decentralized critic (`--critic local`, IPPO) or MAPPO's, does not beat WSJF-BestFit on the test slices (16 hosts: +64 s for IPPO); IPPO matches or beats MAPPO, and every actor, trained on 16 hosts, falls further behind on larger clusters (64 hosts: +200 to +303 s). Training on 16, 32 and 64 hosts in turn (`mappo.train --train-hosts 16 32 64`, IPPO-multi) does not close the gap: all three seeds wait longer than IPPO-server on every size (mean of the seeds +50, +60 and +250 s on 16, 32 and 64 hosts; at 64 hosts no seed wins a single slice). The report's actor run as a single agent for the whole cluster (`MAPPO-N1`, N = 1), which only changes the auction's wait score, beats its own N = H/4 run on 16 and 32 hosts (11/15 and 14/15 slices) but loses on 64 hosts, and never beats WSJF-BestFit: on 16 hosts its mean is 11 s lower (p = 0.93) only because it leaves a few jobs waiting for hours on 4 slices (makespan +2.5 to +10.6 h).
- **Stranded GPUs** (`experiments.sharing --policies WSJF-BestFit WSJF-StrandFit`, after Prism and FGD): WSJF-StrandFit keeps the WSJF order but avoids hosts that would be left with free SMs and too little CPU or RAM for the smallest queued job. It does not lift the CPU bottleneck of sharing: level with WSJF-BestFit without sharing, 7% worse with sharing at loads 1.2-1.4 (p = 0.004 at 1.4, 10 slices). The CPU limit is one of capacity, not of placement.
- **Multi-objective reward** (`experiments.multi_objective`, mixed, load 1.3, idle hosts off, 15 slices): actors trained with reward weights (wait, util, energy) = (1, 0, 0), (1, 1, 1) and (1, 0, 3) do not differ significantly in waiting time, energy or SLA violations; all six policies use 135.5-137.3 kWh, since with a linear power model a placement can only save the idle power of hosts kept on. WSJF-BestFit stays ahead on wait, energy and SLA (p < 0.001 against MAPPO-wait).

- **Power-of-d** (`experiments.power_of_d`, CloudSim, one agent per server, N = 4 ... 256, 5 slices each): every job asks 4 random servers that score it from their own state and a mean-field summary; no agent sees the whole cluster. The decentralized scorers always wait longer than the central WSJF-BestFit, and the gap grows with N (best scorer 1.07-1.19x for N <= 16, 1.4-1.7x for N = 32-256). Asking 4 servers always beats asking one at random; among the 4-choice scorers the differences are not significant with 5 slices. At N = 256 every policy waits 3-4x longer, the 64-slot window becoming the bottleneck. With `--d 2 4 8` (N = 4, 16, 64): at N = 4 the choice of d hardly matters (best scorer 542-555 s), while at N = 64 asking more servers helps (d = 2, 4, 8: 426, 386, 327 s; WSJF-BestFit 232 s), so d should grow with N.
- **Window and horizon** (`experiments.temporal`, mixed slices, load 1.3, 15 slices per cell): a shorter window lowers the waits of both heuristics (60 s -> 10 s: WSJF-BestFit -9%, BestFit -10%, p <= 0.015; MAPPO -6%, not significant), while 120 s costs +21% to +47%. On 24 h slices the backlog grows all day; WSJF-BestFit copes best and MAPPO, trained on 4 h slices at W = 60 s, waits 86% longer.

- **Bursts** (`experiments.burst`, after Fang and Gao 2025): squeezing the second hour of the mixed test slices (load 1.0, 20 slices) into 60/f minutes raises every policy's wait; at x8, WSJF-BestFit +39%, BestFit +34%, MAPPO +19%. MAPPO stays behind WSJF-BestFit at every level (+55 s to +39 s, p < 0.001).

## Technical notes

- **Each JVM runs one episode at a time**, because CloudSim keeps its state in static fields. Parallel training uses several processes, each with its own JVM (`mappo/vec_env.py`). `CloudSimGpuEnv()` launches its own JVM.
- To debug the Java side, run the JVM yourself: `java -jar modules/cloudsim-gym/target/cloudsim-gym-7.0.1-jar-with-dependencies.jar 25333`, then use `CloudSimGpuEnv(port=25333)` in Python.
- The mask is computed **before** any job of the window is placed. Placing several jobs on the same host in one step can fail because of pGPU fragmentation; the job then stays queued and counts as an `invalid_action`.
- **MAPPO policies are evaluated by sampling** (with fixed seeds), not by taking the most likely action. Under the claim scheme, each agent's most likely action is often "abstain", so if every agent took it, no one would claim the job.

## Not in this repository

The following exist only on the author's machine and are excluded by `.gitignore`:
- trace data (`marl/data/`);
- run results and checkpoints (`marl/runs/`);
- the built dashboard;
- Java unit tests (`src/test/`);
- the LaTeX report (`report/`);
- the thesis notes with the proofs behind the validation checks (`docs/`).

## Built on GPUCloudSim

This repository builds on **GPUCloudSim** by Ahmad Siavashi and Mahmoud Momtazpour (https://github.com/ahmad-siavashi/gpucloudsim). GPUCloudSim extends [CloudSim](http://cloudbus.org/cloudsim/) with models of video cards, pGPUs, vGPUs, NVIDIA GRID placement rules, GPU remoting and energy. CloudSim and GPUCloudSim are released under the **Apache License 2.0** (`documentation/src/main/resources/license.txt`).

**Changes from the original:**
- the `modules/cloudsim-gym` module;
- the `marl/` folder;
- one line in the root `pom.xml` declaring the new module.

GPUCloudSim's core code is unmodified.

If you use GPUCloudSim, please cite:

> Siavashi, A., Momtazpour, M. GPUCloudSim: an extension of CloudSim for modeling and simulation of GPUs in cloud data centers. *J Supercomput* 75, 2535–2561 (2019).

## References

- A. Jayanetti, S. Halgamuge, R. Buyya. Multi-Agent Deep Reinforcement Learning Framework for Renewable Energy-Aware Workflow Scheduling on Distributed Cloud Data Centers. *IEEE TPDS* 35(4), 2024.
- C. Yu et al. The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games. *NeurIPS Datasets and Benchmarks*, 2022 (MAPPO).
- M. Jeon et al. Analysis of Large-Scale Multi-Tenant GPU Clusters for DNN Training Workloads. *USENIX ATC*, 2019 (Philly trace).
