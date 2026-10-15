"""Runs the baseline schedulers on a slice of the Philly trace.

    python experiments/philly_baselines.py --start 2017-10-02 --days 3 --load 0.9

Hosts have --cards A16 cards (2 -> 8 pGPUs, like Philly's 8-GPU servers). A
job's GPUs are placed on one host at once; jobs needing more GPUs than a host
has are dropped and reported. The cluster size is chosen so that the slice's
offered load (busy pGPUs if no job waited / total pGPUs) is about --load,
unless --hosts is given.
"""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloudsim_gym import CloudSimGpuEnv  # noqa: E402
from cloudsim_gym.baselines import ALL  # noqa: E402
from cloudsim_gym.traces import philly  # noqa: E402

PGPUS_PER_CARD = 4


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default=Path(__file__).resolve().parents[1] / "data" / "philly_jobs.csv")
    parser.add_argument("--start", default="2017-10-02")
    parser.add_argument("--days", type=float, default=3)
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--vc")
    parser.add_argument("--max-duration", type=float, default=24 * 3600, help="clip job duration (s)")
    parser.add_argument("--load", type=float, default=0.9, help="target offered load when --hosts is not set")
    parser.add_argument("--hosts", type=int)
    parser.add_argument("--cards", type=int, default=2, help="A16 cards per host (4 pGPUs each)")
    parser.add_argument("--window", type=float, default=60, help="placement window (s)")
    args = parser.parse_args()

    per_host = args.cards * PGPUS_PER_CARD
    table, info = philly.to_env_table(philly.load(args.csv), gpus_per_host=per_host, start=args.start,
                                      days=args.days, max_jobs=args.max_jobs, vc=args.vc,
                                      max_duration=args.max_duration)
    hosts = args.hosts or max(1, math.ceil(info["offered_pgpus"] / (per_host * args.load)))
    print(f"slice: {info}")
    print(f"cluster: {hosts} hosts x {per_host} pGPUs = {hosts * per_host} pGPUs, "
          f"offered load {info['offered_pgpus'] / (hosts * per_host):.2f}")

    config = {
        "numHosts": hosts,
        "cardsPerHost": args.cards,
        "queueSize": 16,
        "placementWindow": args.window,
        "schedulingInterval": args.window,
        "maxDuration": args.max_duration,
        "maxWait": 1e9,  # never reject: compare waiting times
    }
    env = CloudSimGpuEnv(config=config, jobs=table)
    print(f"\n{'policy':<12}{'done':>7}{'avg_wait_h':>12}{'gpu_wait_h':>12}{'avg_jct_h':>11}{'util':>7}"
          f"{'makespan_h':>12}{'inval':>7}{'steps':>8}")
    for cls in ALL:
        policy = cls(env)
        obs, _ = env.reset()
        done, steps = False, 0
        while not done:
            obs, _, done, _, step_info = env.step(policy(obs))
            steps += 1
        s = step_info["episode_stats"]
        print(f"{policy.name:<12}{s['completed']:>7}{s['avg_wait'] / 3600:>12.2f}"
              f"{s['avg_gpu_weighted_wait'] / 3600:>12.2f}{s['avg_jct'] / 3600:>11.2f}{s['avg_gpu_util']:>7.3f}"
              f"{s['makespan'] / 3600:>12.1f}{s['invalid_actions']:>7}{steps:>8}")
    print("\ngpu_wait_h = waiting time weighted by the job's GPUs (big jobs count more)")
    print(f"(Philly's own median queueing delay for these jobs: {info['philly_median_queue_delay_s']:.0f} s)")
    env.close()


if __name__ == "__main__":
    main()
