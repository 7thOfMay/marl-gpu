"""Hand-written instances: a small cluster and job list read from a YAML file.

The trace loaders build thousands of jobs; these files describe a handful, so a
result can be checked by hand (tiers 0-1 of the validation ladder). A file:

    name: T0-1
    cluster: {hosts: 1, gpus_per_host: 4}
    config: {placementWindow: 10}          # optional GymConfig overrides
    jobs:
      - {id: A, arrival: 0, gpus: 4, duration: 95, priority: 1}
      - {id: B, arrival: 0, gpus: 4, duration: 5, sms: 5, mem_mb: 4096}

A job asks `gpus` vGPUs on one host, each `sms` SMs (default 10, a whole A16
pGPU) and `mem_mb` MB (default 16384). Jobs keep their file order, which is
their queue order when they arrive together. gpus_per_host is 1..4 (one card
with that many pGPUs) or a multiple of 4 (that many A16 cards).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

A16_PGPUS = 4
A16_SMS = 10
A16_MEM_MB = 16384

# Unlike the trace runs, instances default to the cleanest timing: the shortest
# CPU phase and every job visible to the policy in one window.
DEFAULT_CONFIG = {
    "cpuSeconds": 0,
    "placementWindow": 10,
    "schedulingInterval": 10,
    "maxWait": 3600,
    "quiet": 1,
}


@dataclass
class Instance:
    name: str
    config: dict
    jobs: np.ndarray                      # (N, 6), see CloudSimGpuEnv
    job_ids: list[str]
    description: str = ""
    expect: dict = field(default_factory=dict)
    path: Path | None = None


def cluster_config(hosts: int, gpus_per_host: int) -> dict:
    """GymConfig keys giving `hosts` hosts of `gpus_per_host` pGPUs each."""
    if 1 <= gpus_per_host <= A16_PGPUS:
        cards, per_card = 1, gpus_per_host
    elif gpus_per_host % A16_PGPUS == 0:
        cards, per_card = gpus_per_host // A16_PGPUS, A16_PGPUS
    else:
        raise ValueError(f"gpus_per_host must be 1..{A16_PGPUS} or a multiple of {A16_PGPUS}, got {gpus_per_host}")
    return {"numHosts": hosts, "cardsPerHost": cards, "pgpusPerCard": per_card}


def load(path: str | Path) -> Instance:
    path = Path(path)
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    cluster = spec["cluster"]
    jobs = spec["jobs"]
    config = {**DEFAULT_CONFIG, "queueSize": len(jobs),
              **cluster_config(cluster["hosts"], cluster["gpus_per_host"]), **spec.get("config", {})}
    table = np.array([[j.get("arrival", 0), j["gpus"], j.get("sms", A16_SMS), j.get("mem_mb", A16_MEM_MB),
                       j["duration"], j.get("priority", 1)] for j in jobs], dtype=np.float64)
    return Instance(name=spec.get("name", path.stem), config=config, jobs=table,
                    job_ids=[str(j.get("id", i)) for i, j in enumerate(jobs)],
                    description=spec.get("description", ""), expect=spec.get("expect", {}), path=path)
