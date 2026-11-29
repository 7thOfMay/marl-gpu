"""Gymnasium environment backed by GPUCloudSim through Py4J.

The Java side (modules/cloudsim-gym, class CloudSimGymEnv) runs CloudSim on its
own thread and pauses at every placement window that has queued jobs. This
class turns that into the usual reset()/step() loop.

Observation (dict):
    hosts  (H, 5)  freeSmFrac, freeMemFrac, idlePgpuFrac, freeCpuFrac, vms/16
    queue  (K, 7)  valid, gpus/pgpusPerHost, smFrac, memFrac, duration/maxDuration, wait/maxWait,
                   priority/2 (priorities 0.5 low, 1 normal, 2 high)
    mask   (K, H)  1 if all vGPUs of queue slot k fit on host h right now
    stats  (15,)   raw header, see HEADER_FIELDS
    host_ram (H,)  free RAM fraction of each host (the free CPU is hosts[:, 3])
    demand (K, 2)  CPU cores and RAM of each queued job's VM, as fractions of a host's
The last two are not agent features: schedulers use them to track CPU and RAM
while placing several jobs in one window (capacity.Capacity).

Action: one integer per queue slot, MultiDiscrete([H + 2] * K):
    0..H-1 -> place on that host, H -> defer (keep waiting), H + 1 -> reject.

One JVM runs one episode at a time (CloudSim state is static), so create one
env per process for parallel rollouts.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from py4j.java_gateway import GatewayParameters, JavaGateway, launch_gateway

HEADER_FIELDS = (
    "clock", "done", "jobs_total", "arrived", "queue_len", "placed", "rejected",
    "completed", "invalid_actions", "sum_wait", "gpu_util", "util_integral", "energy", "wait_integral",
    "weighted_wait_integral",
)
HOST_FEATURES = 5
JOB_FEATURES = 7
JOB_COLUMNS = 8
HOST_RES, JOB_RES = 1, 2
# A job table without CPU and RAM columns gets the earlier fixed VM size per GPU
DEFAULT_CORES_PER_GPU, DEFAULT_RAM_MB_PER_GPU = 4, 16 * 1024
HOST_CORES, HOST_RAM_MB = 80, 512 * 1024


def with_resources(table: np.ndarray) -> np.ndarray:
    """A job table with the CPU-cores and RAM columns: (N, 5) gets priority 1, and (N, 5/6) gets
    4 cores and 16 GB of RAM per GPU (the VM size used before tables could give their own)."""
    table = np.asarray(table, dtype=np.float64)
    if table.ndim != 2 or table.shape[1] not in (5, 6, 8):
        raise ValueError("jobs must have shape (N, 6) [arrival_s, num_gpus, sms, mem_mb, duration_s, priority] "
                         "or (N, 8) with cpu_cores and ram_mb of the whole job")
    if table.shape[1] == 5:
        table = np.column_stack([table, np.ones(len(table))])
    if table.shape[1] == 6:
        table = np.column_stack([table, DEFAULT_CORES_PER_GPU * table[:, 1], DEFAULT_RAM_MB_PER_GPU * table[:, 1]])
    return table

JAVA_DEFER = -1
JAVA_REJECT = -2

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_JAR = REPO_ROOT / "modules" / "cloudsim-gym" / "target" / "cloudsim-gym-7.0.1-jar-with-dependencies.jar"


def find_java() -> str:
    """CLOUDSIM_JAVA, then JAVA_HOME, then PATH. The jar needs Java 21+."""
    if os.environ.get("CLOUDSIM_JAVA"):
        return os.environ["CLOUDSIM_JAVA"]
    if os.environ.get("JAVA_HOME"):
        candidate = Path(os.environ["JAVA_HOME"]) / "bin" / ("java.exe" if os.name == "nt" else "java")
        if candidate.exists():
            return str(candidate)
    return shutil.which("java") or "java"


class CloudSimGpuEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        config: dict | None = None,
        jobs: np.ndarray | None = None,
        port: int | None = None,
        jar: str | os.PathLike = DEFAULT_JAR,
        java: str | None = None,
        java_opts: tuple[str, ...] = ("-Xmx512m", "-XX:+UseSerialGC"),
        wait_weight: float = 1.0,
        util_weight: float = 0.0,
        energy_weight: float = 0.0,
        reject_penalty: float = 10.0,
        invalid_penalty: float = 0.0,
        priority_weighted: bool = True,
    ):
        """
        config: GymConfig keys (numHosts, numJobs, queueSize, placementWindow, maxWait, ...).
        jobs:   optional (N, 8) table [arrival_s, num_gpus, sms, mem_mb, duration_s, priority,
                cpu_cores, ram_mb] replacing the synthetic workload, e.g. a preprocessed trace. A
                job's num_gpus vGPUs (sms SMs and mem_mb MB of GPU memory each) and its VM (cpu_cores
                cores, ram_mb MB, for the whole job) are placed on one host at once. An (N, 6)
                table gets 4 cores and 16 GB per GPU, an (N, 5) one also priority 1.
        port:   connect to a running GymServer instead of launching a JVM.
        reward: per step, -wait_weight * (job-seconds waited) / (window * queueSize)
                + util_weight * (pGPU-seconds used) / window
                - energy_weight * (energy used, J) / (window * numHosts * 1 kW) - penalties; summed over an
                episode, the first term is -(total waiting time), up to a constant. With
                priority_weighted, each job's waiting time is weighted by its priority.
        """
        super().__init__()
        if port is None:
            jar = Path(jar)
            if not jar.exists():
                raise FileNotFoundError(f"{jar} not found; build it with: mvn -DskipTests install")
            self._port = launch_gateway(jarpath=str(jar), java_path=java or find_java(), javaopts=list(java_opts),
                                        die_on_exit=True)
            self._gateway = JavaGateway(gateway_parameters=GatewayParameters(port=self._port))
            self.sim = self._gateway.jvm.org.cloudbus.cloudsim.gym.CloudSimGymEnv()
        else:
            self._gateway = JavaGateway(gateway_parameters=GatewayParameters(port=port))
            self.sim = self._gateway.entry_point

        self.config = dict(config or {})
        for key, value in self.config.items():
            self.sim.set(key, float(value))
        if jobs is not None:
            self.load_jobs(jobs)

        spec = list(self.sim.spec())
        assert len(spec) == 8, "Java/Python layout mismatch: rebuild the jar (mvn -DskipTests install)"
        self.num_hosts, self.queue_size, header, host_f, job_f, self.pgpus_per_host, host_r, job_r = spec
        assert (header, host_f, job_f, host_r, job_r) == (len(HEADER_FIELDS), HOST_FEATURES, JOB_FEATURES,
                                                          HOST_RES, JOB_RES), "Java/Python layout mismatch"
        self.window = float(self.config.get("placementWindow", 10))

        self.wait_weight = wait_weight
        self.util_weight = util_weight
        self.energy_weight = energy_weight
        self.reject_penalty = reject_penalty
        self.invalid_penalty = invalid_penalty
        self.wait_key = "weighted_wait_integral" if priority_weighted else "wait_integral"

        h, k = self.num_hosts, self.queue_size
        self.observation_space = spaces.Dict({
            "hosts": spaces.Box(0.0, np.inf, (h, HOST_FEATURES), np.float32),
            "queue": spaces.Box(0.0, np.inf, (k, JOB_FEATURES), np.float32),
            "mask": spaces.MultiBinary((k, h)),
            "stats": spaces.Box(-np.inf, np.inf, (len(HEADER_FIELDS),), np.float64),
            "host_ram": spaces.Box(0.0, 1.0, (h,), np.float32),
            "demand": spaces.Box(0.0, np.inf, (k, JOB_RES), np.float32),
        })
        self.action_space = spaces.MultiDiscrete([h + 2] * k)
        self.defer_action = h
        self.reject_action = h + 1
        self._prev = None

    # ------------------------------------------------------------------ API

    def load_jobs(self, jobs: np.ndarray | None) -> None:
        if jobs is None:
            self.sim.loadJobs(None)
            return
        table = np.ascontiguousarray(with_resources(jobs), dtype="<f8")
        self.sim.loadJobs(table.tobytes())

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.sim.set("seed", float(seed))
        obs, header = self._decode(self.sim.reset())
        self._prev = header
        return obs, self._info(header)

    def step(self, action):
        action = np.asarray(action, dtype=np.int64).reshape(self.queue_size)
        java_action = np.where(action < self.num_hosts, action,
                               np.where(action == self.reject_action, JAVA_REJECT, JAVA_DEFER))
        obs, header = self._decode(self.sim.step(java_action.astype("<i4").tobytes()))
        reward = self._reward(self._prev, header)
        self._prev = header
        terminated = bool(header["done"])
        info = self._info(header)
        if terminated:
            info["episode_stats"] = json.loads(self.sim.episodeStats())
        return obs, reward, terminated, False, info

    def close(self):
        try:
            self.sim.close()
        finally:
            self._gateway.shutdown()

    # ------------------------------------------------------------ internals

    def _reward(self, prev: dict, cur: dict) -> float:
        wait = (cur[self.wait_key] - prev[self.wait_key]) / (self.window * self.queue_size)
        util = (cur["util_integral"] - prev["util_integral"]) / self.window
        power = (cur["energy"] - prev["energy"]) / (self.window * self.num_hosts * 1000.0)  # kW per host
        rejected = cur["rejected"] - prev["rejected"]
        invalid = cur["invalid_actions"] - prev["invalid_actions"]
        return float(-self.wait_weight * wait + self.util_weight * util - self.energy_weight * power
                     - self.reject_penalty * rejected - self.invalid_penalty * invalid)

    def _decode(self, raw: bytes):
        if not raw:
            raise RuntimeError("the simulation ended with an error; see the JVM output")
        h, k = self.num_hosts, self.queue_size
        data = np.frombuffer(raw, dtype="<f8")
        n_header = len(HEADER_FIELDS)
        header = dict(zip(HEADER_FIELDS, data[:n_header].tolist()))
        offset = n_header
        hosts = data[offset:offset + h * HOST_FEATURES].reshape(h, HOST_FEATURES)
        offset += h * HOST_FEATURES
        queue = data[offset:offset + k * JOB_FEATURES].reshape(k, JOB_FEATURES)
        offset += k * JOB_FEATURES
        mask = data[offset:offset + k * h].reshape(k, h)
        offset += k * h
        host_ram = data[offset:offset + h * HOST_RES].reshape(h)
        offset += h * HOST_RES
        demand = data[offset:offset + k * JOB_RES].reshape(k, JOB_RES)
        obs = {
            "hosts": hosts.astype(np.float32),
            "queue": queue.astype(np.float32),
            "mask": mask.astype(np.int8),
            "stats": data[:n_header].copy(),
            "host_ram": host_ram.astype(np.float32),
            "demand": demand.astype(np.float32),
        }
        return obs, header

    @staticmethod
    def _info(header: dict) -> dict:
        return dict(header)
