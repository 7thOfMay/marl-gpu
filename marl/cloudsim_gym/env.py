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
JOB_COLUMNS = 6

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
        reject_penalty: float = 10.0,
        invalid_penalty: float = 0.0,
        priority_weighted: bool = True,
    ):
        """
        config: GymConfig keys (numHosts, numJobs, queueSize, placementWindow, maxWait, ...).
        jobs:   optional (N, 6) table [arrival_s, num_gpus, sms, mem_mb, duration_s, priority]
                replacing the synthetic workload, e.g. a preprocessed Philly trace. A job's
                num_gpus vGPUs (sms SMs and mem_mb MB each) are placed on one host at once.
                An (N, 5) table gets priority 1 for every job.
        port:   connect to a running GymServer instead of launching a JVM.
        reward: per step, -wait_weight * (job-seconds waited) / (window * queueSize)
                + util_weight * (pGPU-seconds used) / window - penalties; summed over an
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

        self.num_hosts, self.queue_size, header, host_f, job_f, self.pgpus_per_host = list(self.sim.spec())
        assert (header, host_f, job_f) == (len(HEADER_FIELDS), HOST_FEATURES, JOB_FEATURES), "Java/Python layout mismatch"
        self.window = float(self.config.get("placementWindow", 10))

        self.wait_weight = wait_weight
        self.util_weight = util_weight
        self.reject_penalty = reject_penalty
        self.invalid_penalty = invalid_penalty
        self.wait_key = "weighted_wait_integral" if priority_weighted else "wait_integral"

        h, k = self.num_hosts, self.queue_size
        self.observation_space = spaces.Dict({
            "hosts": spaces.Box(0.0, np.inf, (h, HOST_FEATURES), np.float32),
            "queue": spaces.Box(0.0, np.inf, (k, JOB_FEATURES), np.float32),
            "mask": spaces.MultiBinary((k, h)),
            "stats": spaces.Box(-np.inf, np.inf, (len(HEADER_FIELDS),), np.float64),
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
        table = np.asarray(jobs, dtype=np.float64)
        if table.ndim == 2 and table.shape[1] == JOB_COLUMNS - 1:
            table = np.column_stack([table, np.ones(len(table))])
        if table.ndim != 2 or table.shape[1] != JOB_COLUMNS:
            raise ValueError("jobs must have shape (N, 6): arrival_s, num_gpus, sms, mem_mb, duration_s, priority")
        table = np.ascontiguousarray(table, dtype="<f8")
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
        rejected = cur["rejected"] - prev["rejected"]
        invalid = cur["invalid_actions"] - prev["invalid_actions"]
        return float(-self.wait_weight * wait + self.util_weight * util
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
        obs = {
            "hosts": hosts.astype(np.float32),
            "queue": queue.astype(np.float32),
            "mask": mask.astype(np.int8),
            "stats": data[:n_header].copy(),
        }
        return obs, header

    @staticmethod
    def _info(header: dict) -> dict:
        return dict(header)
