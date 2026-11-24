package org.cloudbus.cloudsim.gym;

/**
 * Parameters of one {@link CloudSimGymEnv} episode. Python sets them by name
 * through {@link CloudSimGymEnv#set(String, double)}.
 *
 * <p>Each host is a dual Xeon 8380 with {@link #cardsPerHost} NVIDIA A16 cards;
 * an A16 has 4 pGPUs of 10 SMs and 16 GB each.</p>
 */
public class GymConfig {

	/** Number of GPU hosts in the data center. */
	public int numHosts = 8;
	/** NVIDIA A16 cards per host (4 pGPUs each); 2 gives 8-GPU servers like Philly's. */
	public int cardsPerHost = 1;
	/** Number of jobs per episode when no trace is loaded. */
	public int numJobs = 100;
	/** Mean of the exponential inter-arrival time of synthetic jobs (s). */
	public double meanInterarrival = 30;
	/** Shortest and longest GPU time of synthetic jobs (s), log-uniform. */
	public double minDuration = 60;
	public double maxDuration = 1800;
	/** Time between two decisions; jobs arriving in between are batched (s). */
	public double placementWindow = 10;
	/** Number of queued jobs the agent sees and decides on per step (K). */
	public int queueSize = 16;
	/** A job waiting longer than this is rejected (s). Also bounds an episode. */
	public double maxWait = 3600;
	/** Resolution of the simulation's progress updates (s). */
	public double schedulingInterval = 10;
	/** Seed of the synthetic workload. */
	public long seed = 0;
	/** Silences CloudSim's console output while an episode runs. */
	public boolean quiet = true;
	/** CPU time of a job before its GPU task (s); at least 0.02 s, see {@link ClusterFactory#MIN_CPU_SECONDS}. */
	public double cpuSeconds = 1;
	/** pGPUs per card, 1..4 (an A16 has 4); with 1 card per host this gives hosts of 1, 2, 3 or 4 GPUs. */
	public int pgpusPerCard = 4;
	/** Accepts jobs asking more GPUs than a host has; they can never be placed and are rejected after maxWait. */
	public boolean allowOversize = false;
	/** Uses {@link PartitionedVgpuScheduler}; false restores GPUCloudSim's scheduler and its isSuitable bug. */
	public boolean partitionedVgpu = true;
	/** Checks the allocation invariants after every placement and release (see {@link InvariantChecker}). */
	public boolean checkInvariants = true;
	/** Idle hosts (no job) draw no power, as if switched off (GPUCloudSim's power-saving mode). */
	public boolean powerSaving = false;
	/** Idle pGPUs (no running GPU task) draw no power (power gating of the A16 power model). */
	public boolean gpuPowerGate = false;

	public void set(String key, double value) {
		switch (key) {
		case "numHosts" -> numHosts = (int) value;
		case "cardsPerHost" -> cardsPerHost = (int) value;
		case "numJobs" -> numJobs = (int) value;
		case "meanInterarrival" -> meanInterarrival = value;
		case "minDuration" -> minDuration = value;
		case "maxDuration" -> maxDuration = value;
		case "placementWindow" -> placementWindow = value;
		case "queueSize" -> queueSize = (int) value;
		case "maxWait" -> maxWait = value;
		case "schedulingInterval" -> schedulingInterval = value;
		case "seed" -> seed = (long) value;
		case "quiet" -> quiet = value != 0;
		case "cpuSeconds" -> cpuSeconds = value;
		case "pgpusPerCard" -> pgpusPerCard = (int) value;
		case "allowOversize" -> allowOversize = value != 0;
		case "partitionedVgpu" -> partitionedVgpu = value != 0;
		case "checkInvariants" -> checkInvariants = value != 0;
		case "powerSaving" -> powerSaving = value != 0;
		case "gpuPowerGate" -> gpuPowerGate = value != 0;
		default -> throw new IllegalArgumentException("unknown config key: " + key);
		}
	}
}
