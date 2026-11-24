package org.cloudbus.cloudsim.gym;

/**
 * A GPU job: one VM with {@code numGpus} identical vGPUs, each running one GPU
 * task. All vGPUs are placed on one host at once (gang scheduling).
 *
 * @param id       job id, also used as VM, vGPU, cloudlet and task id
 * @param arrival  submission time (s)
 * @param numGpus  number of vGPUs
 * @param sms      streaming multiprocessors of each vGPU (1..10 on an A16)
 * @param memMb    GPU memory of each vGPU (MB, up to 16384 on an A16)
 * @param duration GPU time when running alone (s)
 * @param priority weight of the job's waiting time (e.g. 0.5 low, 1 normal, 2 high)
 * @param cpuCores CPU cores of the job's VM (the whole job, not per GPU)
 * @param ramMb    RAM of the job's VM (MB, the whole job)
 */
public record Job(int id, double arrival, int numGpus, int sms, int memMb, double duration, double priority,
		int cpuCores, int ramMb) {

	/** CPU cores and RAM per GPU of a job whose table gives none (the earlier fixed VM size). */
	public static final int DEFAULT_CORES_PER_GPU = 4;
	public static final int DEFAULT_RAM_MB_PER_GPU = 16 * 1024;
}
