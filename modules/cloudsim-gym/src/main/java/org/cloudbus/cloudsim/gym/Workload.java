package org.cloudbus.cloudsim.gym;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import org.cloudbus.cloudsim.gpu.VideoCardTags;

/**
 * Builds the job list of an episode, either synthetically or from a table
 * sent by Python (e.g. a preprocessed Philly or Alibaba trace).
 */
public final class Workload {

	/**
	 * Columns of a job table row: arrival (s), GPUs, SMs per GPU, GPU memory per GPU (MB), duration (s),
	 * priority, CPU cores of the job, RAM of the job (MB).
	 */
	public static final int JOB_COLUMNS = 8;

	/** Synthetic vGPU profiles on an A16 pGPU: {SMs, memory MB, probability}. */
	private static final double[][] PROFILES = {
			{ 2, 4 * 1024, 0.5 },
			{ 5, 8 * 1024, 0.3 },
			{ VideoCardTags.NVIDIA_A16_CARD_GPU_PES, VideoCardTags.NVIDIA_A16_CARD_GPU_MEM, 0.2 } };

	private Workload() {
	}

	/** Poisson arrivals, log-uniform durations and the profiles above; every job has priority 1. */
	public static List<Job> synthetic(GymConfig cfg) {
		Random rnd = new Random(cfg.seed);
		List<Job> jobs = new ArrayList<>(cfg.numJobs);
		double t = 0;
		double logMin = Math.log(cfg.minDuration), logMax = Math.log(cfg.maxDuration);
		for (int i = 0; i < cfg.numJobs; i++) {
			t += -cfg.meanInterarrival * Math.log(1 - rnd.nextDouble());
			double u = rnd.nextDouble(), acc = 0;
			double[] profile = PROFILES[PROFILES.length - 1];
			for (double[] p : PROFILES) {
				acc += p[2];
				if (u < acc) {
					profile = p;
					break;
				}
			}
			double duration = Math.exp(logMin + rnd.nextDouble() * (logMax - logMin));
			jobs.add(new Job(i, t, 1, (int) profile[0], (int) profile[1], duration, 1, Job.DEFAULT_CORES_PER_GPU,
					Job.DEFAULT_RAM_MB_PER_GPU));
		}
		return jobs;
	}

	/** Decodes a little-endian float64 table of {@link #JOB_COLUMNS} columns. */
	public static List<Job> fromTable(byte[] table, int gpusPerHost) {
		return fromTable(table, gpusPerHost, false);
	}

	/** With allowOversize, keeps jobs asking more GPUs than a host has (they can never be placed). */
	public static List<Job> fromTable(byte[] table, int gpusPerHost, boolean allowOversize) {
		return fromTable(table, gpusPerHost, allowOversize, ClusterFactory.HOST_CORES, ClusterFactory.HOST_RAM_MB);
	}

	/** hostCores and hostRamMb bound a job's VM: a bigger one could never be placed. */
	public static List<Job> fromTable(byte[] table, int gpusPerHost, boolean allowOversize, int hostCores,
			int hostRamMb) {
		ByteBuffer buf = ByteBuffer.wrap(table).order(ByteOrder.LITTLE_ENDIAN);
		int rows = table.length / (Double.BYTES * JOB_COLUMNS);
		List<Job> jobs = new ArrayList<>(rows);
		for (int i = 0; i < rows; i++) {
			double arrival = buf.getDouble(), gpus = buf.getDouble(), sms = buf.getDouble(), mem = buf.getDouble(),
					duration = buf.getDouble(), priority = buf.getDouble(), cores = buf.getDouble(),
					ram = buf.getDouble();
			if (sms < 1 || sms > VideoCardTags.NVIDIA_A16_CARD_GPU_PES || mem > VideoCardTags.NVIDIA_A16_CARD_GPU_MEM) {
				throw new IllegalArgumentException("job " + i + " does not fit an A16 pGPU: " + sms + " SMs, " + mem + " MB");
			}
			int maxGpus = allowOversize ? ClusterFactory.MAX_GPUS_PER_JOB : Math.min(gpusPerHost, ClusterFactory.MAX_GPUS_PER_JOB);
			if (gpus < 1 || gpus > maxGpus) {
				throw new IllegalArgumentException("job " + i + " asks " + gpus + " GPUs; a host has " + gpusPerHost);
			}
			if (!(priority > 0)) {
				throw new IllegalArgumentException("job " + i + " has priority " + priority + "; it must be positive");
			}
			if (!allowOversize && (cores < 1 || cores > hostCores || ram < 1 || ram > hostRamMb)) {
				throw new IllegalArgumentException("job " + i + " asks " + cores + " cores and " + ram
						+ " MB of RAM; a host has " + hostCores + " and " + hostRamMb);
			}
			jobs.add(new Job(i, arrival, (int) gpus, (int) sms, (int) mem, duration, priority, (int) cores, (int) ram));
		}
		return jobs;
	}
}
