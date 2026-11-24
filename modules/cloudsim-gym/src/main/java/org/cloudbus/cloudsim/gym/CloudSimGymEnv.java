package org.cloudbus.cloudsim.gym;

import java.io.OutputStream;
import java.io.PrintStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Calendar;
import java.util.List;
import java.util.Locale;
import java.util.TreeMap;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.TimeUnit;

import org.cloudbus.cloudsim.Cloudlet;
import org.cloudbus.cloudsim.Host;
import org.cloudbus.cloudsim.Log;
import org.cloudbus.cloudsim.Pe;
import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.gpu.GpuCloudlet;
import org.cloudbus.cloudsim.gpu.GpuHost;
import org.cloudbus.cloudsim.gpu.GpuVm;
import org.cloudbus.cloudsim.gpu.Pgpu;
import org.cloudbus.cloudsim.gpu.Vgpu;
import org.cloudbus.cloudsim.gpu.VideoCardTags;
import org.cloudbus.cloudsim.gpu.placement.GpuDatacenterBrokerEx;

/**
 * GPUCloudSim as a step-wise environment, driven from Python through Py4J.
 *
 * <p>CloudSim is event-driven and runs to completion, so an episode runs on its
 * own thread. At every placement window with queued jobs, the data center calls
 * {@link #decide}, which hands the observation to Python and blocks until
 * Python sends the actions with {@link #step}. Python thus sees an ordinary
 * {@code reset()/step()} loop.</p>
 *
 * <p>Observations and actions cross the bridge as little-endian byte arrays
 * (float64 and int32), which Py4J transfers in one call. The observation
 * layout, with H hosts and K queue slots (see {@link #spec()}), is:</p>
 * <pre>
 * header  [HEADER]       clock, done, jobsTotal, arrived, queueLen, placed, rejected,
 *                        completedJobs, invalidActions, sumWait, gpuUtil, utilIntegral, energy,
 *                        waitIntegral (job-seconds spent waiting so far),
 *                        weightedWaitIntegral (the same, each job weighted by its priority)
 * hosts   [H x HOST_F]   freeSmFrac, freeMemFrac, idlePgpuFrac, freeCpuFrac, vms/16
 * queue   [K x JOB_F]    valid, gpus/pgpusPerHost, smFrac, memFrac, duration/maxDuration, wait/maxWait,
 *                        priority/PRIORITY_SCALE
 * mask    [K x H]        1 if all vGPUs of queue slot k fit on host h now
 * hostRes [H x HOST_RES] freeRamFrac (the free CPU is hosts' freeCpuFrac)
 * jobRes  [K x JOB_RES]  cpuFrac, ramFrac: the job VM's cores and RAM over a host's
 * </pre>
 * <p>The last two sections are not agent features; schedulers use them to track CPU and RAM
 * while placing several jobs in one window.</p>
 * <p>The action of slot k is a host index, -1 (defer) or -2 (reject).</p>
 *
 * <p>CloudSim keeps its state in static fields, so one JVM runs one episode
 * at a time. Use one JVM per parallel environment.</p>
 */
public class CloudSimGymEnv implements RLGpuDatacenter.PlacementAgent {

	public static final int HEADER = 15;
	public static final int HOST_FEATURES = 5;
	public static final int JOB_FEATURES = 7;
	public static final int HOST_RES = 1;
	public static final int JOB_RES = 2;
	/** Priorities are divided by this in the observation (2 = the highest of 0.5 / 1 / 2). */
	public static final double PRIORITY_SCALE = 2;

	private static final int[] ABORT = new int[0];
	private static final long TIMEOUT_SECONDS = 600;

	private final GymConfig cfg = new GymConfig();
	private final BlockingQueue<byte[]> observations = new ArrayBlockingQueue<>(1);
	private final BlockingQueue<int[]> actions = new ArrayBlockingQueue<>(1);

	private byte[] traceTable;
	private List<Job> jobs;
	private RLGpuDatacenter datacenter;
	private GpuDatacenterBrokerEx broker;
	private List<GpuVm> currentQueue = List.of();
	private Thread simThread;
	private volatile boolean aborting;
	private volatile boolean finished;
	private volatile Throwable simError;
	private double endClock;
	private String stats = "{}";

	/** Sets a {@link GymConfig} parameter; takes effect at the next reset. */
	public void set(String key, double value) {
		cfg.set(key, value);
	}

	/** Uses a job table (see {@link Workload#fromTable}) instead of synthetic jobs; null clears it. */
	public void loadJobs(byte[] table) {
		traceTable = table;
	}

	private int pgpusPerHost() {
		return cfg.cardsPerHost * cfg.pgpusPerCard;
	}

	/** {H, K, HEADER, HOST_FEATURES, JOB_FEATURES, pGPUs per host, HOST_RES, JOB_RES}. */
	public int[] spec() {
		return new int[] { cfg.numHosts, cfg.queueSize, HEADER, HOST_FEATURES, JOB_FEATURES, pgpusPerHost(), HOST_RES,
				JOB_RES };
	}

	/** Aborts the running episode, if any, and starts a new one. */
	public synchronized byte[] reset() throws Exception {
		stop();
		jobs = traceTable != null ? Workload.fromTable(traceTable, pgpusPerHost(), cfg.allowOversize) : Workload.synthetic(cfg);
		aborting = false;
		finished = false;
		simError = null;
		stats = "{}";
		simThread = new Thread(this::runEpisode, "cloudsim-episode");
		simThread.setDaemon(true);
		simThread.start();
		return awaitObservation();
	}

	/** Applies one action per queue slot (int32 little-endian) and runs to the next decision. */
	public synchronized byte[] step(byte[] actionBytes) throws Exception {
		if (finished) {
			throw new IllegalStateException("the episode is over; call reset()");
		}
		ByteBuffer buf = ByteBuffer.wrap(actionBytes).order(ByteOrder.LITTLE_ENDIAN);
		int[] a = new int[actionBytes.length / Integer.BYTES];
		for (int i = 0; i < a.length; i++) {
			a[i] = buf.getInt();
		}
		actions.put(a);
		return awaitObservation();
	}

	/** Metrics of the last finished episode, as JSON. */
	public String episodeStats() {
		return stats;
	}

	/**
	 * Placements of the current or last episode as a JSON list of
	 * {job, time, host, pgpus}, pgpus giving the pGPU of each vGPU of the job.
	 */
	public String placements() {
		if (datacenter == null) {
			return "[]";
		}
		StringBuilder json = new StringBuilder("[");
		for (RLGpuDatacenter.Placement p : datacenter.getPlacements()) {
			json.append(json.length() == 1 ? "" : ", ").append(String.format(Locale.ROOT,
					"{\"job\": %d, \"time\": %.3f, \"host\": %d, \"pgpus\": %s}", p.job(), p.time(), p.host(),
					Arrays.toString(p.pgpus())));
		}
		return json.append("]").toString();
	}

	public synchronized void close() throws InterruptedException {
		stop();
	}

	@Override
	public int[] decide(RLGpuDatacenter dc, List<GpuVm> queue) {
		if (aborting) {
			CloudSim.abruptallyTerminate();
			return new int[0];
		}
		try {
			currentQueue = queue;
			observations.put(encode(false));
			int[] a = actions.take();
			if (a == ABORT) {
				CloudSim.abruptallyTerminate();
				return new int[0];
			}
			return a;
		} catch (InterruptedException e) {
			Thread.currentThread().interrupt();
			CloudSim.abruptallyTerminate();
			return new int[0];
		}
	}

	private void runEpisode() {
		PrintStream stdout = System.out;
		try {
			if (cfg.quiet) {
				Log.disable();
				System.setOut(new PrintStream(OutputStream.nullOutputStream()));
			}
			CloudSim.init(1, Calendar.getInstance(), false);
			datacenter = ClusterFactory.createDatacenter(cfg, this);
			datacenter.setPriority(vm -> jobs.get(vm.getId()).priority());
			broker = new GpuDatacenterBrokerEx("Broker");
			List<GpuVm> vms = new ArrayList<>();
			List<GpuCloudlet> cloudlets = new ArrayList<>();
			for (Job job : jobs) {
				vms.add(ClusterFactory.createVm(job, broker.getId()));
				cloudlets.addAll(ClusterFactory.createCloudlets(job, broker.getId(), cfg.cpuSeconds));
			}
			broker.submitGuestList(vms);
			broker.submitCloudletList(cloudlets);
			endClock = CloudSim.startSimulation();
			if (!aborting) {
				stats = buildStats();
			}
		} catch (Throwable t) {
			simError = t;
		} finally {
			System.setOut(stdout);
			Log.enable();
			if (!aborting) {
				finished = true;
				currentQueue = List.of();
				byte[] last;
				try {
					last = encode(true);
				} catch (RuntimeException e) {
					last = new byte[0];
				}
				observations.offer(last);
			}
		}
	}

	private byte[] awaitObservation() throws Exception {
		byte[] obs = observations.poll(TIMEOUT_SECONDS, TimeUnit.SECONDS);
		if (simError != null) {
			throw new RuntimeException("simulation failed", simError);
		}
		if (obs == null) {
			throw new IllegalStateException("no observation from the simulation after " + TIMEOUT_SECONDS + " s");
		}
		return obs;
	}

	private void stop() throws InterruptedException {
		if (simThread != null && simThread.isAlive()) {
			aborting = true;
			actions.offer(ABORT);
			simThread.join(TimeUnit.SECONDS.toMillis(30));
			if (simThread.isAlive()) {
				throw new IllegalStateException("the previous episode did not stop");
			}
		}
		observations.clear();
		actions.clear();
	}

	private byte[] encode(boolean done) {
		int h = cfg.numHosts, k = cfg.queueSize;
		ByteBuffer buf = ByteBuffer.allocate(
				Double.BYTES * (HEADER + h * HOST_FEATURES + k * JOB_FEATURES + k * h + h * HOST_RES + k * JOB_RES))
				.order(ByteOrder.LITTLE_ENDIAN);
		double clock = done ? endClock : CloudSim.clock();

		buf.putDouble(clock);
		buf.putDouble(done ? 1 : 0);
		buf.putDouble(jobs.size());
		buf.putDouble(datacenter.getArrived());
		buf.putDouble(datacenter.getQueueLength());
		buf.putDouble(datacenter.getPlaced());
		buf.putDouble(datacenter.getRejected());
		buf.putDouble(datacenter.getCompleted());
		buf.putDouble(datacenter.getInvalidActions());
		buf.putDouble(datacenter.getSumWait());
		buf.putDouble(datacenter.gpuUtilization());
		buf.putDouble(datacenter.getUtilIntegral());
		buf.putDouble(datacenter.getConsumedEnergy());
		buf.putDouble(datacenter.getWaitIntegral());
		buf.putDouble(datacenter.getWeightedWaitIntegral());

		List<Host> hosts = datacenter.getHostList();
		for (Host host : hosts) {
			int sms = 0, freeSms = 0, mem = 0, freeMem = 0, idle = 0;
			List<Pgpu> pgpus = RLGpuDatacenter.pgpus(host);
			for (Pgpu pgpu : pgpus) {
				int free = 0;
				for (Pe pe : pgpu.getPeList()) {
					if (pe.getPeProvisioner().getTotalAllocatedMips() == 0) {
						free++;
					}
				}
				sms += pgpu.getPeList().size();
				freeSms += free;
				mem += pgpu.getGddramProvisioner().getGddram();
				freeMem += pgpu.getGddramProvisioner().getAvailableGddram();
				if (free == pgpu.getPeList().size()) {
					idle++;
				}
			}
			buf.putDouble(sms == 0 ? 0 : (double) freeSms / sms);
			buf.putDouble(mem == 0 ? 0 : (double) freeMem / mem);
			buf.putDouble(pgpus.isEmpty() ? 0 : (double) idle / pgpus.size());
			buf.putDouble(host.getGuestScheduler().getAvailableMips() / host.getTotalMips());
			buf.putDouble(host.getGuestList().size() / 16.0);
		}

		List<GpuVm> queue = currentQueue;
		for (int i = 0; i < k; i++) {
			if (i < queue.size()) {
				GpuVm vm = queue.get(i);
				Job job = jobs.get(vm.getId());
				buf.putDouble(1);
				buf.putDouble((double) job.numGpus() / pgpusPerHost());
				buf.putDouble((double) job.sms() / VideoCardTags.NVIDIA_A16_CARD_GPU_PES);
				buf.putDouble((double) job.memMb() / VideoCardTags.NVIDIA_A16_CARD_GPU_MEM);
				buf.putDouble(job.duration() / cfg.maxDuration);
				buf.putDouble((clock - job.arrival()) / cfg.maxWait);
				buf.putDouble(job.priority() / PRIORITY_SCALE);
			} else {
				for (int f = 0; f < JOB_FEATURES; f++) {
					buf.putDouble(0);
				}
			}
		}
		for (int i = 0; i < k; i++) {
			GpuVm vm = i < queue.size() ? queue.get(i) : null;
			for (Host host : hosts) {
				buf.putDouble(vm != null && fits(vm, host) ? 1 : 0);
			}
		}
		for (Host host : hosts) {
			buf.putDouble((double) host.getGuestRamProvisioner().getAvailableRam() / host.getRam());
		}
		for (int i = 0; i < k; i++) {
			if (i < queue.size()) {
				Job job = jobs.get(queue.get(i).getId());
				buf.putDouble((double) job.cpuCores() / ClusterFactory.HOST_CORES);
				buf.putDouble((double) job.ramMb() / ClusterFactory.HOST_RAM_MB);
			} else {
				buf.putDouble(0);
				buf.putDouble(0);
			}
		}
		return buf.array();
	}

	/**
	 * Whether the VM and all its vGPUs fit on the host right now. The vGPUs of a
	 * job are identical, so they fit iff the pGPUs can hold that many copies;
	 * first-fit allocation then always finds a place for each.
	 */
	private static boolean fits(GpuVm vm, Host host) {
		GpuHost gpuHost = (GpuHost) host;
		if (!gpuHost.isGpuEquipped()) {
			return false;
		}
		Vgpu vgpu = vm.getVgpuList().get(0);
		int copies = 0;
		for (Pgpu pgpu : RLGpuDatacenter.pgpus(host)) {
			long freeSms = pgpu.getPeList().stream().filter(pe -> pe.getPeProvisioner().getTotalAllocatedMips() == 0)
					.count();
			int freeMem = pgpu.getGddramProvisioner().getAvailableGddram();
			copies += (int) Math.min(freeSms / vgpu.getNumberOfPes(), freeMem / vgpu.getGddram());
		}
		return copies >= vm.getVgpuList().size() && gpuHost.isSuitableForGuest(vm);
	}

	/**
	 * Per-job metrics: a job starts with its first cloudlet and ends with its last one.
	 * A job that never completed was rejected; the weighted score counts it as having
	 * waited maxWait. Waits are also given per priority level.
	 */
	private String buildStats() {
		int n = jobs.size();
		double[] start = new double[n], finish = new double[n];
		int[] returned = new int[n];
		Arrays.fill(start, Double.MAX_VALUE);
		for (Cloudlet cloudlet : broker.getCloudletReceivedList()) {
			int j = cloudlet.getGuestId();
			start[j] = Math.min(start[j], cloudlet.getExecStartTime());
			finish[j] = Math.max(finish[j], cloudlet.getFinishTime());
			returned[j]++;
		}
		double sumJct = 0, sumWait = 0, sumGpuWait = 0, sumWeightedWait = 0, sumWeight = 0, scoreNum = 0, scoreDen = 0;
		int completed = 0, gpus = 0;
		TreeMap<Double, double[]> byPriority = new TreeMap<>(); // priority -> {jobs, sum of waits with maxWait for rejected}
		for (Job job : jobs) {
			boolean done = returned[job.id()] == job.numGpus();
			double wait = done ? start[job.id()] - job.arrival() : cfg.maxWait;
			if (done) {
				sumJct += finish[job.id()] - job.arrival();
				sumWait += wait;
				sumGpuWait += wait * job.numGpus();
				sumWeightedWait += wait * job.priority();
				sumWeight += job.priority();
				gpus += job.numGpus();
				completed++;
			}
			scoreNum += wait * job.priority();
			scoreDen += job.priority();
			double[] level = byPriority.computeIfAbsent(job.priority(), p -> new double[2]);
			level[0]++;
			level[1] += wait;
		}
		double avgGpuWait = gpus == 0 ? 0 : sumGpuWait / gpus;
		double avgJct = completed == 0 ? 0 : sumJct / completed;
		double avgWait = completed == 0 ? 0 : sumWait / completed;
		double avgWeightedWait = sumWeight == 0 ? 0 : sumWeightedWait / sumWeight;
		double weightedScore = scoreDen == 0 ? 0 : scoreNum / scoreDen;
		double avgUtil = endClock == 0 ? 0 : datacenter.getUtilIntegral() / endClock;
		StringBuilder levels = new StringBuilder();
		byPriority.forEach((p, v) -> levels.append(levels.length() == 0 ? "" : ", ")
				.append(String.format(Locale.ROOT, "\"%s\": %.3f", p, v[1] / v[0])));
		// Per-job waits in job order, maxWait for a rejected job: what the hand-checked cases compare
		StringBuilder waits = new StringBuilder();
		for (Job job : jobs) {
			boolean done = returned[job.id()] == job.numGpus();
			waits.append(waits.length() == 0 ? "" : ", ").append(
					String.format(Locale.ROOT, "%.3f", done ? start[job.id()] - job.arrival() : cfg.maxWait));
		}
		// Start and finish of every job, -1 for a rejected one: token accounting and per-job checks
		StringBuilder starts = new StringBuilder(), finishes = new StringBuilder();
		for (Job job : jobs) {
			boolean done = returned[job.id()] == job.numGpus();
			starts.append(starts.length() == 0 ? "" : ", ")
					.append(String.format(Locale.ROOT, "%.3f", done ? start[job.id()] : -1.0));
			finishes.append(finishes.length() == 0 ? "" : ", ")
					.append(String.format(Locale.ROOT, "%.3f", done ? finish[job.id()] : -1.0));
		}
		double cpuEnergy = datacenter.getHostCpuEnergyMap().values().stream().mapToDouble(Double::doubleValue).sum();
		double gpuEnergy = datacenter.getHostVideoCardEnergyMap().values().stream()
				.flatMap(m -> m.values().stream()).mapToDouble(Double::doubleValue).sum();
		InvariantChecker inv = datacenter.getInvariants();
		String invariants = inv == null ? "null"
				: String.format(Locale.ROOT, "{\"checks\": %d, \"violations\": %d, \"messages\": [%s]}", inv.getChecks(),
						inv.getViolations(), String.join(", ",
								inv.getMessages().stream().map(m -> "\"" + m.replace("\"", "'") + "\"").toList()));
		return String.format(Locale.ROOT,
				"{\"jobs\": %d, \"completed\": %d, \"rejected\": %d, \"invalid_actions\": %d, \"makespan\": %.3f, "
						+ "\"avg_wait\": %.3f, \"avg_gpu_weighted_wait\": %.3f, \"avg_priority_weighted_wait\": %.3f, "
						+ "\"weighted_score\": %.3f, \"wait_by_priority\": {%s}, \"avg_jct\": %.3f, \"avg_gpu_util\": %.5f, "
						+ "\"energy_j\": %.1f, \"energy_cpu_j\": %.1f, \"energy_gpu_j\": %.1f, \"waits\": [%s], "
						+ "\"starts\": [%s], \"finishes\": [%s], \"invariants\": %s}",
				jobs.size(), completed, datacenter.getRejected(), datacenter.getInvalidActions(), endClock, avgWait,
				avgGpuWait, avgWeightedWait, weightedScore, levels, avgJct, avgUtil, datacenter.getConsumedEnergy(),
				cpuEnergy, gpuEnergy, waits, starts, finishes, invariants);
	}
}
