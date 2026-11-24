package org.cloudbus.cloudsim.gym;

import java.util.ArrayList;
import java.util.LinkedList;
import java.util.List;

import org.cloudbus.cloudsim.DatacenterCharacteristics;
import org.cloudbus.cloudsim.Pe;
import org.cloudbus.cloudsim.Storage;
import org.cloudbus.cloudsim.UtilizationModelFull;
import org.cloudbus.cloudsim.VmSchedulerTimeShared;
import org.cloudbus.cloudsim.gpu.BusTags;
import org.cloudbus.cloudsim.gpu.GpuCloudlet;
import org.cloudbus.cloudsim.gpu.GpuCloudletSchedulerTimeShared;
import org.cloudbus.cloudsim.gpu.GpuHostTags;
import org.cloudbus.cloudsim.gpu.GpuTask;
import org.cloudbus.cloudsim.gpu.GpuTaskSchedulerLeftover;
import org.cloudbus.cloudsim.gpu.GpuVm;
import org.cloudbus.cloudsim.gpu.GpuVmAllocationPolicySimple;
import org.cloudbus.cloudsim.gpu.Pgpu;
import org.cloudbus.cloudsim.gpu.Vgpu;
import org.cloudbus.cloudsim.gpu.performance.PerformanceVgpuSchedulerSpaceShared;
import org.cloudbus.cloudsim.gpu.performance.models.PerformanceModelGpuNull;
import org.cloudbus.cloudsim.gpu.VideoCard;
import org.cloudbus.cloudsim.gpu.VideoCardTags;
import org.cloudbus.cloudsim.gpu.allocation.VideoCardAllocationPolicySimple;
import org.cloudbus.cloudsim.gpu.power.PowerGpuHost;
import org.cloudbus.cloudsim.gpu.power.PowerVideoCard;
import org.cloudbus.cloudsim.gpu.power.PowerVideoCardTags;
import org.cloudbus.cloudsim.gpu.power.models.GpuHostPowerModelLinear;
import org.cloudbus.cloudsim.gpu.provisioners.GpuBwProvisionerShared;
import org.cloudbus.cloudsim.gpu.provisioners.GpuGddramProvisionerSimple;
import org.cloudbus.cloudsim.gpu.provisioners.GpuPeProvisionerSimple;
import org.cloudbus.cloudsim.gpu.provisioners.VideoCardBwProvisionerShared;
import org.cloudbus.cloudsim.gpu.selection.PgpuSelectionPolicySimple;
import org.cloudbus.cloudsim.provisioners.BwProvisionerSimple;
import org.cloudbus.cloudsim.provisioners.PeProvisionerSimple;
import org.cloudbus.cloudsim.provisioners.RamProvisionerSimple;

/**
 * Builds the simulated cluster and turns {@link Job}s into GPUCloudSim
 * entities. Every host is a dual Xeon 8380 with {@code cardsPerHost} NVIDIA A16s. vGPUs are
 * space-shared: a vGPU owns its SMs and memory, so several small vGPUs can
 * share one pGPU.
 */
final class ClusterFactory {

	/** CPU cores and RAM of a host; a job's VM asks for its own (Job.cpuCores, Job.ramMb). */
	static final int HOST_CORES = GpuHostTags.DUAL_INTEL_XEON_PLATINUM_8380_NUM_PES;
	static final int HOST_RAM_MB = GpuHostTags.DUAL_INTEL_XEON_PLATINUM_8380_RAM;
	/**
	 * Network bandwidth of a job VM (MB/s). It was 125, which with the host's 3,125 MB/s capped a host at
	 * 25 jobs, a limit the network is not modelled well enough to justify; 1 MB/s keeps the check
	 * without ever binding (no job set had more than 20 VMs on a host before, so no result changes).
	 */
	private static final long VM_BW = 1;
	private static final long VM_IMAGE_MB = 10 * 1024;
	/**
	 * Shortest CPU phase of a job (s). A CPU phase shorter than CloudSim's minimum time
	 * between events (0.01 s) never ends, so the job's GPU task never starts; 0.02 s works.
	 */
	static final double MIN_CPU_SECONDS = 0.02;
	/**
	 * Shortest GPU run of a job (s), for the same reason: a GPU task of 0.01 s or less never
	 * reports its end, so its GPUs stay taken until some other event comes (the simulation
	 * hangs when none does). Found by validation.queueing; trace jobs last at least 1 s.
	 */
	static final double MIN_GPU_SECONDS = 0.02;

	private ClusterFactory() {
	}

	static RLGpuDatacenter createDatacenter(GymConfig cfg, RLGpuDatacenter.PlacementAgent agent) throws Exception {
		if (cfg.pgpusPerCard < 1 || cfg.pgpusPerCard > VideoCardTags.NVIDIA_A16_CARD_GPUS) {
			throw new IllegalArgumentException("pgpusPerCard must be 1.." + VideoCardTags.NVIDIA_A16_CARD_GPUS);
		}
		List<PowerGpuHost> hosts = new ArrayList<>();
		for (int hostId = 0; hostId < cfg.numHosts; hostId++) {
			hosts.add(createHost(hostId, cfg));
		}
		LinkedList<Storage> storageList = new LinkedList<>();
		DatacenterCharacteristics characteristics = new DatacenterCharacteristics("x86", "Linux", "KVM", hosts, 0, 0,
				0, 0, 0);
		RLGpuDatacenter datacenter = new RLGpuDatacenter("Datacenter", characteristics,
				new GpuVmAllocationPolicySimple(hosts), storageList, cfg.schedulingInterval, cfg.placementWindow, agent,
				cfg.queueSize, cfg.maxWait, cfg.checkInvariants);
		datacenter.setPowerSavingMode(cfg.powerSaving);
		return datacenter;
	}

	private static PowerGpuHost createHost(int hostId, GymConfig cfg) {
		List<Pe> peList = new ArrayList<>();
		for (int peId = 0; peId < GpuHostTags.DUAL_INTEL_XEON_PLATINUM_8380_NUM_PES; peId++) {
			peList.add(new Pe(peId, new PeProvisionerSimple(GpuHostTags.DUAL_INTEL_XEON_PLATINUM_8380_PE_MIPS)));
		}
		List<VideoCard> videoCards = new ArrayList<>();
		for (int videoCardId = 0; videoCardId < cfg.cardsPerHost; videoCardId++) {
			videoCards.add(createA16(videoCardId, cfg.pgpusPerCard, cfg.partitionedVgpu, cfg.gpuPowerGate));
		}
		return new PowerGpuHost(hostId, GpuHostTags.DUAL_INTEL_XEON_PLATINUM_8380_A16,
				new RamProvisionerSimple(GpuHostTags.DUAL_INTEL_XEON_PLATINUM_8380_RAM),
				new BwProvisionerSimple(GpuHostTags.DUAL_INTEL_XEON_PLATINUM_8380_BW),
				GpuHostTags.DUAL_INTEL_XEON_PLATINUM_8380_STORAGE, peList, new VmSchedulerTimeShared(peList),
				new VideoCardAllocationPolicySimple(videoCards),
				new GpuHostPowerModelLinear(GpuHostTags.DUAL_INTEL_XEON_PLATINUM_8380_MAX_POWER,
						GpuHostTags.DUAL_INTEL_XEON_PLATINUM_8380_STATIC_POWER_PERCENT));
	}

	/**
	 * An A16 with its first numPgpus pGPUs; partitioned picks the fixed vGPU scheduler, powerGate
	 * makes idle pGPUs draw nothing.
	 */
	private static PowerVideoCard createA16(int videoCardId, int numPgpus, boolean partitioned, boolean powerGate) {
		List<Pgpu> pgpus = new ArrayList<>();
		for (int pgpuId = 0; pgpuId < numPgpus; pgpuId++) {
			List<Pe> pes = new ArrayList<>();
			for (int peId = 0; peId < VideoCardTags.NVIDIA_A16_CARD_GPU_PES; peId++) {
				pes.add(new Pe(peId, new GpuPeProvisionerSimple(VideoCardTags.NVIDIA_A16_CARD_PE_MIPS)));
			}
			// pGPU ids are unique within the host
			pgpus.add(new Pgpu(videoCardId * numPgpus + pgpuId, VideoCardTags.NVIDIA_A16_GPU_TYPE, pes,
					new GpuGddramProvisionerSimple(VideoCardTags.NVIDIA_A16_CARD_GPU_MEM),
					new GpuBwProvisionerShared(VideoCardTags.NVIDIA_A16_CARD_BW_PER_BUS)));
		}
		PerformanceVgpuSchedulerSpaceShared vgpuScheduler = partitioned
				? new PartitionedVgpuScheduler(VideoCardTags.NVIDIA_A16_CARD, pgpus, new PgpuSelectionPolicySimple(),
						new PerformanceModelGpuNull())
				: new PerformanceVgpuSchedulerSpaceShared(VideoCardTags.NVIDIA_A16_CARD, pgpus,
						new PgpuSelectionPolicySimple(), new PerformanceModelGpuNull());
		return new PowerVideoCard(videoCardId, VideoCardTags.NVIDIA_A16_CARD, vgpuScheduler,
				new VideoCardBwProvisionerShared(BusTags.PCI_E_4_X16_BW), PowerVideoCardTags.getA16PowerModel(powerGate));
	}

	/** vGPU and cloudlet ids of a job: job id * MAX_GPUS_PER_JOB + index of the GPU. */
	static final int MAX_GPUS_PER_JOB = 64;

	/** A job is one VM with one vGPU per requested GPU; the VM is placed only if all of them fit. */
	static GpuVm createVm(Job job, int brokerId) {
		GpuVm vm = new GpuVm(job.id(), brokerId, GpuHostTags.DUAL_INTEL_XEON_PLATINUM_8380_PE_MIPS,
				job.cpuCores(), job.ramMb(), VM_BW, VM_IMAGE_MB, "KVM", "Job",
				new GpuCloudletSchedulerTimeShared());
		long bw = VideoCardTags.NVIDIA_A16_CARD_BW_PER_BUS * job.sms() / VideoCardTags.NVIDIA_A16_CARD_GPU_PES;
		for (int g = 0; g < job.numGpus(); g++) {
			vm.addVgpu(new Vgpu(job.id() * MAX_GPUS_PER_JOB + g, VideoCardTags.NVIDIA_A16_CARD_PE_MIPS, job.sms(),
					job.memMb(), bw, job.sms() + "SM-" + job.memMb() / 1024 + "GB", new GpuTaskSchedulerLeftover(),
					BusTags.PCI_E_4_X16_BW));
		}
		vm.setArrivalTime(job.arrival());
		return vm;
	}

	/** One cloudlet per vGPU, all of the same length, like data-parallel workers. */
	static List<GpuCloudlet> createCloudlets(Job job, int brokerId, double cpuSeconds) {
		List<GpuCloudlet> cloudlets = new ArrayList<>(job.numGpus());
		// One block per SM, each lasting the job's duration
		long blockLength = (long) (VideoCardTags.NVIDIA_A16_CARD_PE_MIPS * Math.max(job.duration(), MIN_GPU_SECONDS));
		long length = (long) (GpuHostTags.DUAL_INTEL_XEON_PLATINUM_8380_PE_MIPS * Math.max(cpuSeconds, MIN_CPU_SECONDS));
		for (int g = 0; g < job.numGpus(); g++) {
			int id = job.id() * MAX_GPUS_PER_JOB + g;
			GpuTask gpuTask = new GpuTask(id, blockLength, job.sms(), 1024, 1024, job.memMb(),
					new UtilizationModelFull(), new UtilizationModelFull(), new UtilizationModelFull());
			gpuTask.setVgpuId(id);
			GpuCloudlet cloudlet = new GpuCloudlet(id, length, 1, 300, 300, new UtilizationModelFull(),
					new UtilizationModelFull(), new UtilizationModelFull(), gpuTask, false);
			cloudlet.setUserId(brokerId);
			cloudlet.setVmId(job.id());
			cloudlets.add(cloudlet);
		}
		return cloudlets;
	}
}
