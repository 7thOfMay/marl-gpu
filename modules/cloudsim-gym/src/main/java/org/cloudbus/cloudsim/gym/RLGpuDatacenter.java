package org.cloudbus.cloudsim.gym;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.Map.Entry;
import java.util.function.ToDoubleFunction;

import org.cloudbus.cloudsim.DatacenterCharacteristics;
import org.cloudbus.cloudsim.Host;
import org.cloudbus.cloudsim.Pe;
import org.cloudbus.cloudsim.Storage;
import org.cloudbus.cloudsim.VmAllocationPolicy;
import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.gpu.GpuHost;
import org.cloudbus.cloudsim.gpu.GpuVm;
import org.cloudbus.cloudsim.gpu.GpuVmAllocationPolicy;
import org.cloudbus.cloudsim.gpu.Pgpu;
import org.cloudbus.cloudsim.gpu.VideoCard;
import org.cloudbus.cloudsim.gpu.placement.GpuDatacenterEx;

/**
 * A {@link GpuDatacenterEx} whose placement is decided by an external agent.
 *
 * <p>Unlike its parent, which accepts or rejects every VM at the end of its
 * placement window, this data center keeps a waiting queue. At each window it
 * shows the first K queued VMs to a {@link PlacementAgent}, which answers one
 * action per VM: a host index, {@link #DEFER} (stay in the queue) or
 * {@link #REJECT}. An action on a host that cannot fit the VM counts as
 * invalid and the VM stays in the queue. VMs waiting longer than
 * {@code maxWait} are rejected.</p>
 *
 * <p>Besides the plain waiting time it integrates the priority-weighted one:
 * every second a job waits counts its priority (see {@link #setPriority}).</p>
 */
public class RLGpuDatacenter extends GpuDatacenterEx {

	public static final int DEFER = -1;
	public static final int REJECT = -2;

	/** Decides on the queued VMs at each placement window. */
	public interface PlacementAgent {
		int[] decide(RLGpuDatacenter datacenter, List<GpuVm> queue);
	}

	/** A successful placement: the job, when, on which host, and the pGPU of each of its vGPUs. */
	public record Placement(int job, double time, int host, int[] pgpus) {
	}

	private final PlacementAgent agent;
	private final int queueSize;
	private final double maxWait;
	private final InvariantChecker invariants;
	private final List<Placement> placements = new ArrayList<>();

	private int arrived;
	private int completed;
	private int placed;
	private int rejected;
	private int invalidActions;
	private double sumWait;
	private double utilIntegral;
	private double waitIntegral;
	private double weightedWaitIntegral;
	private double lastQueueWeight;
	private ToDoubleFunction<GpuVm> priority = vm -> 1;
	private int lastQueueLength;
	private double lastUtilTime;
	private double lastUtil;

	public RLGpuDatacenter(String name, DatacenterCharacteristics characteristics,
			VmAllocationPolicy vmAllocationPolicy, List<Storage> storageList, double schedulingInterval,
			double placementWindow, PlacementAgent agent, int queueSize, double maxWait, boolean checkInvariants)
			throws Exception {
		super(name, characteristics, vmAllocationPolicy, storageList, schedulingInterval, placementWindow);
		this.agent = agent;
		this.queueSize = queueSize;
		this.maxWait = maxWait;
		this.invariants = checkInvariants ? new InvariantChecker() : null;
	}

	@Override
	protected void processVmCreate(org.cloudbus.cloudsim.core.SimEvent ev, boolean ack) {
		arrived++;
		super.processVmCreate(ev, ack);
	}

	/** A VM is destroyed once all of its cloudlets returned, i.e. when its job completes. */
	@Override
	protected void processVmDestroy(org.cloudbus.cloudsim.core.SimEvent ev, boolean ack) {
		completed++;
		super.processVmDestroy(ev, ack);
		checkInvariants("release");
	}

	private void checkInvariants(String event) {
		if (invariants != null) {
			invariants.check(getHostList(), (GpuVmAllocationPolicy) getVmAllocationPolicy(), event, CloudSim.clock());
		}
	}

	@Override
	protected void runPlacement(List<Entry<GpuVm, Boolean>> queue) {
		accumulateUtilization();
		double now = CloudSim.clock();
		for (Iterator<Entry<GpuVm, Boolean>> it = queue.iterator(); it.hasNext();) {
			Entry<GpuVm, Boolean> entry = it.next();
			if (now - entry.getKey().getArrivalTime() > maxWait) {
				reject(entry);
				it.remove();
			}
		}
		if (queue.isEmpty()) {
			lastQueueLength = 0;
			lastQueueWeight = 0;
			return;
		}
		// New vGPUs may change the MIPS of vGPUs on their pGPUs
		updateGpuTaskProcessing();

		List<Entry<GpuVm, Boolean>> visible = new ArrayList<>(queue.subList(0, Math.min(queueSize, queue.size())));
		int[] actions = agent.decide(this, visible.stream().map(Entry::getKey).toList());

		GpuVmAllocationPolicy policy = (GpuVmAllocationPolicy) getVmAllocationPolicy();
		List<Host> hosts = getHostList();
		for (int i = 0; i < visible.size(); i++) {
			Entry<GpuVm, Boolean> entry = visible.get(i);
			int action = i < actions.length ? actions[i] : DEFER;
			if (action == REJECT) {
				reject(entry);
				queue.remove(entry);
			} else if (action >= 0 && action < hosts.size()) {
				GpuVm vm = entry.getKey();
				if (policy.allocateHostForGuest(vm, hosts.get(action))) {
					placed++;
					sumWait += now - vm.getArrivalTime();
					placements.add(new Placement(vm.getId(), now, action, vm.getVgpuList().stream()
							.mapToInt(v -> v.getVideoCard().getVgpuScheduler().getPgpuForVgpu(v).getId()).toArray()));
					processVmCreate(vm, entry.getValue(), true);
					queue.remove(entry);
				} else {
					invalidActions++;
				}
				// A refused placement must roll back completely, so check after both outcomes
				checkInvariants("place job " + vm.getId() + " on host " + action);
			} else if (action != DEFER) {
				invalidActions++;
			}
		}
		refreshGpuTaskProcessing();
		checkInvariants("window");
		lastUtil = gpuUtilization();
		lastQueueLength = queue.size();
		lastQueueWeight = queue.stream().mapToDouble(e -> priority.applyAsDouble(e.getKey())).sum();
	}

	private void reject(Entry<GpuVm, Boolean> entry) {
		rejected++;
		processVmCreate(entry.getKey(), entry.getValue(), false);
	}

	/**
	 * Integrates, since the last window, the SM utilization and the number of
	 * waiting jobs, both as left after the last placement (piecewise constant).
	 * The second integral is the total waiting time, in job-seconds; the third
	 * weighs each waiting job by its priority.
	 */
	private void accumulateUtilization() {
		double now = CloudSim.clock();
		utilIntegral += lastUtil * (now - lastUtilTime);
		waitIntegral += lastQueueLength * (now - lastUtilTime);
		weightedWaitIntegral += lastQueueWeight * (now - lastUtilTime);
		lastUtilTime = now;
		lastUtil = gpuUtilization();
	}

	/** Fraction of SMs of the data center that are allocated to vGPUs. */
	public double gpuUtilization() {
		int total = 0, used = 0;
		for (Host host : this.<Host>getHostList()) {
			for (Pgpu pgpu : pgpus(host)) {
				for (Pe pe : pgpu.getPeList()) {
					total++;
					if (pe.getPeProvisioner().getTotalAllocatedMips() > 0) {
						used++;
					}
				}
			}
		}
		return total == 0 ? 0 : (double) used / total;
	}

	public static List<Pgpu> pgpus(Host host) {
		List<Pgpu> result = new ArrayList<>();
		GpuHost gpuHost = (GpuHost) host;
		if (gpuHost.isGpuEquipped()) {
			for (VideoCard videoCard : gpuHost.getVideoCardAllocationPolicy().getVideoCards()) {
				result.addAll(videoCard.getVgpuScheduler().getPgpuList());
			}
		}
		return result;
	}

	public int getArrived() {
		return arrived;
	}

	public int getCompleted() {
		return completed;
	}

	public int getPlaced() {
		return placed;
	}

	public int getRejected() {
		return rejected;
	}

	public int getInvalidActions() {
		return invalidActions;
	}

	public double getSumWait() {
		return sumWait;
	}

	public double getWaitIntegral() {
		return waitIntegral;
	}

	public double getWeightedWaitIntegral() {
		return weightedWaitIntegral;
	}

	/** Priority (waiting-time weight) of a queued VM; 1 for every VM by default. */
	public void setPriority(ToDoubleFunction<GpuVm> priority) {
		this.priority = priority;
	}

	public double getUtilIntegral() {
		return utilIntegral;
	}

	public int getQueueLength() {
		return getNewVms().size();
	}

	public List<Placement> getPlacements() {
		return placements;
	}

	/** Null when the invariants are not checked. */
	InvariantChecker getInvariants() {
		return invariants;
	}
}
