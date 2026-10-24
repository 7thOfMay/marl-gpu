package org.cloudbus.cloudsim.gym;

import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

import org.cloudbus.cloudsim.Host;
import org.cloudbus.cloudsim.Pe;
import org.cloudbus.cloudsim.core.GuestEntity;
import org.cloudbus.cloudsim.gpu.GpuHost;
import org.cloudbus.cloudsim.gpu.GpuVm;
import org.cloudbus.cloudsim.gpu.GpuVmAllocationPolicy;
import org.cloudbus.cloudsim.gpu.Pgpu;
import org.cloudbus.cloudsim.gpu.Vgpu;
import org.cloudbus.cloudsim.gpu.VgpuScheduler;
import org.cloudbus.cloudsim.gpu.VideoCard;

/**
 * Checks the three allocation invariants of the data center after every
 * placement and release. Let A(t) be the set of allocations in force:
 * <ol>
 * <li><b>Gang</b>: every vGPU of a running job is allocated, on the job's host.</li>
 * <li><b>Capacity</b>: on every host, the jobs' CPU MIPS and RAM fit the host;
 * on every pGPU, the vGPUs' SMs and memory fit the pGPU.</li>
 * <li><b>Disjointness</b>: the SM sets of the vGPUs are pairwise disjoint, each
 * lies on the pGPU the vGPU is mapped to, and an SM is busy iff some vGPU holds it.</li>
 * </ol>
 * <p>The checks read GPUCloudSim's own bookkeeping (host guest lists, the
 * policy's vGPU-host map, the schedulers' pGPU-vGPU and vGPU-SM maps) and
 * cross-check them, so they do not trust any single structure. A violation is
 * recorded, not thrown, so one run reports all of them.</p>
 */
final class InvariantChecker {

	/** Messages kept beyond the count, enough to debug without flooding the stats. */
	private static final int MAX_MESSAGES = 20;

	private long checks;
	private long violations;
	private final List<String> messages = new ArrayList<>();

	/** Checks every invariant on every host; {@code event} and {@code time} label the violations. */
	void check(List<? extends Host> hosts, GpuVmAllocationPolicy policy, String event, double time) {
		checks++;
		for (Host host : hosts) {
			checkHost((GpuHost) host, policy, event, time);
		}
	}

	private void checkHost(GpuHost host, GpuVmAllocationPolicy policy, String event, double time) {
		Map<Vgpu, GpuVm> owners = new IdentityHashMap<>();
		double mips = 0, ram = 0;
		for (GuestEntity guest : host.getGuestList()) {
			GpuVm vm = (GpuVm) guest;
			mips += vm.getMips() * vm.getNumberOfPes();
			ram += vm.getRam();
			// 1. Gang
			for (Vgpu vgpu : vm.getVgpuList()) {
				owners.put(vgpu, vm);
				if (policy.getVgpuHosts().get(vgpu) != host) {
					fail(event, time, "gang: vGPU " + vgpu.getId() + " of job " + vm.getId() + " is not allocated on host "
							+ host.getId());
				} else if (vgpu.getVideoCard() == null || !cards(host).contains(vgpu.getVideoCard())) {
					fail(event, time, "gang: vGPU " + vgpu.getId() + " of job " + vm.getId()
							+ " is on a card outside host " + host.getId());
				}
			}
		}
		// 2. Capacity, host side
		if (mips > host.getTotalMips() + 1e-6) {
			fail(event, time, "capacity: host " + host.getId() + " CPU " + mips + " > " + host.getTotalMips() + " MIPS");
		}
		if (ram > host.getRam()) {
			fail(event, time, "capacity: host " + host.getId() + " RAM " + ram + " > " + host.getRam() + " MB");
		}
		for (VideoCard card : cards(host)) {
			checkCard(host, card.getVgpuScheduler(), owners, event, time);
		}
	}

	private void checkCard(GpuHost host, VgpuScheduler scheduler, Map<Vgpu, GpuVm> owners, String event, double time) {
		Set<Pe> held = Collections.newSetFromMap(new IdentityHashMap<>());
		for (Pgpu pgpu : scheduler.getPgpuList()) {
			Set<Pe> pgpuPes = Collections.newSetFromMap(new IdentityHashMap<>());
			pgpuPes.addAll(pgpu.getPeList());
			int sms = 0, mem = 0;
			for (Vgpu vgpu : scheduler.getPgpuVgpuMap().get(pgpu)) {
				String name = "vGPU " + vgpu.getId() + " on host " + host.getId() + " pGPU " + pgpu.getId();
				if (!owners.containsKey(vgpu)) {
					fail(event, time, "gang: " + name + " belongs to no job running on that host");
				}
				List<Pe> pes = scheduler.getVgpuPeMap().get(vgpu);
				if (pes == null || pes.size() != vgpu.getNumberOfPes()) {
					fail(event, time, "disjoint: " + name + " holds " + (pes == null ? 0 : pes.size()) + " SMs, asks "
							+ vgpu.getNumberOfPes());
					continue;
				}
				// 3. Disjointness, at SM level
				for (Pe pe : pes) {
					if (!pgpuPes.contains(pe)) {
						fail(event, time, "disjoint: " + name + " holds SM " + pe.getId() + " of another pGPU");
					}
					if (!held.add(pe)) {
						fail(event, time, "disjoint: SM " + pe.getId() + " of host " + host.getId() + " pGPU " + pgpu.getId()
								+ " is held by two vGPUs");
					}
				}
				sms += pes.size();
				mem += vgpu.getGddram();
			}
			// 2. Capacity, pGPU side
			if (sms > pgpu.getPeList().size()) {
				fail(event, time, "capacity: host " + host.getId() + " pGPU " + pgpu.getId() + " " + sms + " SMs > "
						+ pgpu.getPeList().size());
			}
			if (mem > pgpu.getGddramProvisioner().getGddram()) {
				fail(event, time, "capacity: host " + host.getId() + " pGPU " + pgpu.getId() + " " + mem + " MB > "
						+ pgpu.getGddramProvisioner().getGddram());
			}
			// A busy SM must be held by a vGPU, and a held SM must be busy: no leak after a release
			for (Pe pe : pgpu.getPeList()) {
				boolean busy = pe.getPeProvisioner().getTotalAllocatedMips() > 0;
				if (busy != held.contains(pe)) {
					fail(event, time, "disjoint: SM " + pe.getId() + " of host " + host.getId() + " pGPU " + pgpu.getId()
							+ (busy ? " is busy but held by no vGPU" : " is held but not busy"));
				}
			}
		}
	}

	private static List<? extends VideoCard> cards(GpuHost host) {
		return host.isGpuEquipped() ? host.getVideoCardAllocationPolicy().getVideoCards() : List.of();
	}

	private void fail(String event, double time, String message) {
		violations++;
		if (messages.size() < MAX_MESSAGES) {
			messages.add(String.format(Locale.ROOT, "t=%.3f %s: %s", time, event, message));
		}
	}

	long getChecks() {
		return checks;
	}

	long getViolations() {
		return violations;
	}

	List<String> getMessages() {
		return messages;
	}
}
