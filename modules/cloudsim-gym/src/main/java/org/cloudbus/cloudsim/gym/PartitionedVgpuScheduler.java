package org.cloudbus.cloudsim.gym;

import java.util.List;

import org.cloudbus.cloudsim.Pe;
import org.cloudbus.cloudsim.gpu.Pgpu;
import org.cloudbus.cloudsim.gpu.Vgpu;
import org.cloudbus.cloudsim.gpu.VgpuScheduler;
import org.cloudbus.cloudsim.gpu.performance.PerformanceVgpuSchedulerSpaceShared;
import org.cloudbus.cloudsim.gpu.performance.models.PerformanceModel;
import org.cloudbus.cloudsim.gpu.selection.PgpuSelectionPolicy;

/**
 * Space-shared vGPU scheduler that lets several vGPUs partition one pGPU.
 *
 * <p>{@code VgpuSchedulerSpaceShared.isSuitable} compares the requested MIPS
 * with the SMs at indices 0..n-1 of the pGPU instead of with its free SMs, while
 * {@code allocatePgpuForVgpu} does allocate free SMs. Once SM 0 is taken, every
 * other vGPU is refused, so a pGPU holds a single vGPU whatever its size. This
 * class checks the free SMs, matching the allocation.</p>
 */
public class PartitionedVgpuScheduler extends PerformanceVgpuSchedulerSpaceShared {

	public PartitionedVgpuScheduler(String videoCardType, List<Pgpu> pgpuList,
			PgpuSelectionPolicy pgpuSelectionPolicy, PerformanceModel<VgpuScheduler, Vgpu> performanceModel) {
		super(videoCardType, pgpuList, pgpuSelectionPolicy, performanceModel);
	}

	@Override
	public boolean isSuitable(Pgpu pgpu, Vgpu vgpu) {
		if (!pgpu.getGddramProvisioner().isSuitableForVgpu(vgpu, vgpu.getCurrentRequestedGddram())
				|| !pgpu.getBwProvisioner().isSuitableForVgpu(vgpu, vgpu.getCurrentRequestedBw())) {
			return false;
		}
		List<Double> mipsShare = vgpu.getCurrentRequestedMips();
		List<Pe> freePes = pgpu.getPeList().stream()
				.filter(pe -> pe.getPeProvisioner().getTotalAllocatedMips() == 0).toList();
		if (freePes.size() < mipsShare.size()) {
			return false;
		}
		for (int i = 0; i < mipsShare.size(); i++) {
			if (mipsShare.get(i) > freePes.get(i).getPeProvisioner().getAvailableMips()) {
				return false;
			}
		}
		return true;
	}
}
