#pragma once

#include "base/result.h"

#include <cstddef>
#include <string>
#include <vector>

namespace am::gpu {

struct PcieLink {
    int gen = 0;
    int width = 0;
};

struct DeviceInfo {
    int ordinal = 0;
    std::string name;
    int cc_major = 0;
    int cc_minor = 0;
    int sm_count = 0;
    size_t smem_per_block = 0;       // shared memory per block without opting in
    size_t smem_per_block_optin = 0; // max. shared memory per block after opting in (cudaFuncSetAttribute)
    size_t l2_cache_bytes = 0;       // L2 cache size in bytes (0 if unreported)
    size_t vram_total = 0;
    size_t vram_granularity = 0; // allocations take whole units of this
    std::string pci_bus_id;
    PcieLink link_max;     // from sysfs max_link_speed; max_link_width can overstate the slot (measured), see link_now
    bool vmm = false;      // CUDA virtual memory management
    bool memops64 = false; // 64-bit stream memops (doorbells)
};

// All visible devices. Fails if the CUDA driver is missing.
Result<std::vector<DeviceInfo>> list_devices();

// The link's current state. Idle links drop to Gen1 after 1-3 s and need 100-250 ms of traffic to
// return to full speed (measured), so callers measuring bandwidth wake the link first.
PcieLink read_link_now(const std::string& pci_bus_id);

bool can_access_peer(int device, int peer);

// Makes `device` current for the calling thread. The engine thread switches between devices per launch.
void set_device(int device);

// The current device's info, from list_devices() cached at first use. Kernels read device properties only
// through this, never from CUDA. Calls fatal() if the device can't be queried.
const DeviceInfo& current_device_info();

struct KernelOccupancy {
    int blocks_per_sm = 0;
    size_t static_smem = 0; // the kernel's statically allocated shared memory
};

// Occupancy and static shared memory of the __global__ function `fn` with `threads` threads and `dynamic_smem`
// bytes of dynamic shared memory. Kernels use this for their startup log instead of calling CUDA themselves.
KernelOccupancy kernel_occupancy(const void* fn, int threads, size_t dynamic_smem = 0);

// Free VRAM on `device` now, as the driver reports it. Creates the device's primary context on first use, so the
// first call already sees the context's own memory as used. Calls fatal() on a CUDA error.
size_t vram_free(int device);

// The largest single allocation the driver grants on `device` now, found by trying, in whole granularity units.
// The driver keeps part of what vram_free() reports for itself. Slow (large trial allocations): startup only. Any
// CUDA error other than running out of memory is fatal.
size_t vram_allocatable(int device);

// The VRAM one CUDA context takes on `device`, measured as the drop in free VRAM when a second context is created and
// initialized there; the primary context then holds about as much. Startup only.
size_t context_bytes(int device);

// Checks the last CUDA error and calls fatal() on any: CUDA errors are unrecoverable (ARCHITECTURE.md section 9).
void check_last_error(const char* what);

} // namespace am::gpu
