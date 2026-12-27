#include "gpu/device.h"

#include "base/log.h"
#include "gpu/cuda_check.h"

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <unordered_map>

#if defined(__SANITIZE_ADDRESS__)
// Debug builds only. This file is linked into every program that uses the module (init() lives here), so ASan
// builds run without setting environment variables.
// cudart maps memory inside ASan's shadow gap: without this, cuInit fails with CUDA_ERROR_OUT_OF_MEMORY.
extern "C" const char* __asan_default_options() {
    return "protect_shadow_gap=0";
}
// The driver keeps allocations for the life of the process. This also hides CUDA objects we leak (streams,
// events, allocations), so only direct heap leaks in our own code are reported.
extern "C" const char* __lsan_default_suppressions() {
    return "leak:libcuda.so\n";
}
extern "C" const char* __lsan_default_options() {
    return "print_suppressions=0";
}
#endif

namespace am::gpu {

namespace detail {

void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess)
        fatal("CUDA error in {}: {} ({})", what, cudaGetErrorName(err), cudaGetErrorString(err));
}

void check(CUresult err, const char* what) {
    if (err == CUDA_SUCCESS)
        return;
    const char* name = "unknown";
    const char* text = "unknown";
    cuGetErrorName(err, &name);
    cuGetErrorString(err, &text);
    fatal("CUDA error in {}: {} ({})", what, name, text);
}

Error error(cudaError_t err, const char* what) {
    cudaGetLastError();
    return make_error("{} failed: {} ({})", what, cudaGetErrorName(err), cudaGetErrorString(err));
}

Error error(CUresult err, const char* what) {
    const char* name = "unknown";
    const char* text = "unknown";
    cuGetErrorName(err, &name);
    cuGetErrorString(err, &text);
    return make_error("{} failed: {} ({})", what, name, text);
}

Status init() {
    static const Status status = []() -> Status {
        // With lazy loading, a kernel's first launch can deadlock behind a blocked stream wait (measured). The
        // driver reads this once, at initialization.
        setenv("CUDA_MODULE_LOADING", "EAGER", 1);
        AM_CUDA_TRY(cuInit(0));
        CUmoduleLoadingMode mode{};
        AM_CUDA_TRY(cuModuleGetLoadingMode(&mode));
        if (mode != CU_MODULE_EAGER_LOADING)
            return make_error("CUDA modules load lazily: CUDA was initialized before the gpu module");
        return {};
    }();
    return status;
}

DeviceGuard::DeviceGuard(int device) : device_(device) {
    AM_CUDA(cudaGetDevice(&prev_));
    if (prev_ != device_)
        AM_CUDA(cudaSetDevice(device_));
}

DeviceGuard::~DeviceGuard() {
    if (prev_ != device_)
        AM_CUDA(cudaSetDevice(prev_));
}

} // namespace detail

namespace {

// The one place that maps a PCIe link speed to a generation.
struct PcieSpeed {
    double gts;
    int gen;
};
constexpr PcieSpeed kPcieSpeeds[] = {{2.5, 1}, {5.0, 2}, {8.0, 3}, {16.0, 4}, {32.0, 5}, {64.0, 6}};

// CUDA spells the domain with 4 or 8 hex digits and may use upper case; sysfs uses 4 and lower case.
std::string sysfs_bus_id(const std::string& pci_bus_id) {
    std::string id = pci_bus_id;
    size_t colon = id.find(':');
    if (colon != std::string::npos && colon > 4)
        id.erase(0, colon - 4);
    for (char& c : id)
        c = char(std::tolower(static_cast<unsigned char>(c)));
    return id;
}

// Missing or unreadable files leave the field 0.
PcieLink read_link(const std::string& pci_bus_id, const char* speed_file, const char* width_file) {
    std::string dir = "/sys/bus/pci/devices/" + sysfs_bus_id(pci_bus_id) + "/";
    PcieLink link;
    double gts = 0;
    std::ifstream(dir + speed_file) >> gts;
    for (const PcieSpeed& s : kPcieSpeeds)
        if (gts == s.gts)
            link.gen = s.gen;
    std::ifstream(dir + width_file) >> link.width;
    return link;
}

int device_attribute(CUdevice dev, CUdevice_attribute attr) {
    int value = 0;
    AM_CUDA(cuDeviceGetAttribute(&value, attr, dev));
    return value;
}

} // namespace

Result<std::vector<DeviceInfo>> list_devices() {
    AM_CHECK(detail::init());
    int count = 0;
    AM_CUDA_TRY(cudaGetDeviceCount(&count));
    std::vector<DeviceInfo> devices;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        AM_CUDA_TRY(cudaGetDeviceProperties(&prop, i));
        char bus_id[32] = {};
        AM_CUDA_TRY(cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), i));
        CUdevice dev = 0;
        AM_CUDA_TRY(cuDeviceGet(&dev, i));

        DeviceInfo info;
        info.ordinal = i;
        info.name = prop.name;
        info.cc_major = prop.major;
        info.cc_minor = prop.minor;
        info.sm_count = prop.multiProcessorCount;
        info.smem_per_block = prop.sharedMemPerBlock;
        info.smem_per_block_optin = prop.sharedMemPerBlockOptin;
        info.l2_cache_bytes = prop.l2CacheSize > 0 ? size_t(prop.l2CacheSize) : 0;
        info.vram_total = prop.totalGlobalMem;
        CUmemAllocationProp alloc{};
        alloc.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        alloc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        alloc.location.id = i;
        AM_CUDA_TRY(cuMemGetAllocationGranularity(&info.vram_granularity, &alloc, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        info.pci_bus_id = bus_id;
        info.link_max = read_link(info.pci_bus_id, "max_link_speed", "max_link_width");
        info.vmm = device_attribute(dev, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED) != 0;
        info.memops64 = device_attribute(dev, CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS) != 0;
        devices.push_back(std::move(info));
    }
    return devices;
}

PcieLink read_link_now(const std::string& pci_bus_id) {
    return read_link(pci_bus_id, "current_link_speed", "current_link_width");
}

bool can_access_peer(int device, int peer) {
    if (!detail::init().ok())
        return false;
    int can = 0;
    cudaError_t err = cudaDeviceCanAccessPeer(&can, device, peer);
    if (err == cudaErrorInvalidDevice) {
        cudaGetLastError();
        return false;
    }
    AM_CUDA(err);
    return can != 0;
}

void set_device(int device) {
    if (Status s = detail::init(); !s.ok())
        fatal("set_device({}): {}", device, s.error().message);
    AM_CUDA(cudaSetDevice(device));
}

const DeviceInfo& current_device_info() {
    static const std::vector<DeviceInfo> devices = [] {
        Result<std::vector<DeviceInfo>> r = list_devices();
        if (!r.ok())
            fatal("current_device_info: {}", r.error().message);
        return std::move(r).value();
    }();
    int device = 0;
    AM_CUDA(cudaGetDevice(&device));
    return devices.at(size_t(device));
}

KernelOccupancy kernel_occupancy(const void* fn, int threads, size_t dynamic_smem) {
    if (Status s = detail::init(); !s.ok())
        fatal("kernel_occupancy: {}", s.error().message);
    cudaFuncAttributes attr{};
    AM_CUDA(cudaFuncGetAttributes(&attr, fn));
    int blocks = 0;
    AM_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, threads, dynamic_smem));
    return {.blocks_per_sm = blocks, .static_smem = attr.sharedSizeBytes};
}

size_t vram_free(int device) {
    if (Status s = detail::init(); !s.ok())
        fatal("vram_free({}): {}", device, s.error().message);
    detail::DeviceGuard guard(device);
    size_t free = 0;
    size_t total = 0;
    AM_CUDA(cudaMemGetInfo(&free, &total));
    return free;
}

size_t vram_allocatable(int device) {
    const size_t free = vram_free(device);
    detail::DeviceGuard guard(device);
    const size_t unit = current_device_info().vram_granularity;
    const auto fits = [&](size_t units) {
        void* p = nullptr;
        const cudaError_t err = cudaMalloc(&p, units * unit);
        if (err == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            return false;
        }
        AM_CUDA(err); // anything but "out of memory" is a real error
        AM_CUDA(cudaFree(p));
        return true;
    };
    // The driver keeps back little, so step down from the top in doubling steps, then bisect: few large trials.
    size_t hi = free / unit + 1; // in units: hi doesn't fit, lo does
    size_t lo = 0;
    for (size_t step = 1; hi > 1; step *= 2) {
        const size_t try_units = hi > step ? hi - step : 0;
        if (try_units == 0 || fits(try_units)) {
            lo = try_units;
            break;
        }
        hi = try_units;
    }
    while (hi - lo > 1) {
        const size_t mid = lo + (hi - lo) / 2;
        (fits(mid) ? lo : hi) = mid;
    }
    return lo * unit;
}

size_t context_bytes(int device) {
    static std::mutex mu;
    static std::unordered_map<int, size_t> cache;
    {
        std::lock_guard<std::mutex> lock(mu);
        if (auto it = cache.find(device); it != cache.end())
            return it->second;
    }
    const size_t before = vram_free(device);
    detail::DeviceGuard guard(device);
    CUdevice dev = 0;
    AM_CUDA(cuDeviceGet(&dev, device));
    CUcontext ctx = nullptr;
    // Explicit _v4: CUDA 12.x maps cuCtxCreate to the 3-arg _v2, while CUDA 13+ maps it to _v4 (available since 12.5).
    AM_CUDA(cuCtxCreate_v4(&ctx, nullptr, 0, dev));
    // The runtime binds to the current context: initializing it there loads the modules, as in the primary one.
    AM_CUDA(cudaFree(nullptr));
    size_t after = 0;
    size_t total = 0;
    AM_CUDA(cuMemGetInfo(&after, &total));
    AM_CUDA(cuCtxDestroy(ctx));
    AM_CUDA(cudaSetDevice(device));
    const size_t bytes = before > after ? before - after : 0;
    std::lock_guard<std::mutex> lock(mu);
    cache[device] = bytes;
    return bytes;
}

void check_last_error(const char* what) {
    detail::check(cudaGetLastError(), what);
}

} // namespace am::gpu
