#include "base/time.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "gpu_test.h"
#include "test_kernels.h"

#include <doctest.h>

using namespace am::gpu;
using am::test::must;

TEST_CASE("list_devices reports every device with plausible fields") {
    std::vector<DeviceInfo> devices = must(list_devices());
    REQUIRE_FALSE(devices.empty());
    for (size_t i = 0; i < devices.size(); ++i) {
        const DeviceInfo& d = devices[i];
        INFO("device ", i, ": ", d.name, " ", d.pci_bus_id);
        CHECK(d.ordinal == int(i));
        CHECK_FALSE(d.name.empty());
        CHECK(d.cc_major >= 5);
        CHECK(d.sm_count > 0);
        CHECK(d.vram_total >= (size_t(1) << 30));
        CHECK(d.pci_bus_id.size() >= 12); // [domain:]bus:device.function
        CHECK(d.link_max.gen >= 1);
        CHECK(d.link_max.width >= 1);
        // The engine needs both; startup will reject a device without them.
        CHECK(d.vmm);
        CHECK(d.memops64);
    }
}

TEST_CASE("current_device_info follows the current device") {
    std::vector<DeviceInfo> devices = must(list_devices());
    for (const DeviceInfo& d : devices) {
        set_device(d.ordinal);
        const DeviceInfo& cur = current_device_info();
        CHECK(cur.ordinal == d.ordinal);
        CHECK(cur.pci_bus_id == d.pci_bus_id);
        CHECK(cur.smem_per_block >= size_t(48) * 1024);
        CHECK(cur.smem_per_block_optin >= cur.smem_per_block);
        CHECK(cur.l2_cache_bytes >= size_t(512) * 1024);
    }
    set_device(0);
}

TEST_CASE("kernel_occupancy reports positive resident blocks and decreases with large dynamic smem") {
    set_device(0);
    const DeviceInfo& info = current_device_info();
    const void* fn = am::test::copy_kernel_fn();
    const KernelOccupancy base = kernel_occupancy(fn, 256, 0);
    CHECK(base.blocks_per_sm >= 1);
    const KernelOccupancy heavy = kernel_occupancy(fn, 256, info.smem_per_block);
    CHECK(heavy.blocks_per_sm >= 1);
    CHECK(heavy.blocks_per_sm <= base.blocks_per_sm);
}

TEST_CASE("read_link_now reaches link_max's generation under H2D traffic") {
    std::vector<DeviceInfo> devices = must(list_devices());
    constexpr size_t kBytes = size_t(64) << 20;
    PinnedBuffer src = must(PinnedBuffer::create(kBytes));
    for (const DeviceInfo& d : devices) {
        INFO("device ", d.ordinal, " ", d.pci_bus_id);
        Stream s = must(Stream::create(d.ordinal));
        DeviceBuffer dst = must(DeviceBuffer::create(d.ordinal, kBytes));
        // An idle link drops to Gen1 and needs 100-250 ms of traffic to wake (measured). Read it while a copy is
        // in flight, from 300 ms on, with some slack for a slow retrain.
        am::Stopwatch sw;
        PcieLink now;
        while (sw.elapsed_ms() < 2000) {
            copy_async(dst.data(), src.host(), kBytes, s);
            if (sw.elapsed_ms() >= 300) {
                now = read_link_now(d.pci_bus_id);
                if (now.gen == d.link_max.gen)
                    break;
            }
            s.sync();
        }
        s.sync();
        INFO("read after ", sw.elapsed_ms(), " ms of traffic");
        CHECK(now.gen == d.link_max.gen);
        CHECK(now.width >= 1);
    }
}

TEST_CASE("read_link_now accepts both bus id spellings and zeroes unknown devices") {
    std::vector<DeviceInfo> devices = must(list_devices());
    const std::string& id = devices[0].pci_bus_id;
    std::string domain = id.substr(0, id.find(':'));
    std::string rest = id.substr(id.find(':'));
    std::string short_id = domain.substr(domain.size() - 4) + rest;
    std::string long_id = "0000" + short_id;
    CHECK(read_link_now(short_id).width >= 1);
    CHECK(read_link_now(long_id).width >= 1);

    PcieLink none = read_link_now("0000:ff:1f.7");
    CHECK(none.gen == 0);
    CHECK(none.width == 0);
}
