#include "base/host_memory.h"
#include "base/parallel.h"

#include <atomic>
#include <doctest.h>
#include <mutex>
#include <set>
#include <sys/sysinfo.h>
#include <thread>
#include <vector>

TEST_CASE("parallel_for runs every index exactly once") {
    for (int threads : {1, 2, 7, 64}) {
        for (size_t n : {size_t(0), size_t(1), size_t(5), size_t(1000)}) {
            std::vector<std::atomic<int>> hits(n);
            std::mutex m;
            std::set<std::thread::id> ids;
            am::parallel_for(threads, n, [&](size_t i) {
                hits[i].fetch_add(1);
                std::lock_guard lock(m);
                ids.insert(std::this_thread::get_id());
            });
            for (size_t i = 0; i < n; ++i)
                CHECK(hits[i].load() == 1);
            CHECK(ids.size() <= size_t(threads));
        }
    }
}

TEST_CASE("parallel_for runs on the calling thread when it has one thread") {
    std::set<std::thread::id> ids;
    am::parallel_for(1, 10, [&](size_t) { ids.insert(std::this_thread::get_id()); });
    CHECK(ids == std::set{std::this_thread::get_id()});
}

TEST_CASE("total RAM matches sysinfo and available RAM is positive and below it") {
    auto available = am::available_ram_bytes();
    REQUIRE_MESSAGE(available.ok(), available.error().message);
    struct sysinfo info{};
    REQUIRE(sysinfo(&info) == 0);
    CHECK(available.value() > 0);
    CHECK(available.value() <= uint64_t(info.totalram) * info.mem_unit);

    auto total = am::total_ram_bytes();
    REQUIRE_MESSAGE(total.ok(), total.error().message);
    CHECK(total.value() == uint64_t(info.totalram) * info.mem_unit);
    CHECK(available.value() <= total.value());
}
