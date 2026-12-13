// Unit tests for runtime::RowStore on a synthetic temp file (no GPU required).

#include "gguf/quant.h"
#include "runtime/row_store.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <doctest.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace am;

namespace {

struct TempFile {
    std::filesystem::path path;

    TempFile(const char* tag, const std::vector<uint8_t>& bytes) {
        path = std::filesystem::temp_directory_path() /
               ("automoe_row_store_test_" + std::string(tag) + "_" + std::to_string(::getpid()) + ".bin");
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        REQUIRE(f.good());
        f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        REQUIRE(f.good());
    }

    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

} // namespace

TEST_CASE("RowStore: open validation, dedupe, multi-threaded gather, and out-of-range rejection") {
    constexpr int64_t kCols = 128; // Q8_0: 4 blocks * 34 B = 136 B per row
    constexpr int64_t kRows = 256;
    constexpr uint64_t kFileOff = 137; // intentionally unaligned offset
    const QuantInfo* qi = quant_info(QuantType::Q8_0);
    REQUIRE(qi != nullptr);
    const uint64_t rb = row_bytes(*qi, kCols);
    REQUIRE(rb == 136);

    // Deterministic synthetic table bytes: row r byte b = (r * 31 + b * 7 + 13) & 0xFF.
    std::vector<uint8_t> file_bytes(size_t(kFileOff + uint64_t(kRows) * rb), 0xAA);
    for (int64_t r = 0; r < kRows; ++r) {
        for (uint64_t b = 0; b < rb; ++b)
            file_bytes[size_t(kFileOff + uint64_t(r) * rb + b)] = uint8_t((r * 31 + int64_t(b) * 7 + 13) & 0xFF);
    }
    TempFile tf("synth", file_bytes);

    TensorInfo info{};
    info.name = "per_layer_token_embd.weight";
    info.type = QuantType::Q8_0;
    info.n_dims = 2;
    info.ne = {kCols, kRows, 1, 1};
    info.bytes = uint64_t(kRows) * rb;
    info.file_offset = kFileOff;

    // Invalid open arguments fail loudly.
    CHECK(!RowStore::open(info, "/nonexistent/automoe_missing_file.bin", 4).ok());
    CHECK(!RowStore::open(info, tf.path.string(), 0).ok());

    TensorInfo too_big = info;
    too_big.ne[1] = kRows + 1;
    too_big.bytes = uint64_t(too_big.ne[1]) * rb;
    CHECK(!RowStore::open(too_big, tf.path.string(), 2).ok());

    TensorInfo bad_dims = info;
    bad_dims.n_dims = 1;
    CHECK(!RowStore::open(bad_dims, tf.path.string(), 2).ok());

    for (int threads : {1, 4, 8}) {
        auto res = RowStore::open(info, tf.path.string(), threads);
        REQUIRE(res.ok());
        RowStore store = std::move(res.value());
        CHECK(store.row_bytes() == rb);
        CHECK(store.n_rows() == kRows);

        // Empty gather is a no-op even with nullptr dst.
        CHECK(store.gather({}, nullptr).ok());

        // Small gather with duplicates (linear dedupe path, <= 64 rows).
        const std::vector<int64_t> small_rows{5, 0, 5, 255, 17, 0, 5, 17, 42};
        std::vector<uint8_t> dst(small_rows.size() * size_t(rb), 0);
        REQUIRE(store.gather(small_rows, dst.data()).ok());
        for (size_t i = 0; i < small_rows.size(); ++i) {
            const uint8_t* expected = file_bytes.data() + kFileOff + uint64_t(small_rows[i]) * rb;
            CHECK(std::memcmp(dst.data() + i * size_t(rb), expected, size_t(rb)) == 0);
        }

        // Large gather (> 64 rows, unordered_map dedupe path) with heavy repetition.
        std::vector<int64_t> large_rows;
        large_rows.reserve(300);
        for (int i = 0; i < 300; ++i)
            large_rows.push_back((i * 19) % 64); // 64 unique rows repeated ~4-5x
        std::vector<uint8_t> large_dst(large_rows.size() * size_t(rb), 0);
        REQUIRE(store.gather(large_rows, large_dst.data()).ok());
        for (size_t i = 0; i < large_rows.size(); ++i) {
            const uint8_t* expected = file_bytes.data() + kFileOff + uint64_t(large_rows[i]) * rb;
            CHECK(std::memcmp(large_dst.data() + i * size_t(rb), expected, size_t(rb)) == 0);
        }

        // Out-of-range row ids are rejected before I/O.
        const std::vector<int64_t> neg_row{0, -1, 2};
        CHECK(!store.gather(neg_row, dst.data()).ok());
        const std::vector<int64_t> oob_row{0, kRows};
        CHECK(!store.gather(oob_row, dst.data()).ok());
        CHECK(!store.gather(small_rows, nullptr).ok());
    }
}

TEST_CASE("RowStore: start_async + wait_async parity, io_threads=1 non-blocking, I/O error, and watchdog") {
    constexpr int64_t kCols = 128;
    constexpr int64_t kRows = 256;
    constexpr uint64_t kFileOff = 137;
    const QuantInfo* qi = quant_info(QuantType::Q8_0);
    REQUIRE(qi != nullptr);
    const uint64_t rb = row_bytes(*qi, kCols);

    std::vector<uint8_t> file_bytes(size_t(kFileOff + uint64_t(kRows) * rb), 0xAA);
    for (int64_t r = 0; r < kRows; ++r) {
        for (uint64_t b = 0; b < rb; ++b)
            file_bytes[size_t(kFileOff + uint64_t(r) * rb + b)] = uint8_t((r * 29 + int64_t(b) * 11 + 5) & 0xFF);
    }

    TensorInfo info{};
    info.name = "per_layer_token_embd.weight";
    info.type = QuantType::Q8_0;
    info.n_dims = 2;
    info.ne = {kCols, kRows, 1, 1};
    info.bytes = uint64_t(kRows) * rb;
    info.file_offset = kFileOff;

    SUBCASE("parity with gather for io_threads=1 and 4, including duplicates and empty") {
        TempFile tf("async_parity", file_bytes);
        const std::vector<int64_t> rows{5, 0, 5, 255, 17, 0, 5, 17, 42, 100, 42};
        std::vector<uint8_t> ref(rows.size() * size_t(rb), 0);

        for (int threads : {1, 4}) {
            auto res = RowStore::open(info, tf.path.string(), threads);
            REQUIRE(res.ok());
            RowStore store = std::move(res.value());
            REQUIRE(store.gather(rows, ref.data()).ok());

            // Empty async gather is a no-op.
            REQUIRE(store.start_async({}, nullptr).ok());
            REQUIRE(store.wait_async().ok());

            std::vector<uint8_t> got(rows.size() * size_t(rb), 0xFF);
            REQUIRE(store.start_async(rows, got.data()).ok());
            REQUIRE(store.wait_async().ok());
            CHECK(got == ref);

            // Invalid inputs fail upfront without starting a job.
            CHECK(!store.start_async({0, kRows}, got.data()).ok());
            CHECK(!store.start_async(rows, nullptr).ok());
            CHECK(store.wait_async().ok());
        }
    }

    SUBCASE("io_threads=1 is non-blocking and watchdog timeout fires cleanly") {
        TempFile tf("async_watchdog", file_bytes);
        const std::vector<int64_t> rows{1, 2, 3};
        std::vector<uint8_t> dst(rows.size() * size_t(rb), 0); // outlives store so ~RowStore() joins before free
        auto res = RowStore::open(info, tf.path.string(), 1);
        REQUIRE(res.ok());
        RowStore store = std::move(res.value());
        store.set_io_delay_for_test(std::chrono::milliseconds(150));

        const auto t0 = std::chrono::steady_clock::now();
        REQUIRE(store.start_async(rows, dst.data()).ok());
        const auto start_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        CHECK(start_ms < 80); // returned without waiting for the 150 ms worker delay

        // Watchdog triggers with a short timeout; ~RowStore() drains the worker cleanly on scope exit.
        const Status st = store.wait_async(std::chrono::milliseconds(20));
        CHECK(!st.ok());
    }

    SUBCASE("pread error (truncated file) is reported by wait_async") {
        TempFile tf("async_err", file_bytes);
        auto res = RowStore::open(info, tf.path.string(), 2);
        REQUIRE(res.ok());
        RowStore store = std::move(res.value());

        // Truncate the backing file so pread hits unexpected EOF.
        REQUIRE(::truncate(tf.path.c_str(), 0) == 0);
        std::vector<uint8_t> dst(2 * size_t(rb), 0);
        REQUIRE(store.start_async({0, 1}, dst.data()).ok());
        const Status st = store.wait_async();
        CHECK(!st.ok());
    }
}
