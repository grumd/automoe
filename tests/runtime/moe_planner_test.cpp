// Unit tests for moe_detail planning math (no GPU required).

#include "gpu/device.h"
#include "runtime/moe_internal.h"

#include <cstddef>
#include <cstdint>
#include <doctest.h>
#include <limits>
#include <vector>

using namespace am;

namespace {

constexpr size_t kMiB = size_t(1) << 20;
constexpr size_t kGiB = size_t(1) << 30;

moe_detail::PoolPlan make_pool(int n_expert, int max_top_k, int n_layers, uint64_t slot_bytes) {
    moe_detail::PoolPlan p;
    p.n_expert = n_expert;
    p.max_top_k = max_top_k;
    p.slot_bytes = slot_bytes;
    p.layers.reserve(size_t(n_layers));
    for (int i = 0; i < n_layers; ++i)
        p.layers.push_back(i);
    p.layout = "test";
    return p;
}

size_t ref_mul_div(size_t a, size_t b, size_t c) {
    __extension__ using u128 = unsigned __int128;
    return size_t((u128(a) * u128(b)) / u128(c));
}

} // namespace

TEST_CASE("moe_planner: mul_div handles multi-GiB operands without 64-bit overflow") {
    // Regression: (13 GiB % 22.3 GiB) * 22.3 GiB exceeds UINT64_MAX.
    const size_t a13 = 13 * kGiB;
    const size_t b22 = 22 * kGiB + 300 * kMiB;
    CHECK(moe_detail::mul_div(a13, b22, b22) == a13);

    // Distinct numerator/denominator where (a % c) * b overflows 64 bits.
    const size_t b22_exact = 22 * kGiB;
    const size_t c33 = 33 * kGiB;
    CHECK(moe_detail::mul_div(a13, b22_exact, c33) == ref_mul_div(a13, b22_exact, c33));
    CHECK(moe_detail::mul_div(a13, b22_exact, c33) == (26 * kGiB) / 3);

    // Arbitrary large operands well past sqrt(UINT64_MAX).
    const size_t x = (size_t(1) << 40) + 3;
    const size_t y = (size_t(1) << 40) + 7;
    const size_t d = size_t(1) << 41;
    CHECK(moe_detail::mul_div(x, y, d) == ref_mul_div(x, y, d));

    // Boundary values.
    const size_t max_sz = std::numeric_limits<size_t>::max();
    CHECK(moe_detail::mul_div(0, max_sz, 1) == 0);
    CHECK(moe_detail::mul_div(max_sz, 0, max_sz) == 0);
    CHECK(moe_detail::mul_div(max_sz, 1, 1) == max_sz);
    CHECK(moe_detail::mul_div(max_sz, max_sz, max_sz) == max_sz);
}

TEST_CASE("moe_planner: split_pool_slots splits multi-GiB budgets proportionally") {
    SUBCASE("single 22.3 GiB pool with 13 GiB budget") {
        // 28 layers * 256 experts = 7168 experts; floor = 64; 7104 uncached * ~3.214 MiB ~= 22.3 GiB.
        constexpr uint64_t kSlotBytes = 3370000;
        const std::vector<moe_detail::PoolPlan> plans = {make_pool(256, 8, 28, kSlotBytes)};
        const size_t floor_total = moe_detail::cache_floor_from_plans(plans);
        const size_t cache_bytes = 13 * kGiB;
        REQUIRE(cache_bytes > floor_total);

        const Result<std::vector<int>> res = moe_detail::split_pool_slots(plans, cache_bytes);
        REQUIRE(res.ok());
        REQUIRE(res.value().size() == 1);

        const size_t floor_slots = size_t(moe_detail::pool_floor_slots(plans[0]));
        const size_t expected_slots = floor_slots + (cache_bytes - floor_total) / kSlotBytes;
        CHECK(size_t(res.value()[0]) == expected_slots);

        const size_t mapped = size_t(res.value()[0]) * kSlotBytes;
        CHECK(mapped <= cache_bytes);
        CHECK(mapped > cache_bytes - kSlotBytes);
    }

    SUBCASE("two pools (~11 GiB + ~22 GiB) with 13 GiB budget") {
        // Pool 0: 14 * 256 = 3584 experts (64 floor, 3520 uncached * 3.2 MiB = 11 GiB).
        // Pool 1: 28 * 256 = 7168 experts (64 floor, 7104 uncached * ~3.171 MiB ~= 22 GiB).
        constexpr uint64_t kSlot0 = 3276800; // 3.125 MiB -> 3520 * kSlot0 = 11000 MiB (10.74 GiB)
        constexpr uint64_t kSlot1 = 3325120; // 7104 * kSlot1 ~= 22.00 GiB
        const std::vector<moe_detail::PoolPlan> plans = {
            make_pool(256, 8, 14, kSlot0),
            make_pool(256, 8, 28, kSlot1),
        };
        const size_t floor_total = moe_detail::cache_floor_from_plans(plans);
        const size_t cache_bytes = 13 * kGiB;
        REQUIRE(cache_bytes > floor_total);

        const Result<std::vector<int>> res = moe_detail::split_pool_slots(plans, cache_bytes);
        REQUIRE(res.ok());
        REQUIRE(res.value().size() == 2);

        const size_t f0 = size_t(moe_detail::pool_floor_slots(plans[0]));
        const size_t f1 = size_t(moe_detail::pool_floor_slots(plans[1]));
        const size_t u0 = (14 * 256 - f0) * kSlot0;
        const size_t u1 = (28 * 256 - f1) * kSlot1;
        const size_t total_rem = u0 + u1;
        const size_t extra = cache_bytes - floor_total;
        REQUIRE(extra < total_rem);

        const size_t exp0 = f0 + ref_mul_div(extra, u0, total_rem) / kSlot0;
        const size_t exp1 = f1 + ref_mul_div(extra, u1, total_rem) / kSlot1;
        CHECK(size_t(res.value()[0]) == exp0);
        CHECK(size_t(res.value()[1]) == exp1);

        const size_t mapped = size_t(res.value()[0]) * kSlot0 + size_t(res.value()[1]) * kSlot1;
        CHECK(mapped <= cache_bytes);
        CHECK(mapped > cache_bytes - kSlot0 - kSlot1);
    }

    SUBCASE("budget below floor and budget above total cap") {
        constexpr uint64_t kSlot = 4 * kMiB;
        const std::vector<moe_detail::PoolPlan> plans = {
            make_pool(128, 4, 4, kSlot),
            make_pool(128, 4, 6, kSlot),
        };
        const size_t floor_total = moe_detail::cache_floor_from_plans(plans);
        CHECK(!moe_detail::split_pool_slots(plans, floor_total - 1).ok());

        const Result<std::vector<int>> full = moe_detail::split_pool_slots(plans, size_t(100) * kGiB);
        REQUIRE(full.ok());
        CHECK(full.value()[0] == 4 * 128);
        CHECK(full.value()[1] == 6 * 128);
    }

    SUBCASE("total_rem overflow returns error") {
        constexpr uint64_t kHugeSlot = size_t(1) << 53;
        const std::vector<moe_detail::PoolPlan> plans = {
            make_pool(1024, 8, 2, kHugeSlot),
            make_pool(1024, 8, 2, kHugeSlot),
        };
        const size_t floor_total = moe_detail::cache_floor_from_plans(plans);
        CHECK(!moe_detail::split_pool_slots(plans, floor_total).ok());
    }
}

TEST_CASE("moe_planner: plan_call_scratch covers n_expert when max_slots < n_expert") {
    constexpr int n_expert = 512;
    constexpr int top_k = 10;
    constexpr int64_t n_embd = 256;
    constexpr int64_t n_ff = 256;
    constexpr int max_slots = 80;
    constexpr int max_tokens = 32;

    auto make_tensor = [](const char* name, QuantType type, int64_t n_in, int64_t n_out, int64_t n_mat) {
        const QuantInfo* q = quant_info(type);
        REQUIRE(q != nullptr);
        TensorInfo t;
        t.name = name;
        t.type = type;
        t.n_dims = 3;
        t.ne = {n_in, n_out, n_mat, 1};
        t.bytes = row_bytes(*q, n_in) * uint64_t(n_out) * uint64_t(n_mat);
        return t;
    };

    auto check_type = [&](QuantType type) {
        const TensorInfo g = make_tensor("gate", type, n_embd, n_ff, n_expert);
        const TensorInfo u = make_tensor("up", type, n_embd, n_ff, n_expert);
        const TensorInfo d = make_tensor("down", type, n_ff, n_embd, n_expert);
        const MoeLayerDesc desc{.layer = 0, .n_expert = n_expert, .top_k = top_k, .gate = &g, .up = &u, .down = &d};
        const Result<ExpertStore> store_res = ExpertStore::describe(std::span<const MoeLayerDesc>(&desc, 1));
        REQUIRE(store_res.ok());
        const ExpertStore& store = store_res.value();
        CHECK(store.host_banks(0).glu_clamp == 0.0f);
        const std::vector<moe_detail::PoolPlan> plans = moe_detail::plan_pools(store);
        REQUIRE(plans.size() == 1);

        const std::vector<int> slots = {max_slots};
        const Result<moe_detail::CallScratchLayout> lay =
            moe_detail::plan_call_scratch(store, plans, slots, max_tokens);
        REQUIRE(lay.ok());

        const size_t need_gu =
            kernels::matmul_ids_workspace_bytes(type, n_embd, n_expert, n_expert, max_tokens, top_k, false);
        const size_t need_down =
            kernels::matmul_ids_workspace_bytes(type, n_ff, n_expert, n_expert, max_tokens, top_k, true);
        const size_t small_gu =
            kernels::matmul_ids_workspace_bytes(type, n_embd, max_slots, n_expert, max_tokens, top_k, false);
        const size_t small_down =
            kernels::matmul_ids_workspace_bytes(type, n_ff, max_slots, n_expert, max_tokens, top_k, true);
        const size_t need = std::max(need_gu, need_down);
        CHECK(need > std::max(small_gu, small_down));
        CHECK(lay.value().ws_bytes >= need);
    };

    SUBCASE("MXFP4") {
        check_type(QuantType::MXFP4);
    }

    SUBCASE("non-MXFP4 quant types") {
        const Result<std::vector<gpu::DeviceInfo>> devs = gpu::list_devices();
        if (!devs.ok() || devs.value().empty()) {
            MESSAGE("skipping non-MXFP4 workspace check without a CUDA device");
            return;
        }
        gpu::set_device(0);
        for (QuantType type : {QuantType::Q2_K, QuantType::IQ3_XXS, QuantType::Q4_0}) {
            CAPTURE(quant_info(type)->name);
            check_type(type);
        }
    }
}
