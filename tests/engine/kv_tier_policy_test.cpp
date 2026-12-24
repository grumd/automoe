#include "engine/engine_internal.h"

#include <doctest.h>

#include <cstdint>

namespace {

using namespace am;
using namespace am::engine_detail;

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;

// Helper that builds Qwen4-like KV geometry and computes exact per-rank KV byte sizes for a given context.
KvTierDecisionInput make_qsa_case(int tp_size, int n_qsa_layers, int max_context, int64_t vram_after_dense,
                                  uint64_t full_expert_bytes, uint64_t avail_ram_bytes) {
    constexpr int kCacheBlocks = 8192;
    const KvGeometry kvg{
        .groups = {{.n_layers = n_qsa_layers,
                    .n_kv_heads = 2 / tp_size,
                    .head_dim = 256,
                    .side_raw_dim = 128,
                    .side_pool_dim = 128}},
        .page_tokens = kPageTokens,
        .block_tokens = 4,
    };

    const int pages = max_context / kPageTokens;
    const uint64_t full_kv = uint64_t(pages) * KvPool::page_stride_bytes(kvg);
    const uint64_t idx_kv = uint64_t(pages) * KvPool::side_page_stride_bytes(kvg);
    const uint64_t host_kv = uint64_t(pages) * KvPool::kv_page_stride_bytes(kvg) * uint64_t(tp_size);
    const uint64_t tier_slab = KvPool::tier_vram_bytes_for(kvg, pages, kCacheBlocks);

    return KvTierDecisionInput{
        .mode = KvRamOffload::Auto,
        .tier_capable = KvPool::tier_capable(kvg),
        .vram_after_dense = vram_after_dense,
        .full_expert_bytes = full_expert_bytes,
        .fixed_vram_reserve = 1088 * kMiB, // ~2 states + workspace/graphs
        .full_kv_bytes = full_kv,
        .tier_kv_vram_bytes = idx_kv + tier_slab,
        .tier_host_ram_bytes = host_kv,
        .avail_ram_bytes = avail_ram_bytes,
        .auto_ram_headroom = 4 * kGiB,
    };
}

TEST_CASE("kv_tier_cache_blocks scales with max_seqs and the model's sparse selection block width") {
    CHECK(kv_tier_cache_blocks(1, 0) == 8192);
    CHECK(kv_tier_cache_blocks(8, 0) == 8192);
    CHECK(kv_tier_cache_blocks(1, 64) == 8192);
    CHECK(kv_tier_cache_blocks(8, 513) == 8192);
    // Per-token top-2048 DSA needs at least 2048 blocks per concurrent sequence.
    CHECK(kv_tier_cache_blocks(4, 2048) == 8192);
    CHECK(kv_tier_cache_blocks(8, 2048) == 16384);
}

TEST_CASE("should_enable_kv_tier: 2-GPU Q6_K_XL enables at 1M auto, disables at manual 256K plain") {
    // 2x 20 GB GPUs, 12.30 GiB experts/GPU, ~17.0 GiB/GPU left after dense + P2P, ~64 GiB RAM left.
    const int64_t vram_left = int64_t(17 * kGiB);
    const uint64_t experts_plain = uint64_t(12.30 * double(kGiB));
    const uint64_t experts_mtp = uint64_t(12.70 * double(kGiB));
    const uint64_t ram_left = 64 * kGiB;

    // 1M auto context: 12.30 GiB experts + 13.13 GiB KV > 17 GiB -> must enable KV tier.
    CHECK(should_enable_kv_tier(make_qsa_case(/*tp=*/2, /*layers=*/10, 1048576, vram_left, experts_plain, ram_left)));
    // 1M auto context with MTP (11 QSA layers): also enables.
    CHECK(should_enable_kv_tier(make_qsa_case(/*tp=*/2, /*layers=*/11, 1048576, vram_left, experts_mtp, ram_left)));

    // Manual --max-context 262144 (plain): 12.30 + 3.28 + 1.06 = 16.64 GiB <= 17 GiB -> fits, keep KV tier off.
    CHECK_FALSE(
        should_enable_kv_tier(make_qsa_case(/*tp=*/2, /*layers=*/10, 262144, vram_left, experts_plain, ram_left)));
    // Manual --max-context 131072 (MTP): 12.70 + 1.80 + 1.06 = 15.56 GiB <= 17 GiB -> fits, keep KV tier off.
    CHECK_FALSE(
        should_enable_kv_tier(make_qsa_case(/*tp=*/2, /*layers=*/11, 131072, vram_left, experts_mtp, ram_left)));
    // Manual --max-context 262144 (MTP): 12.70 + 3.61 + 1.06 = 17.37 GiB > 17 GiB -> evicts experts, enable KV tier.
    CHECK(should_enable_kv_tier(make_qsa_case(/*tp=*/2, /*layers=*/11, 262144, vram_left, experts_mtp, ram_left)));
}

TEST_CASE("should_enable_kv_tier: 1-GPU Q6_K_XL enables at long context, skips when context <= tier slab") {
    const int64_t vram_left = int64_t(16 * kGiB);
    const uint64_t experts = uint64_t(25.41 * double(kGiB));
    const uint64_t ram_left = 64 * kGiB;

    // 256K and 1M: experts do not fit and KV tier saves GiBs of VRAM -> enable.
    CHECK(should_enable_kv_tier(make_qsa_case(/*tp=*/1, /*layers=*/10, 262144, vram_left, experts, ram_left)));
    CHECK(should_enable_kv_tier(make_qsa_case(/*tp=*/1, /*layers=*/10, 1048576, vram_left, experts, ram_left)));

    // 16K and 32K: full KV (384 / 768 MiB) <= idx + 640 MiB tier slab -> tiering saves no VRAM, keep off.
    CHECK_FALSE(should_enable_kv_tier(make_qsa_case(/*tp=*/1, /*layers=*/10, 16384, vram_left, experts, ram_left)));
    CHECK_FALSE(should_enable_kv_tier(make_qsa_case(/*tp=*/1, /*layers=*/10, 32768, vram_left, experts, ram_left)));
}

TEST_CASE("should_enable_kv_tier: dense models, ample VRAM, RAM limits, no indexer, and explicit overrides") {
    // Huge VRAM (e.g. 2x 80 GB GPUs): 12.30 GiB experts + 13.13 GiB 1M KV fits easily -> keep off.
    CHECK_FALSE(should_enable_kv_tier(
        make_qsa_case(/*tp=*/2, /*layers=*/10, 1048576, int64_t(70 * kGiB), uint64_t(12.30 * double(kGiB)), 64 * kGiB)));

    // Dense model (full_expert_bytes == 0): off when full KV fits, on when full KV exceeds VRAM.
    CHECK_FALSE(should_enable_kv_tier(make_qsa_case(/*tp=*/1, /*layers=*/10, 262144, int64_t(16 * kGiB), 0, 64 * kGiB)));
    CHECK(should_enable_kv_tier(make_qsa_case(/*tp=*/1, /*layers=*/10, 1048576, int64_t(16 * kGiB), 0, 64 * kGiB)));

    // Insufficient host RAM (1M needs 20 GiB host KV + 4 GiB headroom = 24 GiB): keep off.
    CHECK_FALSE(should_enable_kv_tier(
        make_qsa_case(/*tp=*/2, /*layers=*/10, 1048576, int64_t(17 * kGiB), uint64_t(12.30 * double(kGiB)), 20 * kGiB)));
    CHECK(should_enable_kv_tier(
        make_qsa_case(/*tp=*/2, /*layers=*/10, 1048576, int64_t(17 * kGiB), uint64_t(12.30 * double(kGiB)), 25 * kGiB)));

    // Model without QSA indexer: auto must never enable KV tier.
    auto no_idx = make_qsa_case(/*tp=*/1, /*layers=*/10, 1048576, int64_t(16 * kGiB), uint64_t(25 * kGiB), 64 * kGiB);
    no_idx.tier_capable = false;
    CHECK_FALSE(should_enable_kv_tier(no_idx));

    // Explicit On / Off always override auto heuristics.
    auto force_on = make_qsa_case(/*tp=*/2, /*layers=*/10, 16384, int64_t(70 * kGiB), 0, 1 * kGiB);
    force_on.mode = KvRamOffload::On;
    CHECK(should_enable_kv_tier(force_on));

    auto force_off = make_qsa_case(/*tp=*/1, /*layers=*/10, 1048576, int64_t(16 * kGiB), uint64_t(25 * kGiB), 64 * kGiB);
    force_off.mode = KvRamOffload::Off;
    CHECK_FALSE(should_enable_kv_tier(force_off));
}

TEST_CASE("should_enable_kv_tier: tight RAM in auto max_context enables only when RAM beats VRAM-only context") {
    // 2x 20 GB Q6_K_XL plain, VRAM-resident experts (12.30 GiB/GPU), ~17 GiB left after dense.
    // Without KV tier, VRAM above 100% experts holds ~313K tokens (~6.1 GiB host KV equivalent).
    auto low_ram = make_qsa_case(/*tp=*/2, /*layers=*/10, 1048576, int64_t(17 * kGiB), uint64_t(12.30 * double(kGiB)),
                                 uint64_t(13.72 * double(kGiB)));
    low_ram.auto_max_context = true;
    low_ram.min_kv_ram_to_beat_vram = uint64_t(6.1 * double(kGiB));
    // 13.72 - 4.0 = 9.72 GiB > 6.1 GiB -> KV tier gives ~486K > ~313K, so enable.
    CHECK(should_enable_kv_tier(low_ram));

    // If RAM after 4 GiB headroom (3.8 GiB) would hold LESS than VRAM-only (6.1 GiB), keep KV tier off.
    low_ram.avail_ram_bytes = uint64_t(7.8 * double(kGiB));
    CHECK_FALSE(should_enable_kv_tier(low_ram));

    // Explicit --max-context 1M does NOT use the partial-RAM auto path: must fit full 20 GiB + 4 GiB headroom.
    low_ram.avail_ram_bytes = uint64_t(13.72 * double(kGiB));
    low_ram.auto_max_context = false;
    CHECK_FALSE(should_enable_kv_tier(low_ram));
}

TEST_CASE("should_enable_kv_tier: per-token raw-only sparse KV stays in VRAM in auto mode when 262K fits") {
    // NemoChonk-like sparse KV: 8 layers x 1 KV head x 256 dim = 8 KiB/tok (block_tokens == 1, raw-only).
    // 262K full VRAM KV = 2.0 GiB; 1M full VRAM KV = 8.0 GiB.
    const KvGeometry kvg{
        .groups = {{.n_layers = 8, .n_kv_heads = 1, .head_dim = 256, .side_raw_dim = 128, .side_pool_dim = 0}},
        .page_tokens = kPageTokens,
        .block_tokens = 1,
    };
    const int pages_1m = 1048576 / kPageTokens;
    const int pages_262k = 262144 / kPageTokens;
    const uint64_t full_1m = uint64_t(pages_1m) * KvPool::page_stride_bytes(kvg);
    const uint64_t working_262k = uint64_t(pages_262k) * KvPool::page_stride_bytes(kvg);
    const uint64_t idx_1m = uint64_t(pages_1m) * KvPool::side_page_stride_bytes(kvg);
    const uint64_t host_1m = uint64_t(pages_1m) * KvPool::kv_page_stride_bytes(kvg);
    const uint64_t tier_slab = KvPool::tier_vram_bytes_for(kvg, pages_1m, kv_tier_cache_blocks(8, 2048));

    KvTierDecisionInput in{
        .mode = KvRamOffload::Auto,
        .tier_capable = KvPool::tier_capable(kvg),
        .auto_max_context = true,
        .per_token_tier_blocks = (kvg.block_tokens == 1),
        .vram_after_dense = int64_t(17 * kGiB),
        .full_expert_bytes = uint64_t(34 * double(kGiB)),
        .expert_floor_bytes = uint64_t(2.1 * double(kGiB)),
        .fixed_vram_reserve = 1088 * kMiB,
        .min_prefill_vram = 384 * kMiB,
        .full_kv_bytes = full_1m,
        .working_kv_bytes = working_262k,
        .tier_kv_vram_bytes = idx_1m + tier_slab,
        .tier_host_ram_bytes = host_1m,
        .avail_ram_bytes = 64 * kGiB,
        .auto_ram_headroom = 4 * kGiB,
    };

    // 2.0 GiB working KV <= 25% of ~13.5 GiB elastic VRAM -> keep KV in VRAM (avoid per-token PCIe scatter reads).
    CHECK_FALSE(should_enable_kv_tier(in));

    // Explicit --max-context 1M still enables KV tier.
    auto explicit_1m = in;
    explicit_1m.auto_max_context = false;
    CHECK(should_enable_kv_tier(explicit_1m));

    // Explicit --kv-ram-offload on always enables KV tier.
    auto force_on = in;
    force_on.mode = KvRamOffload::On;
    CHECK(should_enable_kv_tier(force_on));

    // block_tokens > 1 (e.g. Qwen4 QSA) is unaffected by the per-token rule.
    auto qsa_like = in;
    qsa_like.per_token_tier_blocks = false;
    CHECK(should_enable_kv_tier(qsa_like));

    // Tight elastic VRAM where 262K working KV exceeds 25% (e.g. 8 GiB elastic -> 25% = 2.0 GiB, 7 GiB -> 1.75 GiB)
    // still enables KV tier.
    auto tight_vram = in;
    tight_vram.expert_floor_bytes = uint64_t(8.5 * double(kGiB));
    CHECK(should_enable_kv_tier(tight_vram));

    // Replicated KV (NemoChonk MQA) uses 1x host RAM across TP=2; Sharded KV (Qwen4 QSA) uses 2x.
    auto rep_kvg = kvg;
    rep_kvg.sharing = KvSharing::Replicated;
    CHECK(KvPool::tier_host_bytes_for(rep_kvg, pages_1m, 2) == host_1m);
    CHECK(KvPool::tier_host_bytes_for(kvg, pages_1m, 2) == 2 * host_1m);
}

TEST_CASE("should_use_vram_resident_experts: full-fit saves RAM, tight-RAM falls back instead of crashing") {
    const int64_t vram_2gpu = int64_t(17 * kGiB);
    const uint64_t reserve = 1088 * kMiB;
    const uint64_t min_pf = 384 * kMiB;
    const uint64_t exp_plain = uint64_t(12.30 * double(kGiB));
    const uint64_t exp_mtp = uint64_t(12.70 * double(kGiB));
    const uint64_t kv_1m_tier_plain = uint64_t(3.44 * double(kGiB));
    const uint64_t kv_1m_tier_mtp = uint64_t(3.79 * double(kGiB));

    // 2x 20 GB Q6_K_XL plain at 1M with KV tier: 12.30 + 3.44 + 1.06 + 0.38 = 17.18 GiB (if 17.5 GiB left -> fits!).
    CHECK(should_use_vram_resident_experts({
        .has_moe = true,
        .vram_after_dense = int64_t(17.5 * double(kGiB)),
        .full_expert_bytes = exp_plain,
        .fixed_vram_reserve = reserve,
        .min_prefill_vram = min_pf,
        .kv_vram_at_max = kv_1m_tier_plain,
        .min_kv_vram = 352 * kMiB,
        .total_expert_ram = exp_plain * 2,
        .avail_ram_before_experts = 89 * kGiB,
    }));

    // 2x 20 GB Q6_K_XL MTP at 1M with plentiful RAM: 12.70 + 3.79 + 1.06 + 0.38 > 17.0 GiB -> RAM-backed for full 1M.
    CHECK_FALSE(should_use_vram_resident_experts({
        .has_moe = true,
        .vram_after_dense = vram_2gpu,
        .full_expert_bytes = exp_mtp,
        .fixed_vram_reserve = reserve,
        .min_prefill_vram = min_pf,
        .kv_vram_at_max = kv_1m_tier_mtp,
        .min_kv_vram = 384 * kMiB,
        .total_expert_ram = exp_mtp * 2,
        .avail_ram_before_experts = 89 * kGiB,
    }));

    // Same 2x 20 GB Q6_K_XL MTP with --keep-free-ram-mib 80000 (13.7 GiB RAM < 25.4 GiB experts):
    // RAM cannot pin ExpertStore, but 100% experts + min KV + min prefill fits in VRAM -> VRAM-resident!
    CHECK(should_use_vram_resident_experts({
        .has_moe = true,
        .vram_after_dense = vram_2gpu,
        .full_expert_bytes = exp_mtp,
        .fixed_vram_reserve = reserve,
        .min_prefill_vram = min_pf,
        .kv_vram_at_max = kv_1m_tier_mtp,
        .min_kv_vram = 384 * kMiB,
        .total_expert_ram = exp_mtp * 2,
        .avail_ram_before_experts = uint64_t(13.72 * double(kGiB)),
    }));

    // 1x 20 GB Q6_K_XL (25.41 GiB experts > 16 GiB VRAM): never VRAM-resident, even with tight RAM.
    CHECK_FALSE(should_use_vram_resident_experts({
        .has_moe = true,
        .vram_after_dense = int64_t(16 * kGiB),
        .full_expert_bytes = uint64_t(25.41 * double(kGiB)),
        .fixed_vram_reserve = reserve,
        .min_prefill_vram = min_pf,
        .kv_vram_at_max = uint64_t(3.77 * double(kGiB)),
        .min_kv_vram = 652 * kMiB,
        .total_expert_ram = uint64_t(25.41 * double(kGiB)),
        .avail_ram_before_experts = uint64_t(13.72 * double(kGiB)),
    }));

    // force_host_store (e.g. --debug decode-share / cache-mib) disables VRAM-resident mode.
    CHECK_FALSE(should_use_vram_resident_experts({
        .has_moe = true,
        .force_host_store = true,
        .vram_after_dense = int64_t(70 * kGiB),
        .full_expert_bytes = exp_plain,
        .fixed_vram_reserve = reserve,
        .min_prefill_vram = min_pf,
        .kv_vram_at_max = kv_1m_tier_plain,
        .min_kv_vram = 352 * kMiB,
        .total_expert_ram = exp_plain * 2,
        .avail_ram_before_experts = 89 * kGiB,
    }));
}

} // namespace
