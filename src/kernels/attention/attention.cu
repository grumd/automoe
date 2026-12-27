// Host side of the paged attention: kv_write, the variant choice and the context split, and the combine launch.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/attention.h"
#include "kernels/attention/attend_mma.cuh"
#include "kernels/kv_encode.cuh"
#include "kernels/pdl.cuh"

#include <algorithm>
#include <cuda_runtime.h>
#include <mutex>
#include <vector>

namespace am::kernels {

namespace {

using attn::Params;
using attn::Variant;

constexpr int kWriteBlockSize = 256;
constexpr size_t kWorkspaceAlign = 256;
// Below this tile efficiency the grid also splits the context (ggml's stream-K rule on Ampere).
constexpr int kSplitBelowEfficiencyPercent = 75;

size_t align_up(size_t n) {
    return (n + kWorkspaceAlign - 1) / kWorkspaceAlign * kWorkspaceAlign;
}

template <KvType type>
__global__ void k_kv_write(const float* __restrict__ k, const float* __restrict__ v, const int32_t* __restrict__ cells,
                           const int32_t* __restrict__ seq_ids, char* k_cache, char* v_cache, int64_t page_stride,
                           const int32_t* __restrict__ page_table, int64_t page_table_stride, int64_t page_tokens,
                           int64_t n_kv_heads, int64_t head_dim, int64_t row_bytes) {
    const int64_t tok = int64_t(blockIdx.x);
    pdl_wait();
    const int32_t cell = cells[tok];
    if (cell < 0)
        return;
    const int32_t seq = seq_ids != nullptr ? seq_ids[tok] : 0;
    const int64_t page = int64_t(page_table[int64_t(seq) * page_table_stride + cell / page_tokens]);
    const int64_t dst = page * page_stride + (cell % page_tokens) * n_kv_heads * row_bytes;
    const int64_t kv_elems = n_kv_heads * head_dim;
    const float* k_src = k + tok * kv_elems;
    const float* v_src = v + tok * kv_elems;
    if constexpr (type == KvType::F16) {
        kv_encode::token_f16(k_src, v_src, reinterpret_cast<__half*>(k_cache + dst),
                             reinterpret_cast<__half*>(v_cache + dst), nullptr, nullptr, kv_elems);
    } else {
        kv_encode::token_q8_0(k_src, v_src, reinterpret_cast<uint8_t*>(k_cache + dst),
                              reinterpret_cast<uint8_t*>(v_cache + dst), nullptr, nullptr, n_kv_heads, head_dim,
                              row_bytes);
    }
}

std::vector<const Variant*> build_variants() {
    std::vector<const Variant*> all;
    for (const Variant& v : attn::decode_variants())
        all.push_back(&v);
    for (const Variant& v : attn::prefill_variants())
        all.push_back(&v);
    return all;
}

const std::vector<const Variant*>& variants() {
    static const std::vector<const Variant*> all = build_variants();
    return all;
}

// Resident blocks per SM of each variant (same order as variants()), per device ordinal; filled by attention_init.
std::mutex g_occupancy_mutex;
std::vector<std::vector<int>> g_occupancy;

int blocks_per_sm(size_t variant_index) {
    const int dev = gpu::current_device_info().ordinal;
    const std::lock_guard<std::mutex> lock(g_occupancy_mutex);
    if (size_t(dev) >= g_occupancy.size() || g_occupancy[size_t(dev)].empty())
        fatal("attend: kernels::init() has not run on device {}", dev);
    return g_occupancy[size_t(dev)][variant_index];
}

// The launch of one attend call: a function of n_tokens, n_q_heads, the KV head geometry and the visible span only.
struct Plan {
    const Variant* v = nullptr;
    int ntiles_x = 0;
    int iter_z = 0;
    int splits = 1;
};

Plan make_plan(int64_t n_tokens, int n_q_heads, const PagedKv& kv, int64_t max_context, int window) {
    const int D = kv.head_dim;
    if (D != 64 && D != 128 && D != 256 && D != 512)
        fatal("attend: head_dim {} is not one of 64, 128, 256, 512", D);
    if (kv.type != KvType::F16 && kv.type != KvType::Q8_0)
        fatal("attend: KV type {} is not supported (F16 or Q8_0)", kv_type_name(kv.type));
    if (kv.type == KvType::Q8_0 && kv.head_dim % kKvQ8GroupSize != 0)
        fatal("attend: Q8_0 requires head_dim ({}) to be a multiple of {}", kv.head_dim, kKvQ8GroupSize);
    if (kv.n_kv_heads <= 0 || n_q_heads <= 0 || n_q_heads % kv.n_kv_heads != 0)
        fatal("attend: n_q_heads {} is not a multiple of n_kv_heads {}", n_q_heads, kv.n_kv_heads);
    if (kv.page_tokens <= 0 || kv.page_tokens % attn::kTileAlign != 0)
        fatal("attend: page_tokens {} is not a multiple of {}", kv.page_tokens, attn::kTileAlign);
    if (max_context <= 0 || window < 0)
        fatal("attend: invalid max_context {} or window {}", max_context, window);

    const int gqa = n_q_heads / kv.n_kv_heads;
    // Q heads per tile: the GQA group rounded up to a power of two, at most 8 (ggml's ncols2); D = 512 has no
    // single-head tiles.
    int ncols2 = 1;
    while (ncols2 < gqa && ncols2 < 8)
        ncols2 *= 2;
    if (D == 512)
        ncols2 = std::max(ncols2, 2);
    // Tokens per tile: the smallest of 8, 16, 32, 64 columns that holds the step (ggml's switch_ncols1).
    int ncols = 64;
    for (const int c : {8, 16, 32}) {
        if (n_tokens * ncols2 <= c) {
            ncols = c;
            break;
        }
    }
    ncols = std::max(ncols, ncols2);
    const int ncols1 = ncols / ncols2;

    const std::vector<const Variant*>& all = variants();
    size_t index = all.size();
    for (size_t i = 0; i < all.size(); ++i) {
        if (all[i]->D == D && all[i]->ncols1 == ncols1 && all[i]->ncols2 == ncols2 && all[i]->type == kv.type) {
            index = i;
            break;
        }
    }
    if (index == all.size())
        fatal("attend: no kernel for D={} ncols1={} ncols2={} KV {}", D, ncols1, ncols2, kv_type_name(kv.type));

    Plan plan;
    plan.v = all[index];
    plan.ntiles_x = int((n_tokens + ncols1 - 1) / ncols1);
    plan.iter_z = (gqa + ncols2 - 1) / ncols2;
    const int bps = blocks_per_sm(index);
    if (bps <= 0)
        fatal("attend: kernel D={} ncols1={} ncols2={} KV {} does not fit this device", D, ncols1, ncols2,
              kv_type_name(kv.type));

    // The context split: only when the output tiles fill less than kSplitBelowEfficiencyPercent of the waves, as
    // ggml's stream-K; then as many splits as fill one wave, at most one per KV tile of the visible span.
    const int64_t ntiles_dst = int64_t(plan.ntiles_x) * plan.iter_z * kv.n_kv_heads;
    const int64_t per_wave = int64_t(gpu::current_device_info().sm_count) * bps;
    const int64_t nwaves = (ntiles_dst + per_wave - 1) / per_wave;
    const int64_t efficiency = 100 * ntiles_dst / (nwaves * per_wave);
    if (efficiency < kSplitBelowEfficiencyPercent) {
        const int64_t span = window > 0 ? std::min<int64_t>(max_context, int64_t(window) + ncols1 - 1) : max_context;
        const int64_t ntiles_kv = (span + plan.v->nbatch_fa - 1) / plan.v->nbatch_fa + 1; // + 1: unaligned start
        plan.splits = int(std::clamp<int64_t>(per_wave / ntiles_dst, 1, ntiles_kv));
    }
    return plan;
}

size_t workspace_for(const Plan& plan, int64_t n_tokens, int n_q_heads) {
    if (plan.splits <= 1)
        return 0;
    const size_t rows = size_t(n_tokens) * size_t(n_q_heads) * size_t(plan.splits);
    return align_up(rows * size_t(plan.v->D) * sizeof(float)) + align_up(rows * sizeof(float2));
}

template <int D>
void launch_combine(const float* part, const float2* meta, float* out, int64_t rows, int splits, cudaStream_t stream) {
    attn::k_attend_combine<D><<<unsigned(rows), D, size_t(splits) * sizeof(float2), stream>>>(part, meta, out, splits);
}

} // namespace

Status attention_init() {
    const gpu::DeviceInfo& info = gpu::current_device_info();
    const std::vector<const Variant*>& all = variants();
    std::vector<int> occupancy(all.size(), 0);
    // The kernels need the f16 m16n8k16 MMA and cp.async; on older devices every variant stays unusable.
    if (info.cc_major >= 8) {
        size_t max_smem = 0;
        for (size_t i = 0; i < all.size(); ++i) {
            const Variant& v = *all[i];
            if (v.smem > info.smem_per_block_optin)
                continue;
            if (v.smem > info.smem_per_block)
                cudaFuncSetAttribute(v.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(v.smem));
            occupancy[i] = gpu::kernel_occupancy(v.fn, v.nthreads, v.smem).blocks_per_sm;
            max_smem = std::max(max_smem, v.smem);
        }
        gpu::check_last_error("attention_init");
        static std::once_flag logged;
        std::call_once(logged, [&] {
            log_info("kernels: paged attention {} variants, up to {} KB shared memory per block", all.size(),
                     max_smem / 1024);
        });
    }
    const std::lock_guard<std::mutex> lock(g_occupancy_mutex);
    if (size_t(info.ordinal) >= g_occupancy.size())
        g_occupancy.resize(size_t(info.ordinal) + 1);
    g_occupancy[size_t(info.ordinal)] = std::move(occupancy);
    return {};
}

void kv_write(const float* k, const float* v, const int32_t* cells, const int32_t* seq_ids, const PagedKv& kv,
              int64_t n_tokens, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (kv.page_tokens <= 0 || kv.n_kv_heads <= 0 || kv.head_dim <= 0)
        fatal("kv_write: invalid geometry (page_tokens={}, n_kv_heads={}, head_dim={})", kv.page_tokens,
              kv.n_kv_heads, kv.head_dim);
    const int64_t row_bytes = int64_t(kv_row_bytes(kv.type, kv.head_dim));
    char* kc = static_cast<char*>(kv.k);
    char* vc = static_cast<char*>(kv.v);
    if (kv.type == KvType::F16) {
        if (kv.page_stride_bytes % 2 != 0)
            fatal("kv_write: F16 page strides must be 2-byte aligned");
        launch_pdl(k_kv_write<KvType::F16>, unsigned(n_tokens), kWriteBlockSize, 0, stream, k, v, cells, seq_ids, kc,
                   vc, kv.page_stride_bytes, kv.page_table, kv.page_table_stride, kv.page_tokens, kv.n_kv_heads,
                   kv.head_dim, row_bytes);
    } else if (kv.type == KvType::Q8_0) {
        if (kv.head_dim % kKvQ8GroupSize != 0)
            fatal("kv_write: Q8_0 requires head_dim ({}) to be a multiple of {}", kv.head_dim, kKvQ8GroupSize);
        launch_pdl(k_kv_write<KvType::Q8_0>, unsigned(n_tokens), kWriteBlockSize, 0, stream, k, v, cells, seq_ids, kc,
                   vc, kv.page_stride_bytes, kv.page_table, kv.page_table_stride, kv.page_tokens, kv.n_kv_heads,
                   kv.head_dim, row_bytes);
    } else {
        fatal("kv_write: unsupported kv type {}", int(kv.type));
    }
    gpu::check_last_error("kv_write");
}

size_t attend_workspace_bytes(int64_t n_tokens, int n_q_heads, const PagedKv& kv, int64_t max_context, int window) {
    if (n_tokens <= 0)
        return 0;
    return workspace_for(make_plan(n_tokens, n_q_heads, kv, max_context, window), n_tokens, n_q_heads);
}

void attend(const float* q, int64_t q_token_stride, const PagedKv& kv, const int32_t* cells, const int32_t* seq_ids,
            float* out, int64_t n_tokens, int n_q_heads, int64_t max_context, int window, float scale, Workspace ws,
            cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    const Plan plan = make_plan(n_tokens, n_q_heads, kv, max_context, window);
    const int D = kv.head_dim;
    if (q_token_stride < int64_t(n_q_heads) * D || q_token_stride % 2 != 0 || reinterpret_cast<uintptr_t>(q) % 8 != 0)
        fatal("attend: q must be 8-byte aligned with an even token stride >= n_q_heads * head_dim");
    if (reinterpret_cast<uintptr_t>(kv.k) % 16 != 0 || reinterpret_cast<uintptr_t>(kv.v) % 16 != 0 ||
        kv.page_stride_bytes % 16 != 0)
        fatal("attend: K/V pages must be 16-byte aligned");
    if (!(scale > 0.0f))
        fatal("attend: scale must be positive");

    const int64_t row_bytes = int64_t(kv_row_bytes(kv.type, D));
    Params p;
    p.q = q;
    p.q_token_stride = q_token_stride;
    p.k = static_cast<const char*>(kv.k);
    p.v = static_cast<const char*>(kv.v);
    p.page_stride_bytes = kv.page_stride_bytes;
    p.cell_stride_bytes = int64_t(kv.n_kv_heads) * row_bytes;
    p.head_stride_bytes = row_bytes;
    p.page_table = kv.page_table;
    p.page_table_stride = kv.page_table_stride;
    p.page_tokens = int(kv.page_tokens);
    p.cells = cells;
    p.seq_ids = seq_ids;
    p.out = out;
    p.n_tokens = int(n_tokens);
    p.n_q_heads = n_q_heads;
    p.gqa = n_q_heads / kv.n_kv_heads;
    p.window = window;
    p.splits = plan.splits;
    p.scale = scale;

    const int64_t rows = n_tokens * n_q_heads;
    if (plan.splits > 1) {
        const size_t need = workspace_for(plan, n_tokens, n_q_heads);
        if (ws.bytes < need || reinterpret_cast<uintptr_t>(ws.data) % kWorkspaceAlign != 0)
            fatal("attend: workspace of {} bytes (256-byte aligned) needed, got {}", need, ws.bytes);
        p.part = static_cast<float*>(ws.data);
        p.meta = reinterpret_cast<float2*>(static_cast<char*>(ws.data) +
                                           align_up(size_t(rows) * size_t(plan.splits) * size_t(D) * sizeof(float)));
    }

    plan.v->launch(dim3(unsigned(plan.ntiles_x), unsigned(plan.splits), unsigned(plan.iter_z * kv.n_kv_heads)), p,
                   stream);
    if (plan.splits > 1) {
        switch (D) {
        case 64:
            launch_combine<64>(p.part, p.meta, out, rows, plan.splits, stream);
            break;
        case 128:
            launch_combine<128>(p.part, p.meta, out, rows, plan.splits, stream);
            break;
        case 256:
            launch_combine<256>(p.part, p.meta, out, rows, plan.splits, stream);
            break;
        default:
            launch_combine<512>(p.part, p.meta, out, rows, plan.splits, stream);
            break;
        }
    }
    gpu::check_last_error("attend");
}

} // namespace am::kernels
