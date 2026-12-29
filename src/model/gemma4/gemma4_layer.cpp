#include "gguf/quant.h"
#include "kernels/activations.h"
#include "kernels/attention.h"
#include "kernels/norm.h"
#include "kernels/rope.h"
#include "kernels/router.h"
#include "model/gemma4/gemma4_internal.h"

#include <cmath>
#include <format>

namespace am {

using namespace gemma4_detail;

namespace {

// The producers' q8_1 copies: at decode widths (q8_1_fused) a producer writes its consumers' mmvq copy in the same
// launch and the first consumer skips its quantize; wider steps quantize in the first consumer.
struct Q8_1Plan {
    bool fused = false;
    int64_t T = 0;

    kernels::Q8_1Out out(void* data, int64_t n_in) const {
        return fused ? kernels::Q8_1Out{data, n_in} : kernels::Q8_1Out{};
    }
    kernels::Q8_1Activations make(const float* x, void* data, size_t bytes, int64_t n_in) const {
        kernels::Q8_1Activations qx(x, data, bytes);
        if (fused)
            qx.set_filled_mmvq({data, n_in}, T);
        return qx;
    }
};

} // namespace

void Gemma4::Impl::embed(const StepBuffers& b, const StepMeta& meta, cudaStream_t stream,
                         ActivationDumper* dumper) const {
    const Gemma4Config& c = config;
    const DenseWeight& e = weights.global.token_embd;
    kernels::get_rows(e.tensor->type, e.data, row_bytes(*quant_info(e.tensor->type), c.n_embd), c.n_embd, meta.d_tokens,
                      meta.T, b.residual, stream, e.scale);
    kernels::scale(b.residual, b.residual, meta.T * c.n_embd, std::sqrt(float(c.n_embd)), stream);
    if (dumper != nullptr)
        dumper->write_f32("inp_scaled", b.residual, {c.n_embd, meta.T, 1, 1}, stream);
}

void Gemma4::Impl::run_layer(const StepBuffers& b, int il, const ModelRuntime& rt, const StepMeta& meta,
                             cudaStream_t stream, ActivationDumper* dumper, int32_t* router_ids_out,
                             float* router_weights_out) const {
    const Gemma4Config& c = config;
    const Gemma4LayerWeights& lw = weights.layers[size_t(il)];
    const Gemma4Attention& a = c.attention(il);
    const bool sliding = c.layers[size_t(il)].sliding;
    const int64_t T = meta.T;
    const int64_t E = c.n_embd;
    const int64_t hd = a.head_dim;
    const kernels::Workspace ws{b.ws, b.ws_bytes};
    const Q8_1Plan q8{.fused = T <= b.q8_1_rows, .T = T};
    const auto dump = [&](const char* name, const float* x, std::array<int64_t, 4> ne) {
        if (dumper != nullptr)
            dumper->write_f32(std::format("{}-{}", name, il), x, ne, stream);
    };

    // 1. Attention
    kernels::rms_norm(b.residual, lw.attn_norm.f32(), b.xn, T, E, 1, c.rms_eps, stream, q8.out(b.q8_1_xn, E));
    dump("attn_norm", b.xn, {E, T, 1, 1});
    kernels::Q8_1Activations xq = q8.make(b.xn, b.q8_1_xn, b.q8_1_xn_bytes, E);
    kernels::matmul(lw.q.view(), xq, b.q, T, ws, stream);
    const bool has_v = lw.v.tensor != nullptr;
    if (has_v)
        kernels::matmul_pair(lw.k.view(), lw.v.view(), xq, b.k, b.v, T, ws, stream);
    else
        kernels::matmul(lw.k.view(), xq, b.k, T, ws, stream);
    // V is normed without a weight; without attn_v it is the raw K projection, so it is taken before K's norm.
    kernels::rms_norm(has_v ? b.v : b.k, nullptr, b.v, T * a.n_head_kv, hd, 1, c.rms_eps, stream);
    kernels::rms_norm(b.k, lw.k_norm.f32(), b.k, T * a.n_head_kv, hd, 1, c.rms_eps, stream);
    kernels::rms_norm(b.q, lw.q_norm.f32(), b.q, T * c.n_head, hd, 1, c.rms_eps, stream);
    const float* factors = sliding ? nullptr : weights.global.rope_freqs.f32();
    kernels::rope_neox(b.q, meta.d_pos, b.q, T, c.n_head, hd, a.rope_dims, a.rope_base, stream, factors);
    kernels::rope_neox(b.k, meta.d_pos, b.k, T, a.n_head_kv, hd, a.rope_dims, a.rope_base, stream, factors);
    dump("Qcur_pos", b.q, {hd, c.n_head, T, 1});
    dump("Kcur_pos", b.k, {hd, a.n_head_kv, T, 1});
    dump("Vcur_normed", b.v, {hd, a.n_head_kv, T, 1});

    const size_t table = c.kv_table(il);
    const KvPool& pool = rt.kv[table];
    const int kv_layer = c.kv_layer(il);
    const kernels::PagedKv kv{.k = pool.k_base(kv_layer),
                              .v = pool.v_base(kv_layer),
                              .page_stride_bytes = pool.k_page_stride_bytes(),
                              .page_table = meta.d_page_tables[table],
                              .page_table_stride = meta.page_table_stride,
                              .page_tokens = pool.geometry().page_tokens,
                              .n_kv_heads = a.n_head_kv,
                              .head_dim = a.head_dim,
                              .type = pool.geometry().kv_type};
    kernels::kv_write(b.k, b.v, meta.d_cells, meta.d_seq_ids, kv, T, stream);
    // Gemma 4 scales neither Q nor the scores (attention scale 1).
    kernels::attend(b.q, int64_t(c.n_head) * hd, kv, meta.d_cells, meta.d_seq_ids, b.attn, T, c.n_head,
                    meta.max_context, sliding ? c.window : 0, 1.0f, ws, stream);
    kernels::matmul(lw.out.view(), b.attn, b.blk, T, ws, stream);
    kernels::rms_norm(b.blk, lw.attn_post_norm.f32(), b.blk, T, E, 1, c.rms_eps, stream);
    dump("attn_post_norm", b.blk, {E, T, 1, 1});
    // Residual add + the next norm in one pass: residual becomes attn_out and xn is the MLP's normed input.
    kernels::rms_norm_add(b.residual, b.blk, lw.ffn_norm.f32(), b.xn, T, E, 1, c.rms_eps, stream,
                          q8.out(b.q8_1_xn, E));
    dump("attn_out", b.residual, {E, T, 1, 1});

    // 2. The dense GeGLU MLP
    kernels::Q8_1Activations xq_ffn = q8.make(b.xn, b.q8_1_xn, b.q8_1_xn_bytes, E);
    kernels::matmul_pair(lw.ffn_gate.view(), lw.ffn_up.view(), xq_ffn, b.mlp_gate, b.mlp_up, T, ws, stream);
    kernels::glu(kernels::GluAct::GeluTanh, b.mlp_gate, b.mlp_up, b.mlp_up, T, c.dense_ffn, stream, 0.0f,
                 q8.out(b.q8_1_tmp, c.dense_ffn));
    kernels::Q8_1Activations xq_act = q8.make(b.mlp_up, b.q8_1_tmp, b.q8_1_tmp_bytes, c.dense_ffn);
    kernels::matmul(lw.ffn_down.view(), xq_act, b.mlp, T, ws, stream);
    kernels::rms_norm(b.mlp, lw.post_ffw_norm_1.f32(), b.mlp, T, E, 1, c.rms_eps, stream);
    dump("ffn_mlp", b.mlp, {E, T, 1, 1});

    // 3. The routed experts. The router reads rms(attn_out) / sqrt(n_embd) * its input scale, not the experts' input;
    // both norms share one pass over attn_out.
    kernels::rms_norm_dual(b.residual, lw.pre_ffw_norm_2.f32(), b.xn, lw.router_scale.f32(), b.blk, T, E, 1,
                           c.rms_eps, 1.0f / std::sqrt(float(E)), stream);
    kernels::matmul(lw.router.view(), b.blk, b.router_logits, T, ws, stream);
    dump("ffn_moe_logits", b.router_logits, {c.n_expert, T, 1, 1});
    // The per-expert output scale (ffn_down_exps.scale) is folded into the routing weights.
    kernels::router_topk(b.router_logits, b.topk_ids, b.topk_weights, T, c.n_expert, c.n_expert_used, 0, stream,
                         lw.expert_scale.tensor != nullptr ? lw.expert_scale.f32() : nullptr);
    if (dumper != nullptr)
        dumper->write_i32(std::format("ffn_moe_topk-{}", il), b.topk_ids, {c.n_expert_used, T, 1, 1}, stream);
    if (router_ids_out != nullptr)
        gpu::copy_async(router_ids_out, b.topk_ids, size_t(T * c.n_expert_used) * sizeof(int32_t), stream);
    if (router_weights_out != nullptr)
        gpu::copy_async(router_weights_out, b.topk_weights, size_t(T * c.n_expert_used) * sizeof(float), stream);
    rt.moe->run(il, b.xn, b.topk_ids, b.topk_weights, T, b.moe, stream);
    kernels::rms_norm(b.moe, lw.post_ffw_norm_2.f32(), b.moe, T, E, 1, c.rms_eps, stream);
    dump("ffn_moe", b.moe, {E, T, 1, 1});

    // 4. Combine, post-norm, residual and the layer's output scale
    kernels::rms_norm_add(b.mlp, b.moe, lw.post_ffw_norm.f32(), b.blk, T, E, 1, c.rms_eps, stream);
    dump("ffn_post_norm", b.blk, {E, T, 1, 1});
    kernels::add_inplace(b.residual, b.blk, T * E, stream);
    if (lw.out_scale != 1.0f)
        kernels::scale(b.residual, b.residual, T * E, lw.out_scale, stream);
    dump("l_out", b.residual, {E, T, 1, 1});
}

const float* Gemma4::Impl::run_head(const StepBuffers& b, const StepMeta& meta, cudaStream_t stream,
                                    ActivationDumper* dumper) const {
    const Gemma4Config& c = config;
    const int64_t E = c.n_embd;
    const int64_t T = meta.T;
    const kernels::Workspace ws{b.ws, b.ws_bytes};
    const float* gamma = weights.global.output_norm.f32();
    const float* x = nullptr;
    if (meta.all_logits) {
        kernels::rms_norm(b.residual, gamma, b.xn, T, E, 1, c.rms_eps, stream);
        x = b.xn;
    } else {
        // The last token of each sequence; the norm is per row, so only those rows are normed.
        if (meta.n_seqs == 1) {
            kernels::rms_norm(b.residual + (T - 1) * E, gamma, b.lm_in, 1, E, 1, c.rms_eps, stream);
        } else if (meta.n_seq_tokens == 1) {
            kernels::rms_norm(b.residual, gamma, b.lm_in, meta.n_seqs, E, 1, c.rms_eps, stream);
        } else {
            for (int64_t s = 0; s < meta.n_seqs; ++s)
                gpu::copy_async(b.lm_in + s * E, b.residual + ((s + 1) * meta.n_seq_tokens - 1) * E,
                                size_t(E) * sizeof(float), stream);
            kernels::rms_norm(b.lm_in, gamma, b.lm_in, meta.n_seqs, E, 1, c.rms_eps, stream);
        }
        x = b.lm_in;
    }
    if (dumper != nullptr)
        dumper->write_f32("result_norm", x, {E, meta.n_out, 1, 1}, stream);
    kernels::matmul(weights.global.lm_head().view(), x, b.logits, meta.n_out, ws, stream);
    if (c.final_logit_softcap > 0)
        kernels::softcap(b.logits, b.logits, meta.n_out * c.n_vocab, c.final_logit_softcap, stream);
    if (dumper != nullptr)
        dumper->write_f32("result_output", b.logits, {c.n_vocab, meta.n_out, 1, 1}, stream);
    return b.logits;
}

} // namespace am
