#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/qwen4/dflash_config.h"
#include "model/qwen4/qwen4_weights.h" // DenseWeight: one tensor bound to a role

#include <cstdint>
#include <vector>

namespace am {

// One DFlash2 draft block: norm, dynamic conv + GQA, residual, norm, dynamic conv + SwiGLU, residual.
struct DflashLayerWeights {
    DenseWeight attn_norm;
    DenseWeight attn_q, attn_k, attn_v, attn_q_norm, attn_k_norm, attn_output;
    DenseWeight attn_conv_base, attn_conv_proj;
    DenseWeight ffn_norm, ffn_gate, ffn_up, ffn_down;
    DenseWeight ffn_conv_base, ffn_conv_proj;
};

// The draft's tensors. token_embd and output are the target's, so they are not bound and must not be in the
// file. Every DenseWeight keeps the source TensorInfo, which carries the file index and absolute offset: a split
// or companion file can never stand in for the draft's own.
struct DflashWeights {
    DenseWeight fc;                   // [n_taps * n_embd, n_embd], target features -> draft hidden
    DenseWeight enc_output_norm;      // [n_embd], after fc
    DenseWeight output_norm;          // [n_embd], the final decoder norm
    DenseWeight selector_hidden;      // [n_embd, rank]
    DenseWeight selector_predecessor; // [rank, n_vocab]
    DenseWeight selector_successor;   // [rank, n_vocab]
    std::vector<DflashLayerWeights> layers;
};

// Binds every tensor of `model` to one role in `w`, checking each name, shape and type against `config`.
// Matmul weights are Q8_0, Q4_K or Q6_K; norms and conv bases are F32. Fails on a missing, unknown, duplicated
// or wrongly shaped/typed tensor, and on token_embd/output/d2t (the draft uses the target's).
Result<DflashWeights> bind_dflash_weights(const GgufModel& model, const DflashConfig& config);

// The loaded DFlash2 draft: the config and weights are validated and bound but not uploaded (DflashModel in
// model/dflash_draft.h owns the device copy and the forward). `model` must outlive the draft.
class DflashDraft {
public:
    static Result<DflashDraft> load(const GgufModel& model);

    const DflashConfig& config() const { return config_; }
    const DflashWeights& weights() const { return weights_; }
    int n_tensor() const { return n_tensor_; }
    uint64_t weight_bytes() const { return weight_bytes_; }

private:
    DflashConfig config_;
    DflashWeights weights_;
    int n_tensor_ = 0;
    uint64_t weight_bytes_ = 0;
};

} // namespace am
