#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/vision/vision_config.h"
#include "model/vision/vision_weights.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace am::vision {

// The loaded vision projector: config plus weights uploaded to one device arena. No forward pass yet.
// The tower runs on rank 0 only in TP=2; this task loads it on every rank and counts it in the memory plan.
class Model {
public:
    static Result<Model> load(const GgufModel& model, int device);
    Model(Model&&) noexcept;
    Model& operator=(Model&&) noexcept;
    ~Model();

    const Config& config() const;
    const Weights& weights() const;
    const std::string& path() const;         // the mmproj file
    uint64_t weight_bytes() const;           // tensor bytes, alignment padding excluded
    size_t vram_bytes() const;               // the arena, alignment padding included
    const std::string& type_summary() const; // "F32 x224, BF16 x110", for the startup log

private:
    struct Impl;
    explicit Model(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am::vision
