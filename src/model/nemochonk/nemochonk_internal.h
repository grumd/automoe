#pragma once

#include "model/nemochonk/nemochonk.h"

#include <optional>

namespace am {

struct Nemochonk::Impl {
    int device = 0;
    int tp_rank = 0;
    int tp_size = 1;
    ModelSpec spec;
    NemochonkConfig config;
    NemochonkWeights weights;
    std::optional<DenseArena> arena;
    std::optional<nemochonk::vision::Model> vision;
};

} // namespace am
