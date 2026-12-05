#pragma once

// Tables copied from llama.cpp (see unicode_data.cpp). Internal to the text module.
#include <cstddef>
#include <cstdint>
#include <utility>

namespace am::unicode {

extern const std::pair<uint32_t, uint16_t> range_flags[];
extern const size_t range_flags_count;
extern const uint32_t whitespace[];
extern const size_t whitespace_count;

} // namespace am::unicode
