#pragma once

#include "base/result.h"

#include <nlohmann/json.hpp>

namespace am {

// Hy4.1-flash request policy: reasoning_effort defaults to "high" and accepts only "high" and "no_think".
// Conflicting or invalid values (and non-string reasoning_effort or non-boolean preserved_thinking) are rejected.
Result<void> apply_hy_v4_request_policy(nlohmann::ordered_json& template_body);

} // namespace am
