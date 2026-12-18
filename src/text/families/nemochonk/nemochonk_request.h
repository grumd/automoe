#pragma once

#include "base/result.h"

#include <nlohmann/json.hpp>

namespace am {

// NemoChonk/Tekken v15 request policy: reasoning_effort defaults to "high" and accepts only "low", "high" and
// "max". A conflicting or invalid chat_template_kwargs.reasoning_effort (and "none"/"off") is rejected.
Result<void> apply_nemochonk_request_policy(nlohmann::ordered_json& template_body);

} // namespace am
