#pragma once

#include "base/result.h"

#include <nlohmann/json.hpp>

namespace am {

// The shared OpenAI reasoning_effort compatibility policy for templates that use enable_thinking: "none" and "off"
// turn thinking off; any other value is passed to the template as reasoning_effort. Used by Qwen4 and Gemma 4.
Result<void> apply_enable_thinking_request_policy(nlohmann::ordered_json& template_body);

} // namespace am
