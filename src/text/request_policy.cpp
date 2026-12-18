#include "text/request_policy.h"

namespace am {

Result<void> apply_enable_thinking_request_policy(nlohmann::ordered_json& template_body) {
    const auto effort = template_body.find("reasoning_effort");
    if (effort == template_body.end() || effort->is_null())
        return {};
    if (!effort->is_string())
        return make_error("reasoning_effort: expected a string");
    std::string value = effort->get<std::string>();
    auto kwargs_it = template_body.find("chat_template_kwargs");
    if (kwargs_it == template_body.end())
        kwargs_it = template_body.emplace("chat_template_kwargs", nlohmann::ordered_json::object()).first;
    else if (kwargs_it->is_null())
        *kwargs_it = nlohmann::ordered_json::object();
    if (!kwargs_it->is_object())
        return make_error("chat_template_kwargs: expected an object");
    nlohmann::ordered_json& kwargs = *kwargs_it;
    if (value == "none" || value == "off") {
        kwargs["enable_thinking"] = false;
        kwargs.erase("reasoning_effort");
    } else {
        kwargs["reasoning_effort"] = value;
    }
    template_body.erase("reasoning_effort");
    return {};
}

} // namespace am
