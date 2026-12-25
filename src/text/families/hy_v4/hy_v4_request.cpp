#include "text/families/hy_v4/hy_v4_request.h"

#include <string>
#include <string_view>

namespace am {

namespace {

bool valid_effort(std::string_view value) {
    return value == "high" || value == "no_think";
}

Result<void> reject_effort(const char* field, std::string_view value) {
    return make_error("{}: '{}' is not supported (expected high or no_think)", field, value);
}

} // namespace

Result<void> apply_hy_v4_request_policy(nlohmann::ordered_json& template_body) {
    auto kwargs_it = template_body.find("chat_template_kwargs");
    if (kwargs_it == template_body.end())
        kwargs_it = template_body.emplace("chat_template_kwargs", nlohmann::ordered_json::object()).first;
    else if (kwargs_it->is_null())
        *kwargs_it = nlohmann::ordered_json::object();
    if (!kwargs_it->is_object())
        return make_error("chat_template_kwargs: expected an object");
    nlohmann::ordered_json& kwargs = *kwargs_it;

    const auto top_it = template_body.find("reasoning_effort");
    const auto nested_it = kwargs.find("reasoning_effort");
    const bool has_top = top_it != template_body.end() && !top_it->is_null();
    const bool has_nested = nested_it != kwargs.end() && !nested_it->is_null();

    if (has_top && !top_it->is_string())
        return make_error("reasoning_effort: expected a string");
    if (has_nested && !nested_it->is_string())
        return make_error("chat_template_kwargs.reasoning_effort: expected a string");

    const std::string_view top = has_top ? std::string_view(top_it->get_ref<const std::string&>()) : std::string_view{};
    const std::string_view nested =
        has_nested ? std::string_view(nested_it->get_ref<const std::string&>()) : std::string_view{};
    if (has_top && !valid_effort(top))
        return reject_effort("reasoning_effort", top);
    if (has_nested && !valid_effort(nested))
        return reject_effort("chat_template_kwargs.reasoning_effort", nested);

    std::string_view effort = "high";
    if (has_top && has_nested) {
        if (top != nested)
            return make_error("reasoning_effort: '{}' conflicts with chat_template_kwargs.reasoning_effort '{}'", top,
                              nested);
        effort = top;
    } else if (has_top) {
        effort = top;
    } else if (has_nested) {
        effort = nested;
    }

    kwargs["reasoning_effort"] = std::string(effort);
    if (top_it != template_body.end())
        template_body.erase(top_it);

    const auto top_pt = template_body.find("preserved_thinking");
    const auto nested_pt = kwargs.find("preserved_thinking");
    const bool has_top_pt = top_pt != template_body.end() && !top_pt->is_null();
    const bool has_nested_pt = nested_pt != kwargs.end() && !nested_pt->is_null();

    if (has_top_pt && !top_pt->is_boolean())
        return make_error("preserved_thinking: expected a boolean");
    if (has_nested_pt && !nested_pt->is_boolean())
        return make_error("chat_template_kwargs.preserved_thinking: expected a boolean");

    if (has_top_pt && has_nested_pt && top_pt->get<bool>() != nested_pt->get<bool>())
        return make_error("preserved_thinking conflicts with chat_template_kwargs.preserved_thinking");
    if (has_top_pt)
        kwargs["preserved_thinking"] = top_pt->get<bool>();
    if (top_pt != template_body.end())
        template_body.erase(top_pt);

    return {};
}

} // namespace am
