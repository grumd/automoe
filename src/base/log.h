#pragma once

#include <format>
#include <string_view>
#include <utility>

namespace am {

enum class LogLevel { Debug, Info, Warn, Error };

void set_log_level(LogLevel level);
void log_line(LogLevel level, std::string_view message);
[[noreturn]] void fatal_line(std::string_view message);

template <class... Args> void log_info(std::format_string<Args...> fmt, Args&&... args) {
    log_line(LogLevel::Info, std::format(fmt, std::forward<Args>(args)...));
}
template <class... Args> void log_warn(std::format_string<Args...> fmt, Args&&... args) {
    log_line(LogLevel::Warn, std::format(fmt, std::forward<Args>(args)...));
}
template <class... Args> void log_error(std::format_string<Args...> fmt, Args&&... args) {
    log_line(LogLevel::Error, std::format(fmt, std::forward<Args>(args)...));
}
template <class... Args> void log_debug(std::format_string<Args...> fmt, Args&&... args) {
    log_line(LogLevel::Debug, std::format(fmt, std::forward<Args>(args)...));
}

// For invariants and unrecoverable runtime errors (ARCHITECTURE.md section 9).
template <class... Args> [[noreturn]] void fatal(std::format_string<Args...> fmt, Args&&... args) {
    fatal_line(std::format(fmt, std::forward<Args>(args)...));
}

} // namespace am
