#include "base/log.h"

#include <atomic>
#include <cstdlib>
#include <ctime>
#include <string>
#include <unistd.h>

namespace am {

namespace {

std::atomic<LogLevel> g_level{LogLevel::Info};

char level_char(LogLevel level) {
    switch (level) {
    case LogLevel::Debug:
        return 'D';
    case LogLevel::Info:
        return 'I';
    case LogLevel::Warn:
        return 'W';
    case LogLevel::Error:
        return 'E';
    }
    return '?';
}

} // namespace

void set_log_level(LogLevel level) {
    g_level.store(level, std::memory_order_relaxed);
}

void log_line(LogLevel level, std::string_view message) {
    if (level < g_level.load(std::memory_order_relaxed))
        return;
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    tm local{};
    localtime_r(&ts.tv_sec, &local);
    std::string line = std::format("{:02}:{:02}:{:02}.{:03} {} {}\n", local.tm_hour, local.tm_min, local.tm_sec,
                                   ts.tv_nsec / 1000000, level_char(level), message);
    // One write per line, so lines from different threads never interleave.
    [[maybe_unused]] ssize_t written = ::write(STDERR_FILENO, line.data(), line.size());
}

void fatal_line(std::string_view message) {
    log_line(LogLevel::Error, message);
    // abort, not exit: a core dump or sanitizer trace is worth more than a clean exit here.
    std::abort();
}

} // namespace am
