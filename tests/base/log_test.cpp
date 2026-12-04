#include "base/log.h"

#include <doctest.h>

TEST_CASE("each log level writes without crashing") {
    am::set_log_level(am::LogLevel::Debug);
    am::log_debug("log_test debug {}", 1);
    am::log_info("log_test info {}", 2);
    am::log_warn("log_test warn {}", 3);
    am::log_error("log_test error {}", 4);
    am::set_log_level(am::LogLevel::Info);
    am::log_debug("log_test filtered debug (must not appear)");
}
