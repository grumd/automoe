#include "base/result.h"

#include <doctest.h>
#include <memory>

namespace {

am::Result<int> parse(int x) {
    if (x < 0)
        return am::make_error("negative: {}", x);
    return x * 2;
}

// Two levels of propagation: parse -> twice -> quadruple.
am::Result<int> twice(int x) {
    AM_TRY(int y, parse(x));
    return y * 2;
}

am::Result<int> quadruple(int x) {
    AM_TRY(int y, twice(x));
    return y * 2;
}

am::Status check_positive(int x) {
    if (x <= 0)
        return am::make_error("not positive: {}", x);
    return {};
}

am::Status check_both(int a, int b) {
    AM_CHECK(check_positive(a));
    AM_CHECK(check_positive(b));
    return {};
}

am::Status check_nested(int a, int b) {
    AM_CHECK(check_both(a, b));
    return {};
}

am::Result<std::unique_ptr<int>> make_box(int x) {
    if (x < 0)
        return am::make_error("negative box: {}", x);
    return std::make_unique<int>(x);
}

am::Result<int> unbox(int x) {
    AM_TRY(std::unique_ptr<int> box, make_box(x));
    return *box + 1;
}

} // namespace

TEST_CASE("Result holds a value or an error") {
    am::Result<int> ok = parse(3);
    REQUIRE(ok.ok());
    CHECK(bool(ok));
    CHECK(ok.value() == 6);

    am::Result<int> bad = parse(-1);
    REQUIRE_FALSE(bad.ok());
    CHECK_FALSE(bool(bad));
    CHECK(bad.error().message == "negative: -1");
}

TEST_CASE("Status") {
    am::Status ok = check_positive(1);
    CHECK(ok.ok());
    am::Status bad = check_positive(0);
    REQUIRE_FALSE(bad.ok());
    CHECK(bad.error().message == "not positive: 0");
}

TEST_CASE("AM_TRY propagates values and errors through two levels") {
    am::Result<int> ok = quadruple(1);
    REQUIRE(ok.ok());
    CHECK(ok.value() == 8);

    am::Result<int> bad = quadruple(-5);
    REQUIRE_FALSE(bad.ok());
    CHECK(bad.error().message == "negative: -5");
}

TEST_CASE("AM_CHECK propagates the first error through two levels") {
    CHECK(check_nested(1, 2).ok());
    am::Status first = check_nested(0, -1);
    REQUIRE_FALSE(first.ok());
    CHECK(first.error().message == "not positive: 0");
    am::Status second = check_nested(1, -1);
    REQUIRE_FALSE(second.ok());
    CHECK(second.error().message == "not positive: -1");
}

TEST_CASE("Result with a move-only value") {
    am::Result<std::unique_ptr<int>> box = make_box(7);
    REQUIRE(box.ok());
    std::unique_ptr<int> owned = std::move(box).value();
    REQUIRE(owned != nullptr);
    CHECK(*owned == 7);

    CHECK(unbox(41).value() == 42);
    am::Result<int> bad = unbox(-2);
    REQUIRE_FALSE(bad.ok());
    CHECK(bad.error().message == "negative box: -2");
}
