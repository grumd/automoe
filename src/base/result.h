#pragma once

#include <format>
#include <string>
#include <utility>
#include <variant>

namespace am {

struct Error {
    std::string message;
};

template <class... Args> Error make_error(std::format_string<Args...> fmt, Args&&... args) {
    return Error{std::format(fmt, std::forward<Args>(args)...)};
}

// No exceptions cross module boundaries (AGENTS.md): fallible functions return Result.
template <class T> class [[nodiscard]] Result {
  public:
    Result(T value) : v_(std::move(value)) {}
    Result(Error error) : v_(std::move(error)) {}

    bool ok() const { return v_.index() == 0; }
    explicit operator bool() const { return ok(); }

    T& value() & { return std::get<0>(v_); }
    const T& value() const& { return std::get<0>(v_); }
    T&& value() && { return std::get<0>(std::move(v_)); }
    const Error& error() const { return std::get<1>(v_); }

  private:
    std::variant<T, Error> v_;
};

template <> class [[nodiscard]] Result<void> {
  public:
    Result() = default;
    Result(Error error) : error_(std::move(error)), ok_(false) {}

    bool ok() const { return ok_; }
    explicit operator bool() const { return ok_; }
    const Error& error() const { return error_; }

  private:
    Error error_;
    bool ok_ = true;
};

using Status = Result<void>;

} // namespace am

// AM_TRY(auto x, expr): binds the value of a Result or returns its error from the enclosing function.
#define AM_CONCAT_(a, b) a##b
#define AM_CONCAT(a, b) AM_CONCAT_(a, b)
#define AM_TRY_IMPL_(tmp, decl, expr)                                                                                  \
    auto tmp = (expr);                                                                                                 \
    if (!tmp.ok())                                                                                                     \
        return tmp.error();                                                                                            \
    decl = std::move(tmp).value()
#define AM_TRY(decl, expr) AM_TRY_IMPL_(AM_CONCAT(am_try_, __LINE__), decl, expr)

// AM_CHECK(expr): returns the error of a failed Status.
#define AM_CHECK(expr)                                                                                                 \
    do {                                                                                                               \
        if (auto am_status_ = (expr); !am_status_.ok())                                                                \
            return am_status_.error();                                                                                 \
    } while (0)
