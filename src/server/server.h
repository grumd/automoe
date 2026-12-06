#pragma once

#include "base/result.h"
#include "engine/engine.h"
#include "kernels/sampler.h"
#include "text/chat_template.h"
#include "text/tokenizer.h"

#include <memory>
#include <string>

namespace am {

struct ServeOptions {
    std::string host = "127.0.0.1";
    int port = 8080;                  // 0: any free port
    std::string model_id;             // what /v1/models lists and responses name when the request doesn't
    kernels::SamplingParams sampling; // for fields a request leaves out (sampling_defaults())
};

// The OpenAI chat API in front of an Engine (ARCHITECTURE.md 2): POST /v1/chat/completions (streaming and not),
// GET /v1/models, GET /health. HTTP threads validate requests, apply the chat template, tokenize, detokenize, match
// stop strings and parse replies; the engine thread sees only tokens, and the HTTP threads never touch the GPU.
class Server {
public:
    // Binds host:port and sizes the HTTP pool from the engine's sequence cap. Fails if the address can't be bound.
    // The engine, tokenizer and template must outlive the Server.
    static Result<std::unique_ptr<Server>> bind(Engine& engine, const Tokenizer& tokenizer,
                                                const ChatTemplate& chat_template, ServeOptions options);
    ~Server();

    int port() const;
    int http_threads() const;
    // Runs the engine thread and serves until stop(). Requests still in flight then finish with an error.
    void run();
    // Thread-safe and idempotent: makes run() return.
    void stop();

private:
    struct Impl;
    explicit Server(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
