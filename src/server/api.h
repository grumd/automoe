#pragma once

// The OpenAI chat completions API as plain functions over JSON and text, so the HTTP layer only moves bytes.

#include "base/result.h"
#include "kernels/sampler.h"
#include "model/vision_image.h"
#include "text/output_parser.h"

#include <array>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace am {

struct SamplingDefaults;

// Converts a model's advertised SamplingDefaults (e.g. from Engine::sampling_defaults()) into SamplingParams.
kernels::SamplingParams sampling_defaults(const SamplingDefaults& defaults);

// One validated chat completion request.
struct ChatRequest {
    nlohmann::ordered_json template_body; // for ChatTemplate::apply: messages, tools, chat_template_kwargs
    nlohmann::ordered_json tools;         // for the output parser; null when tool_choice is "none"
    std::vector<std::string> image_urls;  // image content parts in message order (data:, absolute path or file://)
    std::string model;                    // echoed back; empty: the served model's id
    bool stream = false;
    bool include_usage = false;       // stream_options.include_usage
    std::optional<int> max_tokens;    // max_completion_tokens or max_tokens
    kernels::SamplingParams sampling; // the defaults for missing fields; a random seed when there is none
    std::vector<std::string> stop;
    bool ignore_eos = false;
};

// Compiles the chat request JSON Schema once at server start.
void init_chat_request_schema();

class ChatTemplate;
class Tokenizer;

// The prompt of a request whose messages contain images: the rendered chat text with one <__media__> marker per
// image, the token ids with each marker expanded by the model's PromptSpec, the M-RoPE 4-tuples (t, y, x, z) when the
// spec asks for them (none for a non-M-RoPE model), and the prompt cells that receive each image's embeddings.
// `images` must be in marker order.
struct ImagePromptSpan {
    std::vector<int32_t> cells; // prompt cell of each image embedding row, row-major, strictly increasing
};
struct ImagePrompt {
    std::string text;
    std::vector<int32_t> tokens;
    std::vector<std::array<int32_t, 4>> positions;
    std::vector<ImagePromptSpan> image_spans;
    int64_t next_pos = 0;
};
Result<ImagePrompt> build_image_prompt(const ChatRequest& request, const ChatTemplate& chat_template,
                                       const Tokenizer& tokenizer, const vision::PromptSpec& prompt_spec,
                                       const std::vector<vision::Preprocessed>& images);

// Validates the request body against the chat request JSON Schema and maps it to a ChatRequest. On
// failure, the error message names the failing JSON pointer and rule; when error_param is non-null, it receives
// the pointer (for the OpenAI error body's "param" field).
Result<ChatRequest> parse_chat_request(const nlohmann::ordered_json& body, const kernels::SamplingParams& defaults,
                                       uint64_t random_seed, std::string* error_param = nullptr);

// What one generated piece of text changed in the message.
struct MessageDelta {
    std::string reasoning;
    std::string content;
    struct Call {
        size_t index = 0;
        std::string id; // with the name, the first time a call shows
        std::string name;
        std::string arguments;
    };
    std::vector<Call> calls;
    bool empty() const { return reasoning.empty() && content.empty() && calls.empty(); }
};

// Turns the generated text into message deltas: stop strings (matched on the text, held back only while one may
// still be forming), the output parser, and the difference to what was already sent.
class ReplyStream {
public:
    ReplyStream(const OutputParser& parser, std::vector<std::string> stop, bool reasoning_open,
                nlohmann::ordered_json tools, uint64_t id_seed);

    // Adds generated text and returns what the client hasn't seen yet. After a stop string matched, it adds nothing.
    MessageDelta push(std::string_view piece);
    // Parses the final text, held-back text included, and returns the rest.
    MessageDelta finish();
    bool stopped() const { return stopped_; }              // a stop string matched
    const ParsedMessage& message() const { return sent_; } // after finish(): the reply, tool calls with their ids

private:
    MessageDelta advance(const ParsedMessage& now);

    const OutputParser* parser_;
    std::vector<std::string> stop_;
    bool reasoning_open_;
    nlohmann::ordered_json tools_;
    std::mt19937_64 ids_;
    std::string text_;
    bool stopped_ = false;
    ParsedMessage sent_;
};

// Response bodies. `finish_reason` is "stop", "length" or "tool_calls".
struct Usage {
    int prompt_tokens = 0;
    int completion_tokens = 0;
    int cached_tokens = 0; // prompt_tokens_details.cached_tokens: prompt tokens the prefix cache served
};
nlohmann::ordered_json chat_completion(const std::string& id, int64_t created, const std::string& model,
                                       const ParsedMessage& message, const std::string& finish_reason,
                                       const Usage& usage);
nlohmann::ordered_json chat_chunk(const std::string& id, int64_t created, const std::string& model,
                                  const nlohmann::ordered_json& delta, const nlohmann::ordered_json& finish_reason);
nlohmann::ordered_json delta_json(const MessageDelta& delta);
nlohmann::ordered_json usage_json(const Usage& usage);
nlohmann::ordered_json error_json(std::string_view message, std::string_view type, std::string_view param = {});
std::string sse_event(const nlohmann::ordered_json& data);

// A random id of `n` letters and digits.
std::string random_id(std::mt19937_64& rng, size_t n);

} // namespace am
