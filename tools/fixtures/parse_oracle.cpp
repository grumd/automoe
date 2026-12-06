// Parses model output with llama.cpp's chat parser for the model's template, as llama-server does, for checking the
// output parser on hand-written and recorded texts. Built against an existing llama.cpp build by
// tools/fixtures/CMakeLists.txt, never by the main build. Loads only the vocabulary.
//
// usage: parse_oracle MODEL.gguf < requests.jsonl > results.jsonl
//
// One JSON object per input line: {"text": "...", "enable_thinking": bool, "partial": bool, "tools": [...] or null,
// "tool_choice": "auto" | "none"}. Output, one line each: {"message": <OpenAI message>} or {"error": "..."}.
// The text is tokenized with special tokens parsed, the way llama-server feeds generated tokens to the parser.

#include "chat.h"
#include "common.h"
#include "llama.h"

#include <cstdio>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s MODEL.gguf < requests.jsonl\n", argv[0]);
        return 2;
    }
    llama_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (model == nullptr) {
        std::fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }
    const llama_vocab* vocab = llama_model_get_vocab(model);
    common_chat_templates_ptr tmpls = common_chat_templates_init(model, "");

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty())
            continue;
        common_json out = common_json::object();
        try {
            const common_json req = common_json::parse(line);
            common_chat_templates_inputs inputs;
            common_chat_msg user;
            user.role = "user";
            user.content = "x";
            inputs.messages = {user};
            const common_json tools = req.contains("tools") ? req.at("tools") : common_json();
            if (tools.is_array())
                inputs.tools = common_chat_tools_parse_oaicompat(tools);
            inputs.tool_choice = common_chat_tool_choice_parse_oaicompat(
                req.contains("tool_choice") ? req.at("tool_choice") : common_json("auto"), inputs.tools);
            inputs.parallel_tool_calls = true;
            inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK; // llama-server's default
            inputs.enable_thinking = req.value("enable_thinking", true);
            common_chat_session session(tmpls.get(), vocab, inputs);
            const common_chat_input input = common_chat_input_tokenize(vocab, req.at("text").get<std::string>());
            const common_chat_msg& msg = req.value("partial", false) ? session.feed(input) : session.finish(input);
            out["message"] = msg.to_json_oaicompat();
            out["generation_prompt"] = session.generation_prompt();
        } catch (const std::exception& e) {
            out["error"] = e.what();
        }
        std::cout << out.dump() << "\n" << std::flush;
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
