# Modules are added bottom-up with automoe_module() as their tasks land (see AGENTS.md layering).

automoe_module(base SOURCES base/cpu.cpp base/host_memory.cpp base/log.cpp base/parallel.cpp)
automoe_module(gguf SOURCES gguf/gguf.cpp gguf/quant.cpp DEPS base)
automoe_module(gpu SOURCES gpu/device.cpp gpu/doorbell.cpp gpu/memory.cpp gpu/stream.cpp DEPS base CUDA)
automoe_module(kernels
  SOURCES kernels/activations.cu kernels/expert_cache.cu kernels/gdn.cu kernels/hc.cu kernels/matmul.cu kernels/moe_combine.cu kernels/norm.cu
    kernels/ple.cu kernels/qsa.cu kernels/rope.cu kernels/router.cu kernels/sampler.cu kernels/float/gemm.cu kernels/float/mmf.cu
    kernels/float/mmvf.cu kernels/quant/getrows.cu kernels/quant/mmid.cu kernels/quant/mmq.cu kernels/quant/mmq_few.cu
    kernels/quant/mmvq.cu kernels/quant/quantize.cu
  DEPS base gguf gpu CUDA)
# ggml-cuda builds with fast math; the same flag keeps results bit-identical to the oracle.
target_compile_options(automoe_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math>)
automoe_module(runtime SOURCES runtime/expert_store.cpp runtime/moe_executor.cpp runtime/ple_hash.cpp
    runtime/row_store.cpp runtime/state.cpp
  DEPS base gguf gpu kernels)
automoe_module(model SOURCES model/qwen4.cpp model/qwen4_config.cpp model/qwen4_weights.cpp
  DEPS base gguf gpu kernels runtime)
automoe_module(engine SOURCES engine/channel.cpp engine/engine.cpp DEPS base gguf gpu kernels runtime model)
automoe_module(text
  SOURCES text/chat_template.cpp text/qwen_output.cpp text/tokenizer.cpp text/unicode.cpp text/unicode_data.cpp
  DEPS base gguf)
# Copied header-only libraries are system includes, so their own warnings don't fail the build.
# nlohmann/json is in the public interface (ChatTemplate::apply); minja stays inside the module.
target_include_directories(automoe_text SYSTEM PUBLIC ${PROJECT_SOURCE_DIR}/third_party/nlohmann
  PRIVATE ${PROJECT_SOURCE_DIR}/third_party/minja)
automoe_module(server SOURCES server/api.cpp server/server.cpp DEPS base gguf gpu kernels runtime model engine text)
# cpp-httplib stays inside the module; the end-to-end test adds it for its client.
target_include_directories(automoe_server SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
find_package(Threads REQUIRED)
target_link_libraries(automoe_server PUBLIC Threads::Threads)

add_executable(automoe app/main.cpp)
automoe_warnings(automoe)
target_compile_definitions(automoe PRIVATE AUTOMOE_VERSION="${PROJECT_VERSION}")
target_link_libraries(automoe PRIVATE automoe_server)
