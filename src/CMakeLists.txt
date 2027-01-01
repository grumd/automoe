# Modules are added bottom-up with automoe_module() as their tasks land (see AGENTS.md layering).

automoe_module(base SOURCES base/cpu.cpp base/host_memory.cpp base/log.cpp base/parallel.cpp)
automoe_module(gguf SOURCES gguf/companion.cpp gguf/gguf.cpp gguf/quant.cpp DEPS base)
automoe_module(gpu SOURCES gpu/device.cpp gpu/doorbell.cpp gpu/memory.cpp gpu/stream.cpp DEPS base CUDA)
automoe_module(kernels
  SOURCES kernels/activations.cu kernels/attention/attention.cu kernels/attention/decode.cu
    kernels/attention/prefill.cu kernels/commit_rows.cu kernels/expert_cache.cu kernels/kv_tier.cu kernels/matmul.cu
    kernels/moe_combine.cu kernels/norm.cu kernels/comm.cu kernels/rope.cu kernels/router.cu kernels/sampler.cu
    kernels/sampler_spec.cu
    kernels/float/gemm.cu kernels/float/mmf.cu kernels/float/mmvf.cu
    kernels/quant/getrows.cu kernels/quant/mmid.cu kernels/quant/mmq.cu kernels/quant/mmq_few.cu
    kernels/quant/mmvq.cu kernels/quant/quantize.cu
    kernels/cpu/cpu_quant.cpp kernels/cpu/cpu_quant_scalar.cpp kernels/cpu/cpu_quant_avx2.cpp
    kernels/cpu/cpu_quant_avx512.cpp kernels/cpu/cpu_quant_avx512_vnni.cpp
  DEPS base gguf gpu CUDA)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set_source_files_properties(kernels/cpu/cpu_quant_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(kernels/cpu/cpu_quant_avx512.cpp PROPERTIES
    COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mf16c")
  set_source_files_properties(kernels/cpu/cpu_quant_avx512_vnni.cpp PROPERTIES
    COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512vnni;-mf16c;-mfma")
endif()
# ggml-cuda builds with fast math; the same flag keeps results bit-identical to the oracle.
target_compile_options(automoe_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math>)
# Model-architecture kernels: linkable only by model families and the tests/tools that drive them directly.
automoe_module(kernels_arch
  SOURCES kernels/arch/arch.cu kernels/arch/dflash.cu kernels/arch/dfly.cu kernels/arch/dsa.cu kernels/arch/dsa_tp.cu
    kernels/arch/engram.cu kernels/arch/gdp.cu kernels/arch/gdn.cu
    kernels/arch/hc.cu kernels/arch/hy_v4_vision.cu kernels/arch/ihc.cu kernels/arch/mla.cu kernels/arch/mla_attend.cu kernels/arch/mla_indexer.cu
    kernels/arch/mla_project.cu kernels/arch/mla_tp.cu kernels/arch/pixtral_vision.cu kernels/arch/ple.cu kernels/arch/qsa_attend.cu
    kernels/arch/qsa_indexer.cu kernels/arch/vision.cu kernels/arch/wide_residual.cu
  DEPS base gguf gpu kernels CUDA)
target_compile_options(automoe_kernels_arch PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math>)
automoe_module(runtime SOURCES runtime/cpu_moe.cpp runtime/expert_store.cpp runtime/host_tier.cpp
    runtime/kv_pool.cpp runtime/kv_slab_table.cpp runtime/moe_cache.cpp runtime/moe_executor.cpp
    runtime/moe_planner.cpp runtime/moe_stream.cpp runtime/row_store.cpp runtime/state_slots.cpp
    runtime/tp_comm.cpp runtime/tp_comm_host.cpp runtime/tp_comm_p2p.cpp runtime/tuner.cpp
  DEPS base gguf gpu kernels)
automoe_module(model SOURCES model/activation_dump.cpp model/dense_arena.cpp model/vision_image.cpp
    model/weight_binder.cpp DEPS base gguf gpu kernels runtime)
# stb_image.h stays inside the module: only vision_image.cpp includes it, as a system header so its
# own warnings don't fail the build.
target_include_directories(automoe_model SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/stb)
automoe_module(model_qwen4 SOURCES
    model/qwen4/dflash_config.cpp model/qwen4/dflash_draft.cpp model/qwen4/dflash_drafter.cpp
    model/qwen4/dflash_weights.cpp
    model/qwen4/mtp_draft.cpp model/qwen4/ple_hash.cpp model/qwen4/ple_io.cpp
    model/qwen4/qwen4.cpp model/qwen4/qwen4_buffers.cpp model/qwen4/qwen4_config.cpp
    model/qwen4/qwen4_layer.cpp model/qwen4/qwen4_load.cpp model/qwen4/qwen4_loader.cpp model/qwen4/qwen4_prefill.cpp
    model/qwen4/qwen4_weights.cpp
    model/qwen4/vision/vision.cpp model/qwen4/vision/vision_config.cpp
    model/qwen4/vision/vision_weights.cpp
  DEPS base gguf gpu kernels kernels_arch runtime model)
automoe_module(model_gemma4 SOURCES
    model/gemma4/gemma4.cpp model/gemma4/gemma4_buffers.cpp model/gemma4/gemma4_config.cpp
    model/gemma4/gemma4_layer.cpp model/gemma4/gemma4_loader.cpp model/gemma4/gemma4_weights.cpp
  DEPS base gguf gpu kernels runtime model)
automoe_module(model_nemochonk SOURCES
    model/nemochonk/mtp_draft.cpp model/nemochonk/nemochonk.cpp model/nemochonk/nemochonk_buffers.cpp
    model/nemochonk/nemochonk_config.cpp model/nemochonk/nemochonk_layer.cpp
    model/nemochonk/nemochonk_load.cpp model/nemochonk/nemochonk_loader.cpp
    model/nemochonk/nemochonk_weights.cpp
    model/nemochonk/vision/vision.cpp model/nemochonk/vision/vision_config.cpp
    model/nemochonk/vision/vision_weights.cpp
  DEPS base gguf gpu kernels kernels_arch runtime model)
automoe_module(model_hy_v4_flash SOURCES
    model/hy_v4_flash/dfly_config.cpp model/hy_v4_flash/dfly_drafter.cpp model/hy_v4_flash/dfly_weights.cpp
    model/hy_v4_flash/engram_hash.cpp model/hy_v4_flash/engram_io.cpp
    model/hy_v4_flash/hy_v4_flash.cpp model/hy_v4_flash/hy_v4_flash_buffers.cpp
    model/hy_v4_flash/hy_v4_flash_config.cpp model/hy_v4_flash/hy_v4_flash_layer.cpp
    model/hy_v4_flash/hy_v4_flash_load.cpp model/hy_v4_flash/hy_v4_flash_loader.cpp
    model/hy_v4_flash/hy_v4_flash_weights.cpp
    model/hy_v4_flash/vision/vision.cpp model/hy_v4_flash/vision/vision_config.cpp
    model/hy_v4_flash/vision/vision_weights.cpp
  DEPS base gguf gpu kernels kernels_arch runtime model)
automoe_module(engine
  SOURCES engine/channel.cpp engine/engine.cpp engine/engine_init.cpp engine/memory_planner.cpp
    engine/draft_arbiter.cpp engine/kv_pages.cpp engine/prefix_cache.cpp engine/sequence_manager.cpp engine/spec.cpp
    engine/spec_controller.cpp
    engine/spec_stats.cpp engine/step_runner.cpp
  DEPS base gguf gpu kernels runtime model)
automoe_module(text
  SOURCES text/chat_template.cpp text/output_parser.cpp text/request_policy.cpp text/tokenizer.cpp
    text/families/registry.cpp text/families/qwen/qwen_output.cpp text/families/qwen/qwen_pre_tokenizer.cpp
    text/families/gemma/gemma_output.cpp text/families/gemma/gemma_peg.cpp text/families/gemma/gemma_pre_tokenizer.cpp
    text/families/gemma/gemma_schema.cpp
    text/families/nemochonk/nemochonk_output.cpp text/families/nemochonk/nemochonk_pre_tokenizer.cpp
    text/families/nemochonk/nemochonk_request.cpp
    text/families/hy_v4/hy_v4_output.cpp text/families/hy_v4/hy_v4_pre_tokenizer.cpp
    text/families/hy_v4/hy_v4_request.cpp
    text/unicode.cpp text/unicode_data.cpp
  DEPS base gguf)
# Copied header-only libraries are system includes, so their own warnings don't fail the build.
# nlohmann/json is in the public interface (ChatTemplate::apply); minja stays inside the module.
target_include_directories(automoe_text SYSTEM PUBLIC ${PROJECT_SOURCE_DIR}/third_party/nlohmann
  PRIVATE ${PROJECT_SOURCE_DIR}/third_party/minja)
add_library(automoe_json_schema_validator STATIC
  ${PROJECT_SOURCE_DIR}/third_party/json-schema-validator/src/json-patch.cpp
  ${PROJECT_SOURCE_DIR}/third_party/json-schema-validator/src/json-schema-draft7.json.cpp
  ${PROJECT_SOURCE_DIR}/third_party/json-schema-validator/src/json-uri.cpp
  ${PROJECT_SOURCE_DIR}/third_party/json-schema-validator/src/json-validator.cpp
  ${PROJECT_SOURCE_DIR}/third_party/json-schema-validator/src/smtp-address-validator.cpp
  ${PROJECT_SOURCE_DIR}/third_party/json-schema-validator/src/string-format-check.cpp)
target_include_directories(automoe_json_schema_validator
  SYSTEM PUBLIC ${PROJECT_SOURCE_DIR}/third_party/json-schema-validator/src
  SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/nlohmann)

automoe_module(server SOURCES server/api.cpp server/server.cpp DEPS base gguf gpu kernels runtime model engine text)
# cpp-httplib and json-schema-validator stay inside the module; the end-to-end test adds cpp-httplib for its client.
target_include_directories(automoe_server SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
target_link_libraries(automoe_server PRIVATE automoe_json_schema_validator)
find_package(Threads REQUIRED)
target_link_libraries(automoe_server PUBLIC Threads::Threads)

add_executable(automoe app/cli.cpp app/main.cpp app/registry.cpp)
automoe_warnings(automoe)
target_compile_definitions(automoe PRIVATE AUTOMOE_VERSION="${PROJECT_VERSION}")
target_link_libraries(automoe PRIVATE automoe_server automoe_model_qwen4 automoe_model_gemma4 automoe_model_nemochonk
  automoe_model_hy_v4_flash)
