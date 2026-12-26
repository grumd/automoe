# Test tiers are ctest labels: unit, gpu, oracle, parity, e2e (see tests/README.md).

# doctest is a SYSTEM include so its own warnings don't fail the build.
add_library(automoe_doctest_main STATIC doctest_main.cpp)
target_include_directories(automoe_doctest_main SYSTEM PUBLIC ${PROJECT_SOURCE_DIR}/third_party/doctest)
automoe_warnings(automoe_doctest_main)

# automoe_test(<name> SOURCES ... DEPS <module>... LABELS <tier>...)
function(automoe_test name)
  cmake_parse_arguments(T "" "" "SOURCES;DEPS;LABELS" ${ARGN})
  add_executable(${name} ${T_SOURCES})
  automoe_warnings(${name})
  target_link_libraries(${name} PRIVATE automoe_doctest_main)
  # The default data root is repo-local and git-ignored; $AUTOMOE_TEST_DATA overrides it at run time.
  target_compile_definitions(${name} PRIVATE AUTOMOE_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/.temp-data")
  foreach(dep IN LISTS T_DEPS)
    target_link_libraries(${name} PRIVATE automoe_${dep})
  endforeach()
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES LABELS "${T_LABELS}"
    SKIP_REGULAR_EXPRESSION "\\[SKIP\\]")
  if("gpu" IN_LIST T_LABELS)
    set_tests_properties(${name} PROPERTIES RESOURCE_LOCK gpu)
  endif()
endfunction()

add_executable(header_check header_check.cpp)
target_include_directories(header_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_include_directories(header_check SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/nlohmann)
target_link_libraries(header_check PRIVATE CUDA::cudart)
automoe_warnings(header_check)
add_test(NAME header_check COMMAND header_check)
set_tests_properties(header_check PROPERTIES LABELS unit)

# Module boundary lint: reads src/ and tests/lint/boundary_allowlist.txt from the source tree.
automoe_test(boundary_lint SOURCES lint/boundary_test.cpp LABELS unit)
target_compile_definitions(boundary_lint PRIVATE AUTOMOE_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

automoe_test(base_unit SOURCES base/result_test.cpp base/cpu_test.cpp base/log_test.cpp base/parallel_test.cpp DEPS base
  LABELS unit)
automoe_test(gguf_unit SOURCES gguf/gguf_test.cpp gguf/quant_test.cpp DEPS gguf LABELS unit)
automoe_test(gguf_parity SOURCES gguf/gguf_parity_test.cpp DEPS gguf LABELS parity)
automoe_test(gpu_test
  SOURCES gpu/device_test.cpp gpu/stream_test.cpp gpu/memory_test.cpp gpu/doorbell_test.cpp gpu/test_kernels.cu
  DEPS gpu LABELS gpu)
automoe_test(gpu_multigpu SOURCES gpu/multigpu_test.cpp gpu/test_kernels.cu DEPS gpu LABELS gpu multigpu)
# A broken doorbell spins forever: fail instead.
set_tests_properties(gpu_test gpu_multigpu PROPERTIES TIMEOUT 300)
automoe_test(cpu_quant_unit SOURCES kernels/cpu_quant_test.cpp DEPS kernels LABELS unit)
automoe_test(kernels_test SOURCES kernels/matmul_test.cpp kernels/mmvq_schedule_test.cu kernels/ops_test.cpp
    kernels/hc_test.cpp kernels/ihc_test.cpp kernels/engram_test.cpp kernels/mla_ops_test.cpp
    kernels/mla_indexer_test.cpp kernels/mla_attend_test.cpp kernels/gdn_test.cpp
    kernels/ple_test.cpp kernels/qsa_test.cpp
    kernels/sampler_test.cpp
    kernels/expert_cache_test.cpp kernels/vision_test.cpp kernels/vision_test.cu kernels/dflash_test.cpp
    kernels/dfly_test.cpp
    kernels/q8_1_fusion_test.cu kernels/attention_test.cpp kernels/wide_residual_test.cpp kernels/gdp_test.cpp
    kernels/dsa_test.cpp kernels/pixtral_vision_test.cpp kernels/hy_v4_vision_test.cpp
  DEPS kernels kernels_arch LABELS gpu)
automoe_test(runtime_unit SOURCES runtime/row_store_test.cpp runtime/tuner_test.cpp runtime/moe_planner_test.cpp
  DEPS runtime LABELS unit gpu)
automoe_test(runtime_test SOURCES runtime/state_test.cpp runtime/moe_test.cpp DEPS runtime kernels_arch LABELS gpu)
automoe_test(p2p_multigpu SOURCES runtime/p2p_test.cpp DEPS runtime kernels_arch LABELS gpu multigpu)
set_tests_properties(p2p_multigpu PROPERTIES TIMEOUT 300)
automoe_test(ops_parity SOURCES kernels/ops_parity_test.cpp DEPS kernels gguf runtime model_qwen4 LABELS gpu parity qwen4)
automoe_test(model_unit SOURCES model/model_unit_test.cpp model/ple_hash_test.cpp model/step_history_test.cpp DEPS model_qwen4 LABELS unit qwen4)
automoe_test(dflash_unit SOURCES model/dflash_unit_test.cpp DEPS model_qwen4 LABELS unit qwen4)
automoe_test(vision_unit SOURCES model/vision_unit_test.cpp DEPS model_qwen4 LABELS unit qwen4)
automoe_test(nemochonk_vision_unit SOURCES model/nemochonk_vision_unit_test.cpp DEPS model_nemochonk LABELS unit nemochonk)
automoe_test(nemochonk_unit SOURCES model/nemochonk_unit_test.cpp DEPS model_nemochonk LABELS unit nemochonk)
automoe_test(hy_v4_flash_unit SOURCES model/hy_v4_flash_unit_test.cpp DEPS model_hy_v4_flash LABELS unit hy_v4_flash)
automoe_test(hy_v4_flash_gpu SOURCES model/hy_v4_flash_gpu_test.cpp DEPS model_hy_v4_flash LABELS gpu hy_v4_flash)
automoe_test(hy_v4_flash_tp SOURCES model/hy_v4_flash_tp_test.cpp DEPS model_hy_v4_flash LABELS gpu multigpu hy_v4_flash)
set_tests_properties(hy_v4_flash_tp PROPERTIES TIMEOUT 300)
automoe_test(hy_v4_flash_dfly SOURCES model/hy_v4_flash_dfly_test.cpp DEPS model_hy_v4_flash engine LABELS gpu fast hy_v4_flash)
automoe_test(hy_v4_flash_vision_gpu SOURCES model/hy_v4_flash_vision_gpu_test.cpp DEPS model_hy_v4_flash LABELS gpu hy_v4_flash)
automoe_test(hy_v4_flash_vision_parity SOURCES model/hy_v4_flash_vision_parity_test.cpp DEPS model_hy_v4_flash LABELS gpu parity hy_v4_flash)
automoe_test(nemochonk_vision_gpu SOURCES model/nemochonk_vision_gpu_test.cpp DEPS model_nemochonk LABELS gpu nemochonk)
automoe_test(nemochonk_vision_parity SOURCES model/nemochonk_vision_parity_test.cpp DEPS model_nemochonk LABELS gpu parity nemochonk)
set_tests_properties(nemochonk_vision_parity PROPERTIES TIMEOUT 1800)
automoe_test(nemochonk_gpu SOURCES model/nemochonk_gpu_test.cpp DEPS model_nemochonk LABELS gpu nemochonk)
automoe_test(nemochonk_tp SOURCES model/nemochonk_tp_test.cpp DEPS model_nemochonk LABELS gpu multigpu nemochonk)
set_tests_properties(nemochonk_tp PROPERTIES TIMEOUT 300)
automoe_test(nemochonk_layer_parity SOURCES model/nemochonk_layer_parity_test.cpp DEPS model_nemochonk LABELS gpu parity nemochonk)
set_tests_properties(nemochonk_layer_parity PROPERTIES TIMEOUT 1800)
automoe_test(nemochonk_parity SOURCES model/nemochonk_parity_test.cpp DEPS model_nemochonk engine LABELS gpu parity nemochonk)
target_include_directories(nemochonk_parity SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/nlohmann)
set_tests_properties(nemochonk_parity PROPERTIES TIMEOUT 3600)
automoe_test(vision_image_test SOURCES model/vision_image_test.cpp DEPS model LABELS unit)
automoe_test(gemma4_unit SOURCES model/gemma4_unit_test.cpp DEPS model_gemma4 LABELS unit gemma4)
automoe_test(gemma4_layer_parity SOURCES model/gemma4_layer_parity_test.cpp DEPS model_gemma4 LABELS gpu parity gemma4)
set_tests_properties(gemma4_layer_parity PROPERTIES TIMEOUT 1200)
automoe_test(gemma4_parity SOURCES model/gemma4_parity_test.cpp DEPS model_gemma4 engine LABELS gpu parity gemma4)
target_include_directories(gemma4_parity SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/nlohmann)
set_tests_properties(gemma4_parity PROPERTIES TIMEOUT 1800)
automoe_test(model_gpu SOURCES model/model_gpu_test.cpp DEPS model_qwen4 LABELS gpu qwen4)
automoe_test(model_tp_multigpu SOURCES model/model_tp_test.cpp DEPS model_qwen4 LABELS gpu multigpu qwen4)
set_tests_properties(model_tp_multigpu PROPERTIES TIMEOUT 300)
automoe_test(model_parity SOURCES model/model_parity_test.cpp DEPS model_qwen4 LABELS gpu parity qwen4)
automoe_test(dflash_parity SOURCES model/dflash_parity_test.cpp DEPS model_qwen4 LABELS gpu parity qwen4)
set_tests_properties(dflash_parity PROPERTIES TIMEOUT 1800)
automoe_test(vision_parity SOURCES model/vision_parity_test.cpp DEPS model_qwen4 LABELS gpu parity qwen4)
automoe_test(layer_parity SOURCES model/layer_parity_test.cpp DEPS model_qwen4 text LABELS gpu parity qwen4)
automoe_test(engine_unit SOURCES engine/kv_pages_test.cpp engine/kv_tier_policy_test.cpp engine/prefix_cache_test.cpp
  engine/spec_test.cpp DEPS engine LABELS unit)
automoe_test(engine_test SOURCES engine/engine_test.cpp DEPS engine model_qwen4 LABELS gpu qwen4)
automoe_test(nemochonk_engine SOURCES engine/nemochonk_engine_test.cpp DEPS engine model_nemochonk LABELS gpu nemochonk)
automoe_test(hy_v4_flash_engine SOURCES engine/hy_v4_flash_engine_test.cpp DEPS engine model_hy_v4_flash LABELS gpu hy_v4_flash)
automoe_test(nemochonk_mtp SOURCES engine/nemochonk_mtp_test.cpp DEPS engine model_nemochonk LABELS gpu nemochonk)
automoe_test(cli_unit SOURCES app/cli_test.cpp ../src/app/cli.cpp DEPS engine LABELS unit)
automoe_test(engine_tp_multigpu SOURCES engine/engine_tp_test.cpp DEPS engine model_qwen4 LABELS gpu multigpu qwen4)
set_tests_properties(engine_tp_multigpu PROPERTIES TIMEOUT 300)
automoe_test(engine_parity SOURCES engine/engine_parity_test.cpp DEPS engine model_qwen4 text LABELS gpu parity qwen4)
automoe_test(text_unit SOURCES text/text_unit_test.cpp DEPS text LABELS unit)
automoe_test(text_parity SOURCES text/text_parity_test.cpp DEPS text LABELS parity)
target_compile_definitions(text_parity PRIVATE AUTOMOE_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
automoe_test(server_unit SOURCES server/server_unit_test.cpp DEPS server LABELS unit)
automoe_test(server_e2e SOURCES server/server_e2e_test.cpp DEPS server model_qwen4 LABELS gpu e2e qwen4)
target_compile_definitions(server_e2e PRIVATE AUTOMOE_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
# The test talks to the server with cpp-httplib's client.
target_include_directories(server_e2e SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
automoe_test(server_vision_e2e SOURCES server/server_vision_e2e_test.cpp DEPS server model_qwen4 LABELS gpu e2e qwen4)
target_compile_definitions(server_vision_e2e PRIVATE AUTOMOE_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
target_include_directories(server_vision_e2e SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
automoe_test(nemochonk_server_e2e SOURCES server/nemochonk_server_e2e_test.cpp DEPS server model_nemochonk text LABELS gpu e2e nemochonk)
target_compile_definitions(nemochonk_server_e2e PRIVATE AUTOMOE_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
target_include_directories(nemochonk_server_e2e SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)

# End-to-end KLD evaluation runner: standalone binary, never adds flags to automoe.
automoe_test(kld_score_test SOURCES kld/kld_score_test.cpp kld/kld_score.cu DEPS gpu LABELS gpu)
add_executable(automoe_kld kld/automoe_kld.cpp kld/kld_score.cu)
automoe_warnings(automoe_kld)
target_link_libraries(automoe_kld PRIVATE automoe_engine automoe_model_qwen4 automoe_model_gemma4 automoe_model_nemochonk
  automoe_model_hy_v4_flash automoe_text)

# Decode benchmark: standalone like automoe_kld.
add_executable(automoe_decode bench/automoe_decode.cpp)
automoe_warnings(automoe_decode)
target_link_libraries(automoe_decode PRIVATE automoe_engine automoe_model_qwen4 automoe_text)
target_compile_definitions(automoe_decode PRIVATE AUTOMOE_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# Sampler timing: per-parameter sample_tokens/sample_draft cost at the model's vocabulary, not a ctest
# test.
add_executable(sampler_bench bench/sampler_bench.cpp)
automoe_warnings(sampler_bench)
target_link_libraries(sampler_bench PRIVATE automoe_kernels)

# The mmvq shape gate: per-shape plans at the model's shapes, not a ctest test.
add_executable(gemv_shape_gate bench/gemv_gate.cu)
automoe_warnings(gemv_shape_gate)
target_compile_definitions(gemv_shape_gate PRIVATE AM_MMVQ_GATE_PLANS=1)
target_link_libraries(gemv_shape_gate PRIVATE automoe_kernels)

# The oracle (cmake/oracle.cmake): upstream ggml, linked only into oracle-labelled tests and their tools.
if(AUTOMOE_BUILD_ORACLE)
  add_library(automoe_oracle STATIC oracle/ggml_oracle.cpp)
  target_include_directories(automoe_oracle PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/oracle)
  target_link_libraries(automoe_oracle PUBLIC ggml)
  automoe_warnings(automoe_oracle)

  add_executable(kernels_oracle
    kernels/matmul_oracle_test.cpp kernels/ops_oracle_test.cpp kernels/hc_oracle_test.cpp kernels/ihc_oracle_test.cpp
    kernels/engram_oracle_test.cpp kernels/mla_oracle_test.cpp kernels/gdn_oracle_test.cpp kernels/gdp_oracle_test.cpp
    kernels/dsa_oracle_test.cpp
    kernels/qsa_oracle_test.cpp kernels/cpu_quant_oracle_test.cpp
    kernels/vision_oracle_test.cpp kernels/dflash_oracle_test.cpp kernels/attention_oracle_test.cpp)
  automoe_warnings(kernels_oracle)
  target_link_libraries(kernels_oracle PRIVATE automoe_doctest_main automoe_kernels automoe_kernels_arch automoe_oracle)
  target_compile_definitions(kernels_oracle PRIVATE AUTOMOE_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/.temp-data")

  function(automoe_oracle_test name file)
    set(labels gpu oracle ${ARGN})
    add_test(NAME ${name} COMMAND kernels_oracle -sf=*${file})
    set_tests_properties(${name} PROPERTIES
      LABELS "${labels}"
      RESOURCE_LOCK gpu
      TIMEOUT 600
      SKIP_REGULAR_EXPRESSION "\\[SKIP\\]"
      ENVIRONMENT "LSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/oracle/lsan.supp:print_suppressions=0")
  endfunction()

  automoe_oracle_test(oracle_matmul matmul_oracle_test.cpp)
  automoe_oracle_test(oracle_ops ops_oracle_test.cpp)
  automoe_oracle_test(oracle_attention attention_oracle_test.cpp)
  automoe_oracle_test(oracle_qsa qsa_oracle_test.cpp qwen4)
  automoe_oracle_test(oracle_gdn gdn_oracle_test.cpp qwen4)
  automoe_oracle_test(oracle_hc hc_oracle_test.cpp qwen4)
  automoe_oracle_test(oracle_ihc ihc_oracle_test.cpp)
  automoe_oracle_test(oracle_engram engram_oracle_test.cpp)
  automoe_oracle_test(oracle_mla mla_oracle_test.cpp)
  automoe_oracle_test(oracle_dflash dflash_oracle_test.cpp qwen4)
  automoe_oracle_test(oracle_gdp gdp_oracle_test.cpp nemochonk)
  automoe_oracle_test(oracle_dsa dsa_oracle_test.cpp nemochonk)
  automoe_oracle_test(oracle_vision vision_oracle_test.cpp)
  automoe_oracle_test(oracle_cpu_quant cpu_quant_oracle_test.cpp)

  # Timing runs: not a ctest test.
  add_executable(kernels_matmul_bench oracle/matmul_bench.cpp)
  automoe_warnings(kernels_matmul_bench)
  target_link_libraries(kernels_matmul_bench PRIVATE automoe_doctest_main automoe_kernels automoe_oracle)
  add_executable(kernels_attention_bench oracle/attention_bench.cpp)
  automoe_warnings(kernels_attention_bench)
  target_link_libraries(kernels_attention_bench PRIVATE automoe_doctest_main automoe_kernels automoe_oracle)
endif()

# The same tests under a restricted affinity mask: detect_cpu must count only the allowed CPUs.
# Assumes CPUs 0 and 1 are in the allowed set.
find_program(TASKSET taskset)
cmake_host_system_information(RESULT host_logical_cpus QUERY NUMBER_OF_LOGICAL_CORES)
if(TASKSET AND host_logical_cpus GREATER_EQUAL 2)
  add_test(NAME base_unit_taskset COMMAND ${TASKSET} -c 0,1 $<TARGET_FILE:base_unit>)
  set_tests_properties(base_unit_taskset PROPERTIES LABELS unit ENVIRONMENT AUTOMOE_TEST_EXPECT_CPUS=2)
endif()
