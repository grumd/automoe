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
  foreach(dep IN LISTS T_DEPS)
    target_link_libraries(${name} PRIVATE automoe_${dep})
  endforeach()
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES LABELS "${T_LABELS}")
endfunction()

add_executable(header_check header_check.cpp)
target_include_directories(header_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(header_check PRIVATE CUDA::cudart)
automoe_warnings(header_check)
add_test(NAME header_check COMMAND header_check)
set_tests_properties(header_check PROPERTIES LABELS unit)

automoe_test(base_unit SOURCES base/result_test.cpp base/cpu_test.cpp base/log_test.cpp DEPS base LABELS unit)
automoe_test(gguf_unit SOURCES gguf/gguf_test.cpp gguf/quant_test.cpp DEPS gguf LABELS unit)
automoe_test(gguf_parity SOURCES gguf/gguf_parity_test.cpp DEPS gguf LABELS parity)
automoe_test(gpu_test
  SOURCES gpu/device_test.cpp gpu/stream_test.cpp gpu/memory_test.cpp gpu/doorbell_test.cpp gpu/test_kernels.cu
  DEPS gpu LABELS gpu)
automoe_test(gpu_multigpu SOURCES gpu/multigpu_test.cpp gpu/test_kernels.cu DEPS gpu LABELS gpu multigpu)
# A broken doorbell spins forever: fail instead.
set_tests_properties(gpu_test gpu_multigpu PROPERTIES TIMEOUT 300)

# The same tests under a restricted affinity mask: detect_cpu must count only the allowed CPUs.
# Assumes CPUs 0 and 1 are in the allowed set.
find_program(TASKSET taskset)
cmake_host_system_information(RESULT host_logical_cpus QUERY NUMBER_OF_LOGICAL_CORES)
if(TASKSET AND host_logical_cpus GREATER_EQUAL 2)
  add_test(NAME base_unit_taskset COMMAND ${TASKSET} -c 0,1 $<TARGET_FILE:base_unit>)
  set_tests_properties(base_unit_taskset PROPERTIES LABELS unit ENVIRONMENT AUTOMOE_TEST_EXPECT_CPUS=2)
endif()
