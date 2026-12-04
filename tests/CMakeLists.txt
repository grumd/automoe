# Test tiers: unit (CPU), kernel oracle (vs pinned upstream ggml), layer parity (vs llama.cpp dumps), end-to-end KLD.

add_executable(header_check header_check.cpp)
target_include_directories(header_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(header_check PRIVATE CUDA::cudart)
automoe_warnings(header_check)
add_test(NAME header_check COMMAND header_check)
