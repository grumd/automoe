# Fixture tools, built against an existing llama.cpp build. Never part of the main build.
#   cmake -S tools/fixtures -B build/fixtures -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build/fixtures
cmake_minimum_required(VERSION 3.28)
project(automoe_fixtures LANGUAGES CXX)

set(LLAMA_CPP_DIR "" CACHE PATH "llama.cpp source tree (pinned commit)")
if(NOT LLAMA_CPP_DIR AND DEFINED ENV{AUTOMOE_TEST_LLAMA_CPP})
  set(LLAMA_CPP_DIR "$ENV{AUTOMOE_TEST_LLAMA_CPP}")
endif()
if(NOT LLAMA_CPP_DIR)
  message(FATAL_ERROR "set AUTOMOE_TEST_LLAMA_CPP or pass -DLLAMA_CPP_DIR=<llama.cpp checkout>")
endif()
set(LLAMA_CPP_BUILD "${LLAMA_CPP_DIR}/build" CACHE PATH "llama.cpp build directory")
set(LLAMA_LIB_DIR "${LLAMA_CPP_BUILD}/bin")

add_executable(llama_dump llama_dump.cpp)
target_compile_features(llama_dump PRIVATE cxx_std_20)
target_compile_options(llama_dump PRIVATE -Wall -Wextra)
target_include_directories(llama_dump SYSTEM PRIVATE
    "${LLAMA_CPP_DIR}/include" "${LLAMA_CPP_DIR}/ggml/include" "${LLAMA_CPP_DIR}/common" "${LLAMA_CPP_DIR}/vendor")
target_link_libraries(llama_dump PRIVATE
    "${LLAMA_LIB_DIR}/libllama-common.so" "${LLAMA_LIB_DIR}/libllama.so"
    "${LLAMA_LIB_DIR}/libggml.so" "${LLAMA_LIB_DIR}/libggml-base.so")
set_target_properties(llama_dump PROPERTIES BUILD_RPATH "${LLAMA_LIB_DIR}")

# The parser oracle: llama.cpp's chat parser on arbitrary text, for checking hand-written cases.
add_executable(parse_oracle parse_oracle.cpp)
target_compile_features(parse_oracle PRIVATE cxx_std_20)
target_compile_options(parse_oracle PRIVATE -Wall -Wextra)
target_include_directories(parse_oracle SYSTEM PRIVATE
    "${LLAMA_CPP_DIR}/include" "${LLAMA_CPP_DIR}/ggml/include" "${LLAMA_CPP_DIR}/common" "${LLAMA_CPP_DIR}/vendor")
target_link_libraries(parse_oracle PRIVATE
    "${LLAMA_LIB_DIR}/libllama-common.so" "${LLAMA_LIB_DIR}/libllama.so"
    "${LLAMA_LIB_DIR}/libggml.so" "${LLAMA_LIB_DIR}/libggml-base.so")
set_target_properties(parse_oracle PROPERTIES BUILD_RPATH "${LLAMA_LIB_DIR}")

# The vision fixture dumper: mtmd preprocessing, tower activations, image embeddings, first-step logits.
add_executable(vision_dump vision_dump.cpp)
target_compile_features(vision_dump PRIVATE cxx_std_20)
target_compile_options(vision_dump PRIVATE -Wall -Wextra)
target_include_directories(vision_dump SYSTEM PRIVATE
    "${LLAMA_CPP_DIR}/include" "${LLAMA_CPP_DIR}/ggml/include" "${LLAMA_CPP_DIR}/common"
    "${LLAMA_CPP_DIR}/vendor" "${LLAMA_CPP_DIR}/tools/mtmd")
target_link_libraries(vision_dump PRIVATE
    "${LLAMA_LIB_DIR}/libmtmd.so" "${LLAMA_LIB_DIR}/libllama-common.so" "${LLAMA_LIB_DIR}/libllama.so"
    "${LLAMA_LIB_DIR}/libggml.so" "${LLAMA_LIB_DIR}/libggml-base.so")
set_target_properties(vision_dump PROPERTIES BUILD_RPATH "${LLAMA_LIB_DIR}")

# The DFlash2 fixture dumper: target taps, draft injection/block activations, selector lattice and proposals.
add_executable(dflash_dump dflash_dump.cpp)
target_compile_features(dflash_dump PRIVATE cxx_std_20)
target_compile_options(dflash_dump PRIVATE -Wall -Wextra)
target_include_directories(dflash_dump SYSTEM PRIVATE
    "${LLAMA_CPP_DIR}/include" "${LLAMA_CPP_DIR}/ggml/include" "${LLAMA_CPP_DIR}/common" "${LLAMA_CPP_DIR}/vendor")
target_link_libraries(dflash_dump PRIVATE
    "${LLAMA_LIB_DIR}/libllama-common.so" "${LLAMA_LIB_DIR}/libllama.so"
    "${LLAMA_LIB_DIR}/libggml.so" "${LLAMA_LIB_DIR}/libggml-base.so")
set_target_properties(dflash_dump PROPERTIES BUILD_RPATH "${LLAMA_LIB_DIR}")
