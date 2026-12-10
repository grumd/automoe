# The KLD reference tool, built against an existing llama.cpp build. Never part of the main build.
#   cmake -S tools/kld -B build/kld -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build/kld
cmake_minimum_required(VERSION 3.28)
project(automoe_kld LANGUAGES CXX)

set(LLAMA_CPP_DIR "" CACHE PATH "llama.cpp source tree (pinned commit)")
if(NOT LLAMA_CPP_DIR AND DEFINED ENV{AUTOMOE_TEST_LLAMA_CPP})
  set(LLAMA_CPP_DIR "$ENV{AUTOMOE_TEST_LLAMA_CPP}")
endif()
if(NOT LLAMA_CPP_DIR)
  message(FATAL_ERROR "set AUTOMOE_TEST_LLAMA_CPP or pass -DLLAMA_CPP_DIR=<llama.cpp checkout>")
endif()
set(LLAMA_CPP_BUILD "${LLAMA_CPP_DIR}/build" CACHE PATH "llama.cpp build directory")
set(LLAMA_LIB_DIR "${LLAMA_CPP_BUILD}/bin")

add_executable(kld kld.cpp)
target_compile_features(kld PRIVATE cxx_std_20)
target_compile_options(kld PRIVATE -Wall -Wextra)
target_include_directories(kld SYSTEM PRIVATE
    "${LLAMA_CPP_DIR}/include" "${LLAMA_CPP_DIR}/ggml/include" "${LLAMA_CPP_DIR}/common"
    "${LLAMA_CPP_DIR}/tools/mtmd" "${LLAMA_CPP_DIR}/vendor")
target_link_libraries(kld PRIVATE
    "${LLAMA_LIB_DIR}/libllama-common.so" "${LLAMA_LIB_DIR}/libllama.so" "${LLAMA_LIB_DIR}/libmtmd.so"
    "${LLAMA_LIB_DIR}/libggml.so" "${LLAMA_LIB_DIR}/libggml-base.so")
set_target_properties(kld PROPERTIES BUILD_RPATH "${LLAMA_LIB_DIR}")
