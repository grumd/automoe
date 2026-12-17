# Unmodified upstream ggml at the pinned llama.cpp commit, linked only into oracle tests.
# A local checkout can come from AUTOMOE_TEST_LLAMA_CPP (used when FETCHCONTENT_SOURCE_DIR_LLAMA_CPP is not
# set); otherwise FetchContent clones the pinned commit.

set(AUTOMOE_LLAMA_CPP_COMMIT c59af87cb91392d754ec61674829e3cd2644682c)

if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_LLAMA_CPP AND DEFINED ENV{AUTOMOE_TEST_LLAMA_CPP})
  set(FETCHCONTENT_SOURCE_DIR_LLAMA_CPP "$ENV{AUTOMOE_TEST_LLAMA_CPP}")
endif()

include(FetchContent)

function(automoe_fetch_ggml)
  FetchContent_Declare(llama_cpp
    GIT_REPOSITORY https://github.com/ggml-org/llama.cpp
    GIT_TAG ${AUTOMOE_LLAMA_CPP_COMMIT}
    SOURCE_SUBDIR ggml
    EXCLUDE_FROM_ALL)

  # ggml's options, as normal variables scoped to this function: only the CUDA backend, no CPU backend,
  # no NCCL, no tests or examples. Flash attention (F16 K/V instances only) is the paged attention's oracle.
  set(BUILD_SHARED_LIBS OFF)
  set(GGML_CUDA ON)
  set(GGML_CPU OFF)
  set(GGML_CUDA_FA ON)
  set(GGML_CUDA_FA_ALL_QUANTS OFF)
  set(GGML_CUDA_NCCL OFF)
  set(GGML_CUDA_GRAPHS ON)
  set(GGML_NATIVE OFF)
  set(GGML_CCACHE OFF) # the presets already set the compiler launchers
  set(GGML_BLAS OFF)
  set(GGML_OPENMP OFF)
  set(GGML_BUILD_TESTS OFF)
  set(GGML_BUILD_EXAMPLES OFF)
  FetchContent_MakeAvailable(llama_cpp)

  execute_process(COMMAND git -C ${llama_cpp_SOURCE_DIR} rev-parse HEAD
    OUTPUT_VARIABLE head OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0 OR NOT head STREQUAL AUTOMOE_LLAMA_CPP_COMMIT)
    message(FATAL_ERROR "the ggml oracle needs llama.cpp at ${AUTOMOE_LLAMA_CPP_COMMIT}, but ${llama_cpp_SOURCE_DIR} is at '${head}'")
  endif()
  execute_process(COMMAND git -C ${llama_cpp_SOURCE_DIR} diff --quiet HEAD -- ggml RESULT_VARIABLE dirty)
  if(NOT dirty EQUAL 0)
    message(FATAL_ERROR "the ggml oracle must be unmodified, but ${llama_cpp_SOURCE_DIR}/ggml has local changes")
  endif()

  # Consumers see ggml's headers as system headers, so its warnings don't fail our build.
  set_target_properties(ggml ggml-base PROPERTIES SYSTEM TRUE)
  # ggml's own sources build with ggml's flags; silence their warnings so our build log stays warning-free.
  foreach(t ggml ggml-base ggml-cuda)
    target_compile_options(${t} PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:-w> $<$<COMPILE_LANGUAGE:CUDA>:-w -Xcompiler=-w>)
  endforeach()
endfunction()

automoe_fetch_ggml()
