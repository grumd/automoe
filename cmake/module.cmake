# Module layering (AGENTS.md): a module may link only modules earlier in this list.
# kernels_arch holds the model-architecture kernels. It sits after runtime so generic layers cannot link it, while
# families (model_qwen4) can. model is the family-neutral model API; model_qwen4 is a family. engine still links the
# family because spec_controller includes the Qwen4 drafters (v2 migration step 4 removes that); then families move
# below app only.
set(AUTOMOE_LAYERS base gguf gpu kernels runtime kernels_arch model model_qwen4 engine text server app)

# automoe_module(<name> SOURCES ... [DEPS ...] [CUDA])
function(automoe_module name)
  cmake_parse_arguments(M "CUDA" "" "SOURCES;DEPS" ${ARGN})
  list(FIND AUTOMOE_LAYERS ${name} self_idx)
  if(self_idx EQUAL -1)
    message(FATAL_ERROR "module '${name}' is not in AUTOMOE_LAYERS (cmake/module.cmake)")
  endif()
  foreach(dep IN LISTS M_DEPS)
    list(FIND AUTOMOE_LAYERS ${dep} dep_idx)
    if(dep_idx EQUAL -1 OR NOT dep_idx LESS self_idx)
      message(FATAL_ERROR "module '${name}' may not depend on '${dep}': dependencies must point down the layer list")
    endif()
  endforeach()
  if((name STREQUAL "base" OR name STREQUAL "gguf") AND M_CUDA)
    message(FATAL_ERROR "modules base and gguf must not use CUDA")
  endif()

  add_library(automoe_${name} STATIC ${M_SOURCES})
  add_library(automoe::${name} ALIAS automoe_${name})
  target_include_directories(automoe_${name} PUBLIC ${PROJECT_SOURCE_DIR}/src)
  automoe_warnings(automoe_${name})
  foreach(dep IN LISTS M_DEPS)
    target_link_libraries(automoe_${name} PUBLIC automoe_${dep})
  endforeach()
  if(M_CUDA)
    set_target_properties(automoe_${name} PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
    target_link_libraries(automoe_${name} PUBLIC CUDA::cudart CUDA::cuda_driver)
  endif()
endfunction()
