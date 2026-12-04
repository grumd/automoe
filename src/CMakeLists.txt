# Modules are added bottom-up with automoe_module() as their tasks land (see AGENTS.md layering).

automoe_module(base SOURCES base/cpu.cpp base/log.cpp)
automoe_module(gguf SOURCES gguf/gguf.cpp gguf/quant.cpp DEPS base)
automoe_module(gpu SOURCES gpu/device.cpp gpu/doorbell.cpp gpu/memory.cpp gpu/stream.cpp DEPS base CUDA)

add_executable(automoe app/main.cpp)
automoe_warnings(automoe)
target_compile_definitions(automoe PRIVATE AUTOMOE_VERSION="${PROJECT_VERSION}")
target_link_libraries(automoe PRIVATE automoe_base)
