# Modules are added bottom-up with automoe_module() as their tasks land (see AGENTS.md layering).

add_executable(automoe app/main.cpp)
automoe_warnings(automoe)
target_compile_definitions(automoe PRIVATE AUTOMOE_VERSION="${PROJECT_VERSION}")
