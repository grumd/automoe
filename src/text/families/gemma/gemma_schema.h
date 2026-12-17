#pragma once

// The part of llama.cpp's tool parameter schema model (common/json-schema.cpp) that the Gemma 4 argument grammar
// looks at: the shape of a schema, not its value constraints.
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

namespace am {

struct GemmaSchema;
using GemmaSchemaPtr = std::unique_ptr<GemmaSchema>;

struct GemmaSchemaProperty {
    std::string name;
    GemmaSchemaPtr schema;
    bool required = false;
};

struct GemmaSchema {
    enum class Kind { Other, Ref, AnyOf, AllOf, Array, Tuple, Object };
    Kind kind = Kind::Other;
    const GemmaSchema* target = nullptr;   // Ref: the schema it points at
    std::vector<GemmaSchemaPtr> children;  // AnyOf, AllOf alternatives and Tuple items
    GemmaSchemaPtr items;                  // Array: the item schema, Other when "items" is absent
    std::vector<GemmaSchemaProperty> properties; // Object, in schema order
    bool additional = false;               // Object: undeclared properties are allowed
};

struct GemmaSchemaDoc {
    GemmaSchemaPtr root;
    std::map<std::string, GemmaSchemaPtr> refs;
};

// nullopt where llama.cpp's common_chat_schema_from_json throws: a schema outside its supported subset.
std::optional<GemmaSchemaDoc> gemma_schema_from_json(const nlohmann::ordered_json& schema);

} // namespace am
