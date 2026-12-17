// Follows llama.cpp common/json-schema.cpp (common_chat_schema_builder), commit c59af87cb,
// https://github.com/ggml-org/llama.cpp, MIT licence, Copyright (c) 2023-2026 The ggml authors. Keeps the shape and
// the errors of the builder; value constraints (patterns, bounds, enum values) are only checked, not stored.
#include "text/families/gemma/gemma_schema.h"

#include <algorithm>
#include <stdexcept>

namespace am {

namespace {

using Json = nlohmann::ordered_json;
using Kind = GemmaSchema::Kind;

constexpr int kRecursiveLimit = 128; // llama.cpp COMMON_RECURSIVE_LIMIT

[[noreturn]] void fail(const std::string& why) {
    throw std::runtime_error(why);
}

std::vector<std::string> split(const std::string& s, char delim) {
    std::vector<std::string> parts;
    size_t begin = 0;
    for (size_t end; (end = s.find(delim, begin)) != std::string::npos; begin = end + 1)
        parts.push_back(s.substr(begin, end - begin));
    parts.push_back(s.substr(begin));
    return parts;
}

void check_count(const Json& schema, const char* key) {
    if (schema.contains(key)) {
        const Json& v = schema.at(key);
        if (!v.is_number_integer() || v.get<int>() < 0)
            fail("count");
    }
}

void check_bound(const Json& schema, const char* key) {
    if (schema.contains(key) && !schema.at(key).is_number())
        fail("bound");
}

// A format that makes an untyped schema a string schema: date, time, date-time, uuid and uuid1 to uuid5.
bool known_format(const Json& schema) {
    if (!schema.contains("format") || !schema.at("format").is_string())
        return false;
    const std::string& f = schema.at("format").get_ref<const std::string&>();
    return f == "date" || f == "time" || f == "date-time" || f == "uuid" ||
           (f.size() == 5 && f.starts_with("uuid") && f[4] >= '1' && f[4] <= '5');
}

class Builder {
public:
    Builder(const Json& root, GemmaSchemaDoc& doc) : root_(root), doc_(doc) {}

    GemmaSchemaPtr build() {
        GemmaSchemaPtr node = node_of(root_);
        for (auto& [name, target] : refs_)
            doc_.refs[name] = std::move(target);
        for (GemmaSchema* ref : pending_)
            ref->target = doc_.refs.at(ref_names_.at(ref)).get();
        return node;
    }

private:
    GemmaSchemaPtr other() { return std::make_unique<GemmaSchema>(); }

    const Json& resolve(const std::string& ref) {
        const Json* target = &root_;
        const std::vector<std::string> tokens = split(ref.substr(1), '/');
        for (size_t i = 1; i < tokens.size(); ++i) {
            const std::string& sel = tokens[i];
            if (target->is_object() && target->contains(sel)) {
                target = &target->at(sel);
            } else if (target->is_array()) {
                size_t idx;
                try {
                    idx = std::stoull(sel);
                } catch (const std::logic_error&) {
                    idx = target->size();
                }
                if (idx >= target->size())
                    fail("ref");
                target = &target->at(idx);
            } else {
                fail("ref");
            }
        }
        return *target;
    }

    GemmaSchemaPtr ref_of(const Json& value) {
        if (!value.is_string())
            fail("$ref");
        const std::string ref = value.get<std::string>();
        if (!ref.starts_with("#/"))
            fail("$ref");
        if (!refs_.contains(ref)) {
            refs_[ref] = nullptr; // reserved first, so a cycle back to this $ref stops here
            refs_[ref] = node_of(resolve(ref));
        }
        auto node = std::make_unique<GemmaSchema>();
        node->kind = Kind::Ref;
        pending_.push_back(node.get());
        ref_names_[node.get()] = ref;
        return node;
    }

    GemmaSchemaPtr alternatives(const Json& alts, Kind kind) {
        if (!alts.is_array() || alts.empty())
            fail("alternatives");
        auto node = std::make_unique<GemmaSchema>();
        node->kind = kind;
        for (const Json& alt : alts)
            node->children.push_back(node_of(alt));
        return node;
    }

    GemmaSchemaPtr object_of(const Json& schema) {
        auto node = std::make_unique<GemmaSchema>();
        node->kind = Kind::Object;
        std::vector<std::string> required;
        if (schema.contains("required") && schema.at("required").is_array())
            for (const Json& name : schema.at("required"))
                if (name.is_string())
                    required.push_back(name.get<std::string>());
        if (schema.contains("properties")) {
            const Json& properties = schema.at("properties");
            if (!properties.is_object())
                fail("properties");
            for (const auto& [name, prop] : properties.items()) {
                const bool req = std::ranges::find(required, name) != required.end();
                node->properties.push_back({name, node_of(prop), req});
            }
        }
        if (schema.contains("additionalProperties")) {
            const Json& extra = schema.at("additionalProperties");
            if (extra.is_boolean()) {
                node->additional = extra.get<bool>();
            } else if (extra.is_object()) {
                node_of(extra); // validated; its content does not shape the grammar
                node->additional = true;
            } else {
                fail("additionalProperties");
            }
        } else if (!schema.contains("properties")) {
            node->additional = true; // {"type": "object"} on its own accepts any object
        }
        return node;
    }

    GemmaSchemaPtr array_of(const Json& schema) {
        if (schema.contains("items") || schema.contains("prefixItems")) {
            const Json& items = schema.at(schema.contains("items") ? "items" : "prefixItems");
            if (items.is_array()) {
                auto tuple = std::make_unique<GemmaSchema>();
                tuple->kind = Kind::Tuple;
                for (const Json& item : items)
                    tuple->children.push_back(node_of(item));
                return tuple;
            }
            auto node = std::make_unique<GemmaSchema>();
            node->kind = Kind::Array;
            node->items = node_of(items);
            check_count(schema, "minItems");
            check_count(schema, "maxItems");
            return node;
        }
        auto node = std::make_unique<GemmaSchema>();
        node->kind = Kind::Array;
        node->items = other();
        check_count(schema, "minItems");
        check_count(schema, "maxItems");
        return node;
    }

    GemmaSchemaPtr string_of(const Json& schema) {
        if (schema.contains("pattern") && !schema.at("pattern").is_string())
            fail("pattern");
        if (schema.contains("format") && !schema.at("format").is_string())
            fail("format");
        check_count(schema, "minLength");
        check_count(schema, "maxLength");
        return other();
    }

    GemmaSchemaPtr integer_of(const Json& schema) {
        for (const char* key : {"minimum", "maximum"})
            check_bound(schema, key);
        if (!schema.contains("minimum"))
            check_bound(schema, "exclusiveMinimum");
        if (!schema.contains("maximum"))
            check_bound(schema, "exclusiveMaximum");
        return other();
    }

    GemmaSchemaPtr node_of(const Json& schema) {
        struct Guard {
            int& d;
            explicit Guard(int& depth) : d(depth) {
                if (++d > kRecursiveLimit)
                    fail("depth");
            }
            ~Guard() { --d; }
        } guard(depth_);
        return node_impl(schema);
    }

    GemmaSchemaPtr node_impl(const Json& schema) {
        if (schema.is_boolean()) {
            if (schema.get<bool>())
                return other();
            fail("false schema");
        }
        if (!schema.is_object())
            fail("schema");
        if (schema.contains("$ref"))
            return ref_of(schema.at("$ref"));
        if (schema.contains("oneOf") || schema.contains("anyOf"))
            return alternatives(schema.at(schema.contains("oneOf") ? "oneOf" : "anyOf"), Kind::AnyOf);

        Json type;
        if (schema.contains("type"))
            type = schema.at("type");
        if (type.is_array()) {
            if (type.empty())
                fail("type");
            auto node = std::make_unique<GemmaSchema>();
            node->kind = Kind::AnyOf;
            for (const Json& t : type) {
                Json alt = schema;
                alt["type"] = t;
                node->children.push_back(node_of(alt));
            }
            return node;
        }
        if (schema.contains("const"))
            return other();
        if (schema.contains("enum")) {
            const Json& values = schema.at("enum");
            if (!values.is_array() || values.empty())
                fail("enum");
            return other();
        }
        if (!type.is_null() && !type.is_string())
            fail("type");

        const std::string name = type.is_string() ? type.get<std::string>() : "";
        const bool has_properties =
            schema.contains("properties") || (schema.contains("additionalProperties") && schema.at("additionalProperties") != true);
        if (name.empty()) {
            if (has_properties)
                return object_of(schema);
            if (schema.contains("allOf"))
                return alternatives(schema.at("allOf"), Kind::AllOf);
            if (schema.contains("items") || schema.contains("prefixItems"))
                return array_of(schema);
            if (schema.contains("format") && !schema.at("format").is_string())
                fail("format");
            if (schema.contains("pattern") || schema.contains("minLength") || schema.contains("maxLength") ||
                known_format(schema))
                return string_of(schema);
            return other();
        }
        if (name == "object") {
            if (!has_properties && schema.contains("allOf"))
                return alternatives(schema.at("allOf"), Kind::AllOf);
            return object_of(schema);
        }
        if (name == "string") {
            if (schema.contains("allOf"))
                return alternatives(schema.at("allOf"), Kind::AllOf);
            return string_of(schema);
        }
        if (name == "array")
            return array_of(schema);
        if (name == "integer")
            return integer_of(schema);
        if (name == "number" || name == "boolean" || name == "null")
            return other();
        fail("type");
    }

    const Json& root_;
    GemmaSchemaDoc& doc_;
    std::map<std::string, GemmaSchemaPtr> refs_;
    std::vector<GemmaSchema*> pending_;
    std::map<const GemmaSchema*, std::string> ref_names_;
    int depth_ = 0;
};

} // namespace

std::optional<GemmaSchemaDoc> gemma_schema_from_json(const Json& schema) {
    GemmaSchemaDoc doc;
    try {
        doc.root = Builder(schema, doc).build();
    } catch (const std::exception&) {
        return std::nullopt;
    }
    return doc;
}

} // namespace am
