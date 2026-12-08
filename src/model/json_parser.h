#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>

/*
 * Minimal JSON parser sufficient for config.json and safetensors headers.
 * Supports: objects, arrays, strings (with escape sequences incl. \uXXXX),
 * numbers (integer and floating-point), bool, null.
 */

struct JsonNode {
    enum class Tag { Null, Bool, Number, String, Object, Array } tag = Tag::Null;

    bool        bool_val = false;
    double      num_val  = 0.0;
    std::string str_val;
    std::unordered_map<std::string, std::shared_ptr<JsonNode>> obj_val;
    std::vector<std::shared_ptr<JsonNode>>                     arr_val;

    /* Parse a complete JSON value from a string.  Returns nullptr on error. */
    static std::shared_ptr<JsonNode> parse(const char*  json,
                                            size_t       len,
                                            std::string& out_error);

    static std::shared_ptr<JsonNode> parse(const std::string& s,
                                            std::string&       out_error);

    bool is_null()   const { return tag == Tag::Null;   }
    bool is_bool()   const { return tag == Tag::Bool;   }
    bool is_number() const { return tag == Tag::Number; }
    bool is_string() const { return tag == Tag::String; }
    bool is_object() const { return tag == Tag::Object; }
    bool is_array()  const { return tag == Tag::Array;  }

    bool               get_bool()   const { return bool_val; }
    double             get_number() const { return num_val;  }
    int64_t            get_int()    const { return static_cast<int64_t>(num_val); }
    const std::string& get_string() const { return str_val;  }

    /* Object field lookup; returns nullptr if not an object or key absent. */
    const JsonNode* get(const std::string& key) const;

    /* Array element access; returns nullptr if out of range or not an array. */
    const JsonNode* at(size_t i) const;
    size_t          size()       const;
};
