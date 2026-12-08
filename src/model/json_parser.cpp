#include "json_parser.h"
#include <cstring>
#include <cstdint>

/* ------------------------------------------------------------------ */
/*  Recursive-descent parser                                            */
/* ------------------------------------------------------------------ */

namespace {

struct Parser {
    const char* s;
    size_t      pos;
    size_t      len;

    char peek() const { return (pos < len) ? s[pos] : '\0'; }
    char consume()    { return (pos < len) ? s[pos++] : '\0'; }

    void skip_ws() {
        while (pos < len) {
            char c = s[pos];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { ++pos; }
            else { break; }
        }
    }

    bool match(char c) {
        skip_ws();
        if (pos < len && s[pos] == c) { ++pos; return true; }
        return false;
    }

    /* ---- UTF-8 encoding from a Unicode code point ---- */
    static void encode_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80U) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800U) {
            out += static_cast<char>(0xC0U | (cp >> 6));
            out += static_cast<char>(0x80U | (cp & 0x3FU));
        } else if (cp < 0x10000U) {
            out += static_cast<char>(0xE0U | (cp >> 12));
            out += static_cast<char>(0x80U | ((cp >> 6) & 0x3FU));
            out += static_cast<char>(0x80U | (cp & 0x3FU));
        } else {
            out += static_cast<char>(0xF0U | (cp >> 18));
            out += static_cast<char>(0x80U | ((cp >> 12) & 0x3FU));
            out += static_cast<char>(0x80U | ((cp >> 6)  & 0x3FU));
            out += static_cast<char>(0x80U | (cp & 0x3FU));
        }
    }

    static uint32_t hex4(const char* p) {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = p[i];
            uint32_t d = 0;
            if (c >= '0' && c <= '9')      { d = static_cast<uint32_t>(c - '0'); }
            else if (c >= 'a' && c <= 'f') { d = static_cast<uint32_t>(c - 'a' + 10); }
            else if (c >= 'A' && c <= 'F') { d = static_cast<uint32_t>(c - 'A' + 10); }
            v = (v << 4) | d;
        }
        return v;
    }

    /* Declarations (defined below after the struct). */
    std::string parse_string_body(std::string& err);
    std::shared_ptr<JsonNode> parse_value(std::string& err);
    std::shared_ptr<JsonNode> parse_object(std::string& err);
    std::shared_ptr<JsonNode> parse_array(std::string& err);
    std::shared_ptr<JsonNode> parse_number_node(std::string& err);
};

/* ---- Parse a JSON string (cursor is after the opening '"') ---- */
std::string Parser::parse_string_body(std::string& err) {
    std::string result;
    while (pos < len) {
        char c = s[pos++];
        if (c == '"') { return result; }
        if (c != '\\') { result += c; continue; }
        if (pos >= len) { err = "Unexpected end in escape"; return {}; }
        char esc = s[pos++];
        switch (esc) {
            case '"':  result += '"';  break;
            case '\\': result += '\\'; break;
            case '/':  result += '/';  break;
            case 'b':  result += '\b'; break;
            case 'f':  result += '\f'; break;
            case 'n':  result += '\n'; break;
            case 'r':  result += '\r'; break;
            case 't':  result += '\t'; break;
            case 'u': {
                if (pos + 4 > len) { err = "Bad \\u escape"; return {}; }
                uint32_t cp = hex4(s + pos);
                pos += 4;
                /* Handle UTF-16 surrogate pair. */
                if (cp >= 0xD800U && cp <= 0xDBFFU) {
                    if (pos + 6 > len || s[pos] != '\\' || s[pos+1] != 'u') {
                        err = "Missing low surrogate";
                        return {};
                    }
                    pos += 2;
                    uint32_t lo = hex4(s + pos);
                    pos += 4;
                    cp = 0x10000U + ((cp - 0xD800U) << 10) + (lo - 0xDC00U);
                }
                encode_utf8(result, cp);
                break;
            }
            default:
                result += esc;
                break;
        }
    }
    err = "Unterminated string";
    return {};
}

/* ---- Parse a JSON object (cursor is after '{') ---- */
std::shared_ptr<JsonNode> Parser::parse_object(std::string& err) {
    auto node = std::make_shared<JsonNode>();
    node->tag = JsonNode::Tag::Object;
    skip_ws();
    if (pos < len && s[pos] == '}') { ++pos; return node; }
    while (true) {
        skip_ws();
        if (pos >= len || s[pos] != '"') {
            err = "Expected '\"' for object key";
            return nullptr;
        }
        ++pos;
        std::string key = parse_string_body(err);
        if (!err.empty()) { return nullptr; }
        if (!match(':')) { err = "Expected ':' after object key"; return nullptr; }
        auto val = parse_value(err);
        if (!val) { return nullptr; }
        node->obj_val[key] = std::move(val);
        skip_ws();
        if (pos < len && s[pos] == ',') { ++pos; continue; }
        if (pos < len && s[pos] == '}') { ++pos; return node; }
        err = "Expected ',' or '}' in object";
        return nullptr;
    }
}

/* ---- Parse a JSON array (cursor is after '[') ---- */
std::shared_ptr<JsonNode> Parser::parse_array(std::string& err) {
    auto node = std::make_shared<JsonNode>();
    node->tag = JsonNode::Tag::Array;
    skip_ws();
    if (pos < len && s[pos] == ']') { ++pos; return node; }
    while (true) {
        auto val = parse_value(err);
        if (!val) { return nullptr; }
        node->arr_val.push_back(std::move(val));
        skip_ws();
        if (pos < len && s[pos] == ',') { ++pos; continue; }
        if (pos < len && s[pos] == ']') { ++pos; return node; }
        err = "Expected ',' or ']' in array";
        return nullptr;
    }
}

/* ---- Parse a JSON number (first char already consumed) ---- */
std::shared_ptr<JsonNode> Parser::parse_number_node(std::string& err) {
    size_t start = pos - 1;
    while (pos < len) {
        char c = s[pos];
        if ((c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' ||
            c == '+' || c == '-') {
            ++pos;
        } else {
            break;
        }
    }
    std::string token(s + start, pos - start);
    char*  endptr = nullptr;
    double v      = std::strtod(token.c_str(), &endptr);
    if (endptr == token.c_str()) {
        err = "Invalid number: " + token;
        return nullptr;
    }
    auto node     = std::make_shared<JsonNode>();
    node->tag     = JsonNode::Tag::Number;
    node->num_val = v;
    return node;
}

/* ---- Parse any JSON value ---- */
std::shared_ptr<JsonNode> Parser::parse_value(std::string& err) {
    skip_ws();
    if (pos >= len) { err = "Unexpected end of input"; return nullptr; }
    char c = s[pos++];
    switch (c) {
        case '"': {
            std::string sv = parse_string_body(err);
            if (!err.empty()) { return nullptr; }
            auto n     = std::make_shared<JsonNode>();
            n->tag     = JsonNode::Tag::String;
            n->str_val = std::move(sv);
            return n;
        }
        case '{': return parse_object(err);
        case '[': return parse_array(err);
        case 't':
            if (pos + 3 <= len && strncmp(s + pos, "rue", 3) == 0) {
                pos += 3;
                auto n      = std::make_shared<JsonNode>();
                n->tag      = JsonNode::Tag::Bool;
                n->bool_val = true;
                return n;
            }
            err = "Invalid token starting with 't'";
            return nullptr;
        case 'f':
            if (pos + 4 <= len && strncmp(s + pos, "alse", 4) == 0) {
                pos += 4;
                auto n      = std::make_shared<JsonNode>();
                n->tag      = JsonNode::Tag::Bool;
                n->bool_val = false;
                return n;
            }
            err = "Invalid token starting with 'f'";
            return nullptr;
        case 'n':
            if (pos + 3 <= len && strncmp(s + pos, "ull", 3) == 0) {
                pos += 3;
                auto n = std::make_shared<JsonNode>();
                n->tag = JsonNode::Tag::Null;
                return n;
            }
            err = "Invalid token starting with 'n'";
            return nullptr;
        default:
            if ((c >= '0' && c <= '9') || c == '-') {
                return parse_number_node(err);
            }
            err = std::string("Unexpected character: ") + c;
            return nullptr;
    }
}

} /* anonymous namespace */

/* ------------------------------------------------------------------ */
/*  Public API                                                          */
/* ------------------------------------------------------------------ */

std::shared_ptr<JsonNode> JsonNode::parse(const char*  json,
                                           size_t       len,
                                           std::string& out_error) {
    Parser p{json, 0, len};
    auto node = p.parse_value(out_error);
    if (!node) { return nullptr; }
    p.skip_ws();
    if (p.pos != p.len) {
        out_error = "Trailing characters after JSON value";
        return nullptr;
    }
    return node;
}

std::shared_ptr<JsonNode> JsonNode::parse(const std::string& s,
                                           std::string&       out_error) {
    return parse(s.data(), s.size(), out_error);
}

const JsonNode* JsonNode::get(const std::string& key) const {
    if (tag != Tag::Object) { return nullptr; }
    auto it = obj_val.find(key);
    if (it == obj_val.end()) { return nullptr; }
    return it->second.get();
}

const JsonNode* JsonNode::at(size_t i) const {
    if (tag != Tag::Array) { return nullptr; }
    if (i >= arr_val.size()) { return nullptr; }
    return arr_val[i].get();
}

size_t JsonNode::size() const {
    if (tag == Tag::Array)  { return arr_val.size(); }
    if (tag == Tag::Object) { return obj_val.size(); }
    return 0;
}
