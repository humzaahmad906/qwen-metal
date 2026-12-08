#include "model_descriptor.h"
#include "json_parser.h"
#include <fstream>
#include <sstream>
#include <cerrno>
#include <cstring>

namespace {

/* Helper: read int from JsonNode field, return default_val if absent/wrong type. */
static int jint(const JsonNode* n, int default_val = 0) {
    if (!n || !n->is_number()) { return default_val; }
    return static_cast<int>(n->get_int());
}

static int64_t jint64(const JsonNode* n, int64_t default_val = 0) {
    if (!n || !n->is_number()) { return default_val; }
    return n->get_int();
}

static double jdouble(const JsonNode* n, double default_val = 0.0) {
    if (!n || !n->is_number()) { return default_val; }
    return n->get_number();
}

static bool jbool(const JsonNode* n, bool default_val = false) {
    if (!n || !n->is_bool()) { return default_val; }
    return n->get_bool();
}

static std::string jstr(const JsonNode* n, const std::string& default_val = "") {
    if (!n || !n->is_string()) { return default_val; }
    return n->get_string();
}

static RopeParameters parse_rope(const JsonNode* rope) {
    RopeParameters rp;
    if (!rope || !rope->is_object()) { return rp; }
    rp.rope_type           = jstr(rope->get("rope_type"),           "default");
    rp.rope_theta          = jdouble(rope->get("rope_theta"),       10000000.0);
    rp.partial_rotary_factor = jdouble(rope->get("partial_rotary_factor"), 1.0);
    rp.mrope_interleaved   = jbool(rope->get("mrope_interleaved"),  false);
    const JsonNode* ms = rope->get("mrope_section");
    if (ms && ms->is_array()) {
        for (size_t i = 0; i < ms->size(); ++i) {
            rp.mrope_section.push_back(ms->at(i)->get_int());
        }
    }
    return rp;
}

static TextConfig parse_text_config(const JsonNode* tc) {
    TextConfig t;
    if (!tc || !tc->is_object()) { return t; }
    t.num_hidden_layers       = jint(tc->get("num_hidden_layers"));
    t.hidden_size             = jint(tc->get("hidden_size"));
    t.intermediate_size       = jint(tc->get("intermediate_size"));
    t.vocab_size              = jint(tc->get("vocab_size"));
    t.num_attention_heads     = jint(tc->get("num_attention_heads"));
    t.num_key_value_heads     = jint(tc->get("num_key_value_heads"));
    t.head_dim                = jint(tc->get("head_dim"));
    t.full_attention_interval = jint(tc->get("full_attention_interval"), 4);
    t.rms_norm_eps            = jdouble(tc->get("rms_norm_eps"), 1e-6);
    t.attention_bias          = jbool(tc->get("attention_bias"), false);
    t.attn_output_gate        = jbool(tc->get("attn_output_gate"), false);
    t.tie_word_embeddings     = jbool(tc->get("tie_word_embeddings"), false);
    t.max_position_embeddings = jint(tc->get("max_position_embeddings"));
    t.eos_token_id            = jint64(tc->get("eos_token_id"));
    t.linear_conv_kernel_dim  = jint(tc->get("linear_conv_kernel_dim"), 4);
    t.linear_key_head_dim     = jint(tc->get("linear_key_head_dim"), 128);
    t.linear_num_key_heads    = jint(tc->get("linear_num_key_heads"));
    t.linear_num_value_heads  = jint(tc->get("linear_num_value_heads"));
    t.linear_value_head_dim   = jint(tc->get("linear_value_head_dim"), 128);
    t.mamba_ssm_dtype         = jstr(tc->get("mamba_ssm_dtype"));
    t.dtype                   = jstr(tc->get("dtype"));
    t.hidden_act              = jstr(tc->get("hidden_act"));
    const JsonNode* lt = tc->get("layer_types");
    if (lt && lt->is_array()) {
        for (size_t i = 0; i < lt->size(); ++i) {
            t.layer_types.push_back(jstr(lt->at(i)));
        }
    }
    t.rope_parameters = parse_rope(tc->get("rope_parameters"));
    return t;
}

static VisionConfig parse_vision_config(const JsonNode* vc) {
    VisionConfig v;
    if (!vc || !vc->is_object()) { return v; }
    v.hidden_size             = jint(vc->get("hidden_size"));
    v.depth                   = jint(vc->get("depth"));
    v.num_heads               = jint(vc->get("num_heads"));
    v.intermediate_size       = jint(vc->get("intermediate_size"));
    v.num_position_embeddings = jint(vc->get("num_position_embeddings"));
    v.out_hidden_size         = jint(vc->get("out_hidden_size"));
    v.patch_size              = jint(vc->get("patch_size"), 16);
    v.in_channels             = jint(vc->get("in_channels"), 3);
    v.spatial_merge_size      = jint(vc->get("spatial_merge_size"), 2);
    v.temporal_patch_size     = jint(vc->get("temporal_patch_size"), 2);
    v.initializer_range       = jdouble(vc->get("initializer_range"), 0.02);
    v.hidden_act              = jstr(vc->get("hidden_act"));
    v.model_type              = jstr(vc->get("model_type"));
    return v;
}

} /* anonymous namespace */

std::unique_ptr<ModelDescriptor> ModelDescriptor::from_json(const std::string& json_str,
                                                             std::string&       out_error) {
    auto root = JsonNode::parse(json_str, out_error);
    if (!root || !root->is_object()) {
        out_error = "config.json is not a JSON object: " + out_error;
        return nullptr;
    }

    auto desc = std::make_unique<ModelDescriptor>();
    desc->model_type         = jstr(root->get("model_type"));
    desc->tie_word_embeddings= jbool(root->get("tie_word_embeddings"), false);
    desc->image_token_id     = jint64(root->get("image_token_id"));
    desc->video_token_id     = jint64(root->get("video_token_id"));
    desc->vision_start_token_id = jint64(root->get("vision_start_token_id"));
    desc->vision_end_token_id   = jint64(root->get("vision_end_token_id"));
    desc->text   = parse_text_config (root->get("text_config"));
    desc->vision = parse_vision_config(root->get("vision_config"));
    return desc;
}

std::unique_ptr<ModelDescriptor> ModelDescriptor::from_file(const std::string& path,
                                                              std::string&       out_error) {
    std::ifstream f(path);
    if (!f) {
        out_error = "Cannot open '" + path + "': " + strerror(errno);
        return nullptr;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    if (f.bad()) {
        out_error = "Error reading '" + path + "'";
        return nullptr;
    }
    return from_json(ss.str(), out_error);
}
