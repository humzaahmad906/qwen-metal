#pragma once
#include <string>
#include <vector>
#include <cstdint>
#include <memory>

struct RopeParameters {
    std::string              rope_type;
    double                   rope_theta           = 10000000.0;
    double                   partial_rotary_factor = 1.0;
    bool                     mrope_interleaved    = false;
    std::vector<int64_t>     mrope_section;
};

struct TextConfig {
    int     num_hidden_layers       = 0;
    int     hidden_size             = 0;
    int     intermediate_size       = 0;
    int     vocab_size              = 0;
    int     num_attention_heads     = 0;
    int     num_key_value_heads     = 0;
    int     head_dim                = 0;
    int     full_attention_interval = 4;
    double  rms_norm_eps            = 1e-6;
    bool    attention_bias          = false;
    bool    attn_output_gate        = false;
    bool    tie_word_embeddings     = false;
    int     max_position_embeddings = 0;
    int64_t eos_token_id            = 0;

    /* Linear attention parameters */
    int linear_conv_kernel_dim   = 4;
    int linear_key_head_dim      = 128;
    int linear_num_key_heads     = 0;
    int linear_num_value_heads   = 0;
    int linear_value_head_dim    = 128;

    /* Layer type list: "linear_attention" or "full_attention" */
    std::vector<std::string> layer_types;

    std::string mamba_ssm_dtype;
    std::string dtype;
    std::string hidden_act;

    RopeParameters rope_parameters;
};

struct VisionConfig {
    int    hidden_size             = 0;
    int    depth                   = 0;
    int    num_heads               = 0;
    int    intermediate_size       = 0;
    int    num_position_embeddings = 0;
    int    out_hidden_size         = 0;
    int    patch_size              = 16;
    int    in_channels             = 3;
    int    spatial_merge_size      = 2;
    int    temporal_patch_size     = 2;
    double initializer_range       = 0.02;
    std::string hidden_act;
    std::string model_type;
};

struct ModelDescriptor {
    std::string  model_type;
    bool         tie_word_embeddings = false;
    int64_t      image_token_id      = 0;
    int64_t      video_token_id      = 0;
    int64_t      vision_start_token_id = 0;
    int64_t      vision_end_token_id   = 0;
    TextConfig   text;
    VisionConfig vision;

    /*
     * Parse a ModelDescriptor from the contents of config.json.
     * Returns nullptr and sets out_error on failure.
     */
    static std::unique_ptr<ModelDescriptor> from_json(const std::string& json_str,
                                                        std::string&       out_error);

    static std::unique_ptr<ModelDescriptor> from_file(const std::string& path,
                                                       std::string&       out_error);
};
