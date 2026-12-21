#include "gemma4_unified_config.hpp"

#include "models/models_registry.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace infinilm::models::gemma4_unified {
namespace {

size_t positive_size(const nlohmann::json &object, const char *key) {
    const auto &value = object.at(key);
    if (!value.is_number_integer()
        || (!value.is_number_unsigned() && value.get<int64_t>() <= 0)) {
        throw std::invalid_argument(std::string("Gemma 4 Unified requires positive integer ") + key);
    }
    const auto size = value.get<uint64_t>();
    if (size == 0 || size > std::numeric_limits<size_t>::max()) {
        throw std::invalid_argument(std::string("Gemma 4 Unified dimension is out of range: ") + key);
    }
    return static_cast<size_t>(size);
}

size_t checked_product(size_t first, size_t second) {
    if (second && first > std::numeric_limits<size_t>::max() / second) {
        throw std::length_error("Gemma 4 Unified tensor dimension overflow");
    }
    return first * second;
}

AttentionGeometry attention_geometry(const nlohmann::json &text, bool sliding, size_t query_heads) {
    const bool shared = !sliding && text.value("attention_k_eq_v", false);
    const auto heads = positive_size(text, shared ? "num_global_key_value_heads" : "num_key_value_heads");
    const auto dim = positive_size(text, sliding ? "head_dim" : "global_head_dim");
    const auto &rope = text.at("rope_parameters").at(sliding ? "sliding_attention" : "full_attention");
    const auto type = rope.at("rope_type").get<std::string>();
    const auto theta = rope.at("rope_theta").get<double>();
    const auto factor = rope.value("partial_rotary_factor", 1.0);
    if (query_heads % heads != 0 || dim % 2 != 0
        || type != (sliding ? "default" : "proportional")
        || !std::isfinite(theta) || theta <= 0 || !std::isfinite(factor) || factor <= 0 || factor > 1) {
        throw std::invalid_argument("Gemma 4 Unified has invalid attention or RoPE geometry");
    }
    // Transformers proportional RoPE rotates complete pairs and leaves the
    // remaining dimensions unchanged.
    const auto rotary_pairs = factor == 1.0 ? dim / 2 : static_cast<size_t>(factor * (dim / 2));
    if (rotary_pairs == 0) {
        throw std::invalid_argument("Gemma 4 Unified RoPE requires at least one rotary pair");
    }
    (void)checked_product(query_heads, dim);
    (void)checked_product(heads, dim);
    return {heads, dim, rotary_pairs * 2, theta, shared};
}

std::shared_ptr<config::ModelConfig> validate_config(std::shared_ptr<config::ModelConfig> config) {
    (void)Gemma4UnifiedConfig(config->get_config_json());
    const auto dtype = config->get_dtype();
    if (dtype != runtime::DataType::kBFloat16 && dtype != runtime::DataType::kFloat16
        && dtype != runtime::DataType::kFloat32) {
        throw std::invalid_argument("Gemma 4 Unified requires a floating model dtype");
    }
    return config;
}

[[maybe_unused]] const bool registered_config = [] {
    register_model_config("gemma4_unified", validate_config);
    return true;
}();

} // namespace

Gemma4UnifiedConfig::Gemma4UnifiedConfig(const nlohmann::json &config) {
    if (config.at("model_type") != "gemma4_unified") {
        throw std::invalid_argument("Expected model_type=gemma4_unified");
    }
    const auto &text = config.at("text_config");
    if (text.value("enable_moe_block", false) || text.value("use_double_wide_mlp", false)
        || text.value("hidden_size_per_layer_input", 0) != 0 || text.value("num_kv_shared_layers", 0) != 0
        || text.value("attention_bias", false)) {
        throw std::invalid_argument("Gemma 4 Unified configuration is outside the dense 12B checkpoint layout");
    }
    hidden_size = positive_size(text, "hidden_size");
    intermediate_size = positive_size(text, "intermediate_size");
    vocab_size = positive_size(text, "vocab_size");
    query_heads = positive_size(text, "num_attention_heads");
    max_positions = positive_size(text, "max_position_embeddings");
    sliding_window = positive_size(text, "sliding_window");
    tied_embeddings = config.value("tie_word_embeddings", text.value("tie_word_embeddings", true));
    const auto epsilon = text.at("rms_norm_eps").get<double>();
    if (!std::isfinite(epsilon) || epsilon <= 0 || sliding_window > max_positions) {
        throw std::invalid_argument("Gemma 4 Unified has invalid RMSNorm or sliding window configuration");
    }
    const auto &layers = text.at("layer_types");
    if (!layers.is_array() || layers.size() != positive_size(text, "num_hidden_layers")) {
        throw std::invalid_argument("Gemma 4 Unified layer_types must describe every decoder layer");
    }
    sliding_layers.reserve(layers.size());
    for (const auto &layer : layers) {
        if (layer != "sliding_attention" && layer != "full_attention") {
            throw std::invalid_argument("Gemma 4 Unified has an unsupported decoder layer type");
        }
        sliding_layers.push_back(layer == "sliding_attention");
    }
    sliding_ = attention_geometry(text, true, query_heads);
    global_ = attention_geometry(text, false, query_heads);

    const auto &vision = config.at("vision_config");
    const auto patch = positive_size(vision, "model_patch_size");
    vision_patch_dim_ = checked_product(3, checked_product(patch, patch));
    vision_embed_dim_ = positive_size(vision, "mm_embed_dim");
    vision_projection_input_ = positive_size(vision, "output_proj_dims");
    vision_positions_ = positive_size(vision, "mm_posemb_size");
    audio_projection_input_ = positive_size(config.at("audio_config"), "output_proj_dims");
}

const AttentionGeometry &Gemma4UnifiedConfig::attention(size_t layer) const {
    return uses_sliding_window(layer) ? sliding_ : global_;
}

bool Gemma4UnifiedConfig::uses_sliding_window(size_t layer) const {
    return sliding_layers.at(layer);
}

std::map<std::string, std::vector<size_t>> Gemma4UnifiedConfig::checkpoint_shapes() const {
    const std::string text = "model.language_model.";
    std::map<std::string, std::vector<size_t>> shapes{
        {text + "embed_tokens.weight", {vocab_size, hidden_size}},
        {text + "norm.weight", {hidden_size}},
        {"model.embed_audio.embedding_projection.weight", {hidden_size, audio_projection_input_}},
        {"model.embed_vision.embedding_projection.weight", {hidden_size, vision_projection_input_}},
        {"model.vision_embedder.patch_dense.weight", {vision_embed_dim_, vision_patch_dim_}},
        {"model.vision_embedder.patch_dense.bias", {vision_embed_dim_}},
        {"model.vision_embedder.pos_embedding", {vision_positions_, 2, vision_embed_dim_}},
    };
    if (!tied_embeddings) {
        shapes.emplace("lm_head.weight", std::vector<size_t>{vocab_size, hidden_size});
    }
    for (const char *suffix : {"weight", "bias"}) {
        shapes[std::string("model.vision_embedder.patch_ln1.") + suffix] = {vision_patch_dim_};
        shapes[std::string("model.vision_embedder.patch_ln2.") + suffix] = {vision_embed_dim_};
        shapes[std::string("model.vision_embedder.pos_norm.") + suffix] = {vision_embed_dim_};
    }
    for (size_t i = 0; i < sliding_layers.size(); ++i) {
        const std::string layer = text + "layers." + std::to_string(i) + ".";
        const auto &geometry = attention(i);
        const auto q_size = checked_product(query_heads, geometry.head_dim);
        const auto kv_size = checked_product(geometry.kv_heads, geometry.head_dim);
        shapes[layer + "self_attn.q_proj.weight"] = {q_size, hidden_size};
        shapes[layer + "self_attn.k_proj.weight"] = {kv_size, hidden_size};
        if (!geometry.shared_key_value_projection) {
            shapes[layer + "self_attn.v_proj.weight"] = {kv_size, hidden_size};
        }
        shapes[layer + "self_attn.o_proj.weight"] = {hidden_size, q_size};
        shapes[layer + "self_attn.q_norm.weight"] = {geometry.head_dim};
        shapes[layer + "self_attn.k_norm.weight"] = {geometry.head_dim};
        for (const char *norm : {"input_layernorm", "post_attention_layernorm",
                                 "pre_feedforward_layernorm", "post_feedforward_layernorm"}) {
            shapes[layer + norm + ".weight"] = {hidden_size};
        }
        shapes[layer + "mlp.gate_proj.weight"] = {intermediate_size, hidden_size};
        shapes[layer + "mlp.up_proj.weight"] = {intermediate_size, hidden_size};
        shapes[layer + "mlp.down_proj.weight"] = {hidden_size, intermediate_size};
        shapes[layer + "layer_scalar"] = {1};
    }
    return shapes;
}

} // namespace infinilm::models::gemma4_unified
