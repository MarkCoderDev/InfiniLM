#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace infinilm::models::gemma4_unified {

struct AttentionGeometry {
    size_t kv_heads;
    size_t head_dim;
    size_t rotary_dim;
    double rope_theta;
    bool shared_key_value_projection;
};

class Gemma4UnifiedConfig {
public:
    explicit Gemma4UnifiedConfig(const nlohmann::json &config);

    const AttentionGeometry &attention(size_t layer) const;
    bool uses_sliding_window(size_t layer) const;
    std::map<std::string, std::vector<size_t>> checkpoint_shapes() const;

    size_t hidden_size;
    size_t intermediate_size;
    size_t vocab_size;
    size_t query_heads;
    size_t max_positions;
    size_t sliding_window;
    std::vector<bool> sliding_layers;
    bool tied_embeddings;

private:
    AttentionGeometry sliding_;
    AttentionGeometry global_;
    size_t vision_embed_dim_;
    size_t vision_patch_dim_;
    size_t vision_positions_;
    size_t vision_projection_input_;
    size_t audio_projection_input_;
};

} // namespace infinilm::models::gemma4_unified
