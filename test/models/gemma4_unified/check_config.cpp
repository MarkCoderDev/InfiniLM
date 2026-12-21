#include "config/config_factory.hpp"
#include "models/gemma4_unified/gemma4_unified_config.hpp"

#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {

void require_rejection(const nlohmann::json &config, const char *message) {
    try {
        infinilm::config::ConfigFactory::createConfig(config.dump());
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error(message);
}

} // namespace

int main(int argc, const char **argv) {
    if (argc != 2) {
        throw std::invalid_argument("Usage: check_config <config.json>");
    }
    std::ifstream file(argv[1]);
    nlohmann::json config;
    file >> config;
    const auto base = infinilm::config::ConfigFactory::createConfig(config.dump());
    const infinilm::models::gemma4_unified::Gemma4UnifiedConfig geometry(base->get_config_json());

    auto invalid = config;
    invalid["text_config"]["layer_types"].erase(0);
    require_rejection(invalid, "The Gemma 4 config factory accepted a missing layer type");
    invalid = config;
    invalid["text_config"]["num_global_key_value_heads"] = 3;
    require_rejection(invalid, "The Gemma 4 config factory accepted incompatible global GQA heads");
    invalid = config;
    invalid["text_config"]["rope_parameters"]["full_attention"]["partial_rotary_factor"] = 0;
    require_rejection(invalid, "The Gemma 4 config factory accepted a zero global rotary dimension");

    nlohmann::json output;
    output["model_type"] = base->get<std::string>("model_type");
    output["sliding_window"] = geometry.sliding_window;
    output["max_positions"] = geometry.max_positions;
    output["tied_embeddings"] = geometry.tied_embeddings;
    output["invalid_configs_rejected"] = 3;
    output["layers"] = nlohmann::json::array();
    for (size_t layer = 0; layer < geometry.sliding_layers.size(); ++layer) {
        const auto &attention = geometry.attention(layer);
        output["layers"].push_back({
            {"sliding", geometry.uses_sliding_window(layer)},
            {"kv_heads", attention.kv_heads},
            {"head_dim", attention.head_dim},
            {"rotary_dim", attention.rotary_dim},
            {"rope_theta", attention.rope_theta},
            {"shared_key_value_projection", attention.shared_key_value_projection},
        });
    }
    output["checkpoint_shapes"] = geometry.checkpoint_shapes();
    std::cout << output.dump() << '\n';
}
