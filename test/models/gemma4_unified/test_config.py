"""Configuration acceptance for the official 12B Unified checkpoint."""

from collections import Counter


def test_unified_config(gemma_layout):
    cfg = gemma_layout
    assert cfg["model_type"] == "gemma4_unified"
    assert cfg["max_positions"] == 262144
    assert cfg["sliding_window"] == 1024
    assert cfg["invalid_configs_rejected"] == 3
    assert cfg["tied_embeddings"]
    assert Counter(
        (
            layer["sliding"],
            layer["kv_heads"],
            layer["head_dim"],
            layer["rotary_dim"],
            layer["shared_key_value_projection"],
        )
        for layer in cfg["layers"]
    ) == {(True, 8, 256, 256, False): 40, (False, 1, 512, 128, True): 8}
