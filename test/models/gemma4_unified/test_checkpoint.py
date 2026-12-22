"""Validate the native weight map independently of the model loader."""

from types import SimpleNamespace

import pytest
from check_checkpoint import verify_header


@pytest.mark.parametrize(
    "key,shape,dtype",
    [
        ("wrong", [3, 4], "BF16"),
        ("weight", [4, 3], "BF16"),
        ("weight", [3, 4], "F16"),
    ],
)
def test_reject_invalid_weights(key, shape, dtype):
    entry = SimpleNamespace(get_shape=lambda: shape, get_dtype=lambda: dtype)
    weights = SimpleNamespace(keys=lambda: [key], get_slice=lambda _: entry)
    with pytest.raises(ValueError, match="native layout"):
        verify_header(weights, {"weight": [3, 4]})


def test_checkpoint(gemma_model, gemma_layout):
    from safetensors import safe_open

    shapes = gemma_layout["checkpoint_shapes"]
    assert len(shapes) == 677
    assert shapes["model.language_model.embed_tokens.weight"][1] == 3840
    assert "lm_head.weight" not in shapes
    with safe_open(gemma_model / "model.safetensors", framework="numpy") as weights:
        verify_header(weights, shapes)
