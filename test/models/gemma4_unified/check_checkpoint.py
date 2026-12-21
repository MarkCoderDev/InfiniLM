"""Compare the native Gemma 4 checkpoint layout and optionally copy weights to Mars."""

import argparse
import ctypes
import json
from pathlib import Path


def verify_header(weights, expected):
    observed = set(weights.keys())
    missing = sorted(expected.keys() - observed)
    extra = sorted(observed - expected.keys())
    wrong_shape = []
    wrong_dtype = []
    for name in sorted(expected.keys() & observed):
        entry = weights.get_slice(name)
        actual = entry.get_shape()
        if actual != expected[name]:
            wrong_shape.append((name, actual, expected[name]))
        if entry.get_dtype() != "BF16":
            wrong_dtype.append((name, entry.get_dtype()))
    print(
        "GEMMA4_HEADER",
        json.dumps(
            dict(
                count=len(observed),
                missing=missing,
                extra=extra,
                shape_mismatches=wrong_shape,
                dtype_mismatches=wrong_dtype,
            )
        ),
        flush=True,
    )
    if missing or extra or wrong_shape or wrong_dtype:
        raise ValueError(
            "The official Gemma 4 checkpoint does not match the native layout"
        )


def load_on_mars(weights, expected, tied):
    import torch
    from infinilm import _core

    if _core.get_device_count("mars") != 1:
        raise RuntimeError("The checkpoint transfer probe expects one Mars card")
    _core.set_device("mars:0")
    loaded = {}
    bytes_copied = 0
    checked_values = 0
    for name, shape in expected.items():
        source = weights.get_tensor(name)
        host = _core.from_blob(
            source.data_ptr(), shape, dtype=_core.bfloat16, device="cpu", owner=source
        )
        device = host.to("mars:0")
        if (
            list(device.shape) != shape
            or str(device.device) != "mars:0"
            or device.dtype != _core.bfloat16
        ):
            raise RuntimeError(f"Unexpected device tensor for {name}")
        loaded[name] = device
        flat = device.view([source.numel()])
        source_bits = source.reshape(-1).view(torch.uint16)
        length = min(8, source.numel())
        for offset in sorted({0, source.numel() - length}):
            sample = flat.narrow(0, offset, length).to("cpu")
            bits = (ctypes.c_uint16 * length).from_address(sample.data_ptr())
            if list(bits) != source_bits[offset : offset + length].tolist():
                raise RuntimeError(
                    f"BF16 transfer mismatch for {name} at element {offset}"
                )
            checked_values += length
        bytes_copied += source.numel() * source.element_size()
        if len(loaded) % 100 == 0:
            print("GEMMA4_COPY_PROGRESS", len(loaded), bytes_copied, flush=True)

    if tied:
        loaded["lm_head.weight"] = loaded["model.language_model.embed_tokens.weight"]
    tied_storage = (
        tied
        and loaded["lm_head.weight"].data_ptr()
        == loaded["model.language_model.embed_tokens.weight"].data_ptr()
    )
    _core.sync_device()
    print(
        "GEMMA4_MARS_WEIGHTS_PASS",
        json.dumps(
            dict(
                device=str(_core.get_device()),
                file_tensors=len(expected),
                resident_bytes=bytes_copied,
                checked_bf16_values=checked_values,
                tied_embedding_storage=tied_storage,
            )
        ),
        flush=True,
    )


def main():
    from safetensors import safe_open

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--copy-to-mars", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.copy_to_mars:
        # Import the vendor runtime before the native Torch-linked SDK.
        import torch  # noqa: F401
    framework = "pt" if args.copy_to_mars else "numpy"
    with safe_open(args.checkpoint, framework=framework, device="cpu") as weights:
        expected = manifest["checkpoint_shapes"]
        verify_header(weights, expected)
        if args.copy_to_mars:
            load_on_mars(weights, expected, manifest["tied_embeddings"])


if __name__ == "__main__":
    main()
