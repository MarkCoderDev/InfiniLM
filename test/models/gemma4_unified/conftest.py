"""Opt-in Mars integration tests. Each full model runs in a fresh process."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parents[2]


@pytest.fixture(scope="session")
def gemma_model():
    path = os.environ.get("GEMMA_MODEL_DIR")
    if not path:
        pytest.skip("Set GEMMA_MODEL_DIR for the 12B Mars integration tests")
    path = Path(path).resolve()
    assert (path / "config.json").is_file(), f"Missing model config in {path}"
    return path


@pytest.fixture(scope="session")
def gemma_layout(gemma_model, tmp_path_factory):
    """Check the real C++ config factory, including its rejection paths."""
    binary = tmp_path_factory.mktemp("gemma-config") / "check_config"
    sdk = Path(os.environ["INFINI_ROOT"]).resolve()
    hpcc = Path(os.environ["HPCC_PATH"]).resolve()
    src = REPO / "csrc"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O2",
            "-Wno-deprecated-declarations",
            "-ffunction-sections",
            "-fdata-sections",
            f"-I{src}",
            f"-I{REPO}/third_party/json/single_include",
            f"-I{REPO}/third_party/spdlog/include",
            f"-I{sdk}/include",
            "-isystem",
            str(hpcc / "include"),
            str(TESTS / "check_config.cpp"),
            str(src / "models/gemma4_unified/gemma4_unified_config.cpp"),
            str(src / "config/config_factory.cpp"),
            str(src / "config/model_config.cpp"),
            str(src / "models/models_registry.cpp"),
            f"-L{sdk}/lib",
            f"-L{sdk}/lib64",
            "-linfinirt",
            "-Wl,--gc-sections",
            "-o",
            str(binary),
        ],
        check=True,
    )
    return json.loads(subprocess.check_output([binary, gemma_model / "config.json"]))


@pytest.fixture(scope="session")
def gemma_run(gemma_model, tmp_path_factory):
    work = tmp_path_factory.mktemp("gemma-outputs")
    print(f"Gemma results: {work}", flush=True)

    def run(script, mode, *args):
        env = dict(os.environ, HF_HUB_OFFLINE="1")
        is_reference = mode == "reference"
        env["INFINILM_GEMMA_DEVICE_TRACE"] = "0" if is_reference else "1"
        # Match the static-cache generation reference for every image.
        env["INFINILM_GEMMA_VISION_MASK"] = "hf-static"
        log = work / f"{script}-{mode}.log"
        with log.open("w", encoding="utf-8") as output:
            proc = subprocess.run(
                [sys.executable, "-u", TESTS / script, mode, gemma_model, *args],
                cwd=work,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
        content = log.read_text(encoding="utf-8", errors="replace")
        print("\n".join(line for line in content.splitlines() if "SUMMARY" in line))
        assert proc.returncode == 0, (
            f"{log} exited {proc.returncode}\n{content[-2500:]}"
        )
        return content

    return work, run


@pytest.fixture(scope="session")
def gemma_media(gemma_run):
    work, run = gemma_run
    directory = os.environ.get("GEMMA_FIXTURES")
    args = ["--fixtures", Path(directory).resolve()] if directory else []
    run("compare_media.py", "reference", *args)
    return work, run, args


@pytest.fixture
def check_gemma_trace():
    def check(log, rows, *, image=False, audio=False):
        expected = []
        assert rows
        for row in rows:
            assert row["matched"] and row["actual"] and row["actual"] == row["expected"]
            n = row["length"] if "length" in row else row["input_length"]
            expected.append((0, n, int(image), int(audio)))
            expected.extend((n + j, 1, 0, 0) for j in range(len(row["actual"]) - 1))
        seen = []
        for line in log.splitlines():
            if not line.startswith("GEMMA_DEVICE "):
                continue
            device, *fields = line.split()[1:]
            fields = dict(pair.split("=", 1) for pair in fields)
            assert device == "mars:0"
            assert fields["layers"] == "48" and fields["off_device"] == "0"
            assert fields["first"] == "none"
            assert all(
                int(fields[k]) > 0 for k in ("aten", "gpu_inputs", "gpu_outputs")
            )
            seen.append(
                tuple(int(fields[k]) for k in ("past", "length", "images", "audio"))
            )
        assert seen == expected
        print(f"Validated {len(seen)} Mars forwards, {len(rows)} complete sequences")

    return check
