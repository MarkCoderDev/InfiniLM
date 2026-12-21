"""The Mars runtime must also tear down cleanly when Python exits."""

import os
import subprocess
import sys

import pytest


@pytest.mark.skipif(
    not (os.getenv("HPCC_PATH") or os.getenv("GEMMA_MARS_TORCH")),
    reason="Requires the installed Mars extension and torch package",
)
@pytest.mark.parametrize("modules", ["infinilm, torch", "torch, infinilm"])
def test_import_shutdown(modules):
    # An import in the test runner would miss a double free during shutdown.
    subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", f"import {modules}"],
        check=True,
        timeout=120,
    )
