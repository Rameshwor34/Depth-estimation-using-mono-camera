import os
import subprocess
import sys
from pathlib import Path

import pytest


BACKEND_DIR = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("value", ["0", "-1", "not-an-integer"])
def test_invalid_max_upload_bytes_fails_during_import(value):
    environment = os.environ.copy()
    environment["MAX_UPLOAD_BYTES"] = value

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import app.core.config",
        ],
        cwd=BACKEND_DIR,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert (
        "MAX_UPLOAD_BYTES must be a positive integer"
        in result.stderr
    )
