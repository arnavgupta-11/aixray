import os
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))


@pytest.fixture(scope="session")
def aixray_exe() -> str:
    exe = os.environ.get("AIXRAY_EXE") or shutil.which("aixray")
    if not exe:
        pytest.skip("set AIXRAY_EXE to the aixray binary")
    return exe


@pytest.fixture(scope="session")
def repo() -> Path:
    return REPO
