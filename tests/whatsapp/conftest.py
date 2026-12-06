"""Fixtures for the WhatsApp tests."""

import shutil
import tempfile
from pathlib import Path

import pytest


@pytest.fixture
def tmp_path():
    # The sidecar socket lives under tmp_path; pytest's default tmp_path
    # exceeds macOS's 104-byte AF_UNIX sun_path limit, so use a short /tmp dir.
    path = Path(tempfile.mkdtemp(prefix="wa-", dir="/tmp")).resolve()
    yield path
    shutil.rmtree(path, ignore_errors=True)
