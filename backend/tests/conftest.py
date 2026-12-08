import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import tempfile

# Keep conversation logs written during tests out of backend/data/.
os.environ.setdefault("CUBEVISION_DATA", tempfile.mkdtemp(prefix="cubevision-test-"))
# Unit tests never load the vision model or touch real voice / LLM services.
os.environ["CUBEVISION_VISION"] = "none"
os.environ["CUBEVISION_NO_DOTENV"] = "1"
for _k in ("ELEVENLABS_API_KEY", "OPENAI_API_KEY", "CUBEVISION_SPEECH"):
    os.environ.pop(_k, None)
os.environ.pop("CUBEVISION_AUTH_TOKEN", None)
os.environ.pop("CUBEVISION_LOCAL_KEY", None)

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _sessions_run_without_start():
    """The real server keeps a session idle until Start is pressed (Hub.require_start). Most tests
    drive a session directly, so that is off by default; tests/test_idle.py turns it on."""
    try:
        from cubevision import server
    except Exception:
        yield
        return
    old = server.hub.require_start
    server.hub.require_start = False
    yield
    server.hub.require_start = old
