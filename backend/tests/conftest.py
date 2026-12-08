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
