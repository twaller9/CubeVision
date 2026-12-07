import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import tempfile

# Keep conversation logs written during tests out of backend/data/.
os.environ.setdefault("CUBEVISION_DATA", tempfile.mkdtemp(prefix="cubevision-test-"))
