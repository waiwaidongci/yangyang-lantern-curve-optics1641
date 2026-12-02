import os
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

os.environ.setdefault("JWT_SECRET", "test-secret-test-secret-test-secret-0123456789")
os.environ.setdefault("DATABASE_URL", "postgresql://lab:lab@localhost:5432/lab")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
