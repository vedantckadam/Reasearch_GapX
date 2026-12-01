"""
ASGI entry-point module for ResearchGap-X backend.
Re-exports `app` from `main.py` to support `app.main:app` ASGI import path
alongside `main:app`.
"""
import sys
from pathlib import Path

# Ensure the backend directory is in sys.path so top-level modules can be resolved
_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from main import app

__all__ = ["app"]
