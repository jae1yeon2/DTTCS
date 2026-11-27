"""Stable repository root, independent of API module depth."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
