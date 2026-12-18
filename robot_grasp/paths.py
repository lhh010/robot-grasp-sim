"""Shared locations for repository assets, independent of the caller's directory."""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
LEGACY = PROJECT / "experiments" / "legacy"
WEIGHTS_DIR = LEGACY / "weights"
DATA_DIR = LEGACY / "data"
REPORTS = LEGACY / "reports"
IMAGES = LEGACY / "images"
