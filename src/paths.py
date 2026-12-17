"""Paths for scripts executed independently or via run_pipeline.py."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path(os.getenv("TRACKING_OUTPUT", ROOT / "work")).resolve()
PUBLIC = Path(os.getenv("TRACKING_DATA", ROOT / "public")).resolve()
