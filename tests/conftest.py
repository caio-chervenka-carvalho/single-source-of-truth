"""Pytest configuration for source-layout imports."""

import sys
from pathlib import Path

SRC_PATH = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_PATH))
TESTS_PATH = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_PATH))
