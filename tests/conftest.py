"""Pytest fixtures for RoboScope tests."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def dummy_bgr_frame() -> np.ndarray:
    """Create a 480x640x3 BGR test image."""
    return np.zeros((480, 640, 3), dtype=np.uint8)
