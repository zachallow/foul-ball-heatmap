"""
pytest fixtures shared across all test modules.
"""

import numpy as np
import pytest

from foul_heatmap.stadiums.loader import load_stadium


@pytest.fixture(scope="session")
def fenway():
    """Load Fenway Park stadium for testing."""
    return load_stadium("fenway_park")


@pytest.fixture(scope="session")
def yankee():
    """Load Yankee Stadium for testing."""
    return load_stadium("yankee_stadium")


@pytest.fixture
def rng():
    """Fixed-seed RNG for reproducibility."""
    return np.random.default_rng(42)
