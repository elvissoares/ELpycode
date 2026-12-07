import os
import sys

import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
INPUT = os.path.join(ROOT, "input") + os.sep

torch.set_default_dtype(torch.float64)


def t(x):
    return torch.as_tensor(x, dtype=torch.float64)


@pytest.fixture(scope="session")
def input_path():
    return INPUT


@pytest.fixture
def co():
    """50/50 carbon-oxygen composition."""
    return t([0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0])
