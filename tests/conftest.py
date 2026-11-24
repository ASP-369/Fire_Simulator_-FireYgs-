import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
TESTS = os.path.join(REPO, "tests")
if TESTS not in sys.path:
    sys.path.insert(0, TESTS)


@pytest.fixture(scope="session")
def device():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    return "cuda"


@pytest.fixture(scope="session")
def converter(device):
    from simulation.color_mapping import TemperatureToRGB

    return TemperatureToRGB(T_max=12000, device=device)


@pytest.fixture(scope="session")
def fuel2temp(device):
    from simulation.fuel_temperature import FuelToTemperatureLUT

    return FuelToTemperatureLUT(device=device)
