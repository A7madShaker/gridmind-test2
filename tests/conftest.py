import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # the app loads models/... relative to the repo root

# Production default: unreleased bundles are refused. The committed bundle passes its gate.
os.environ.setdefault("ALLOW_UNRELEASED_MODEL", "false")

COLUMNS = ["voltage_phase_a", "voltage_phase_b", "voltage_phase_c",
           "current_phase_a", "current_phase_b", "current_phase_c"]


def three_phase(v_rms, i_rms, cycles=10, spc=167, i_extra=None, f0=50.0):
    """Synthetic waveform. v_rms / i_rms: 3-tuples of per-phase RMS."""
    n = cycles * spc
    t = np.arange(n) / (spc * f0)
    ph = [0.0, -2 * np.pi / 3, 2 * np.pi / 3]
    data = {}
    for k, p in enumerate(ph):
        data[COLUMNS[k]] = v_rms[k] * np.sqrt(2) * np.sin(2 * np.pi * f0 * t + p)
        data[COLUMNS[3 + k]] = i_rms[k] * np.sqrt(2) * np.sin(2 * np.pi * f0 * t + p - 0.3)
    df = pd.DataFrame(data)
    if i_extra is not None:          # residual (ground) current injected on phase A
        df["current_phase_a"] += i_extra * np.sqrt(2) * np.sin(2 * np.pi * f0 * t)
    return df


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    import main
    return TestClient(main.app)
