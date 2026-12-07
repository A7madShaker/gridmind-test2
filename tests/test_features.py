import numpy as np

from services.waveform_service import (
    build_feature_dict_from_rms,
    compute_window_features,
)


def test_build_feature_dict_contains_exact_16_features():
    features = build_feature_dict_from_rms(
        va_rms=100.0,
        vb_rms=100.0,
        vc_rms=100.0,
        ia_rms=10.0,
        ib_rms=10.0,
        ic_rms=10.0,
        i0_rms=0.0,
    )

    expected_features = [
        "va_rms",
        "vb_rms",
        "vc_rms",
        "ia_rms",
        "ib_rms",
        "ic_rms",
        "i0_rms",
        "va_ratio",
        "vb_ratio",
        "vc_ratio",
        "ia_ratio",
        "ib_ratio",
        "ic_ratio",
        "i0_ratio",
        "v_imbalance",
        "i_imbalance",
    ]

    assert list(features.keys()) == expected_features
    assert len(features) == 16


def test_balanced_rms_features_are_nearly_balanced():
    samples = 167
    theta = np.linspace(0, 2 * np.pi, samples, endpoint=False)

    voltage_peak = 100.0 * np.sqrt(2)
    current_peak = 10.0 * np.sqrt(2)

    va = voltage_peak * np.sin(theta)
    vb = voltage_peak * np.sin(theta - 2 * np.pi / 3)
    vc = voltage_peak * np.sin(theta + 2 * np.pi / 3)

    ia = current_peak * np.sin(theta)
    ib = current_peak * np.sin(theta - 2 * np.pi / 3)
    ic = current_peak * np.sin(theta + 2 * np.pi / 3)

    window = np.column_stack([va, vb, vc, ia, ib, ic])
    features = compute_window_features(window)

    assert abs(features["va_rms"] - 100.0) < 0.5
    assert abs(features["vb_rms"] - 100.0) < 0.5
    assert abs(features["vc_rms"] - 100.0) < 0.5

    assert abs(features["ia_rms"] - 10.0) < 0.1
    assert abs(features["ib_rms"] - 10.0) < 0.1
    assert abs(features["ic_rms"] - 10.0) < 0.1

    assert features["v_imbalance"] < 0.02
    assert features["i_imbalance"] < 0.02

    # Balanced three-phase currents should have very low residual current.
    assert features["i0_rms"] < 0.1


def test_unbalanced_current_creates_imbalance():
    features = build_feature_dict_from_rms(
        va_rms=100.0,
        vb_rms=100.0,
        vc_rms=100.0,
        ia_rms=10.0,
        ib_rms=20.0,
        ic_rms=10.0,
        i0_rms=5.0,
    )

    assert features["i_imbalance"] > 0.5
    assert features["i0_ratio"] > 0.0