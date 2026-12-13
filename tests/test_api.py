import io

import pandas as pd

from services.waveform_service import WaveformFaultAnalyzer
from tests.conftest import three_phase

BUNDLE = "models/gridmind_waveform_bundle.joblib"

# Bases of the 4 training networks (from the bundle) and a few unseen voltage levels.
LEVELS = [(22902.78, 132.24), (414.11, 14.13), (19559.0, 225.85), (230.0, 10.0), (66_000.0, 300.0)]


def single(client, v, i, i0, v_base, i_base, asset_id="TEST_1"):
    body = {"asset_id": asset_id, "v_base": v_base, "i_base": i_base,
            "va_rms": v[0], "vb_rms": v[1], "vc_rms": v[2],
            "ia_rms": i[0], "ib_rms": i[1], "ic_rms": i[2], "i0_rms": i0}
    return client.post("/api/v1/ai/predict-single", json=body)


# --------------------------------------------------------------------------- health
def test_health_reports_model_state(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["model_loaded"] is True
    assert body["model_ready"] is True
    assert body["model_version"].startswith("gridmind-waveform-v3")
    assert body["required_asset_fields"] == ["v_base", "i_base"]


def test_model_card_exposes_held_out_metrics(client):
    card = client.get("/api/v1/ai/model-card").json()
    assert set(card["detection"]) == {"NET_A", "NET_B", "NET_C"}
    assert "leave-one-network-out" in card["evaluation"]


# --------------------------------------------------------------------------- the v1 bug
def test_balanced_healthy_reading_is_healthy_at_every_voltage_level(client):
    """v1 classified a balanced 230 V / 10 A reading as a critical LLL fault."""
    for vb, ib in LEVELS:
        r = single(client, (vb, vb, vb), (ib, ib, ib), 0.0, vb, ib)
        assert r.status_code == 200, r.text
        assert r.json()["diagnosis_summary"] == "healthy", (vb, ib, r.json())


def test_normal_field_unbalance_does_not_raise_alarm(client):
    vb, ib = 11_000.0, 200.0
    r = single(client, (vb * 0.99, vb * 1.01, vb), (ib * 0.95, ib * 1.05, ib * 0.8), 0.03 * ib, vb, ib)
    assert r.json()["diagnosis_summary"] == "healthy", r.json()


def test_three_phase_fault_detected_in_per_unit(client):
    vb, ib = 66_000.0, 300.0
    r = single(client, (0.02 * vb,) * 3, (2.6 * ib,) * 3, 0.0, vb, ib)
    body = r.json()
    assert body["diagnosis_summary"] == "fault_detected"
    assert body["result"]["fault_family"] == "LLL"
    assert 0 <= body["result"]["priority_score"] <= 100


def test_single_line_to_ground_family(client):
    vb, ib = 22902.78, 132.24
    r = single(client, (0.56 * vb, 1.0 * vb, 0.79 * vb), (2.06 * ib, 0.97 * ib, 1.36 * ib), 0.95 * ib, vb, ib)
    res = r.json()["result"]
    assert res["is_fault"] and res["fault_family"] == "LG"
    assert res["physics_verified"] is True
    assert res["phase_identification"] == "unverified"


def test_three_phase_fault_phase_is_validated(client):
    vb, ib = 66_000.0, 300.0
    res = single(client, (0.02 * vb,) * 3, (2.6 * ib,) * 3, 0.0, vb, ib).json()["result"]
    assert res["phase_identification"] == "validated"


def test_committed_bundle_passes_its_release_gate():
    import joblib
    b = joblib.load(BUNDLE)
    assert b["release_ready"] is True, b["release_blockers"]
    assert b["unverified_phase_families"] == ["LG"]


def test_extreme_reading_is_uncertain_not_a_confident_answer(client):
    vb, ib = 11_000.0, 200.0
    r = single(client, (5 * vb, 5 * vb, 5 * vb), (ib, ib, ib), 0.0, vb, ib)
    body = r.json()
    assert body["diagnosis_summary"] == "uncertain"
    assert body["result"]["reliability"] == "out_of_range"
    assert "va_rms" in body["result"]["out_of_range_features"]


# --------------------------------------------------------------------------- input contract
def test_missing_bases_rejected(client):
    r = client.post("/api/v1/ai/predict-single", json={
        "va_rms": 1, "vb_rms": 1, "vc_rms": 1, "ia_rms": 1, "ib_rms": 1, "ic_rms": 1, "i0_rms": 0})
    assert r.status_code == 422


def test_zero_base_rejected(client):
    r = single(client, (1, 1, 1), (1, 1, 1), 0, 0.0, 1.0)
    assert r.status_code == 422


def test_missing_i0_rejected(client):
    r = client.post("/api/v1/ai/predict-single", json={
        "v_base": 1, "i_base": 1, "va_rms": 1, "vb_rms": 1, "vc_rms": 1, "ia_rms": 1, "ib_rms": 1, "ic_rms": 1})
    assert r.status_code == 422


# --------------------------------------------------------------------------- CSV / stream
def _csv(df) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode()


def test_csv_healthy_then_fault_produces_one_incident(client):
    vb, ib = 19559.0, 225.85
    healthy = three_phase((vb,) * 3, (ib,) * 3, cycles=10)
    fault = three_phase((0.01 * vb,) * 3, (3 * ib,) * 3, cycles=10)
    df = pd.concat([healthy, fault], ignore_index=True)
    r = client.post("/api/v1/ai/waveform-analyze",
                    files={"file": ("rec.csv", _csv(df), "text/csv")},
                    data={"v_base": str(vb), "i_base": str(ib), "sampling_rate_hz": "8350", "asset_id": "TR-01"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["diagnosis_summary"] == "fault_detected"
    assert body["samples_per_window"] == 167
    assert body["detected_incidents_count"] >= 1
    assert body["incidents"][0]["fault_family"] == "LLL"
    assert body["incidents"][0]["duration_ms"] > 0


def test_csv_with_bom_header_accepted(client):
    vb, ib = 230.0, 10.0
    raw = "﻿".encode() + _csv(three_phase((vb,) * 3, (ib,) * 3, cycles=4))
    r = client.post("/api/v1/ai/waveform-analyze", files={"file": ("x.csv", raw, "text/csv")},
                    data={"v_base": str(vb), "i_base": str(ib)})
    assert r.status_code == 200, r.text
    assert r.json()["diagnosis_summary"] == "healthy"


def test_csv_requires_bases(client):
    r = client.post("/api/v1/ai/waveform-analyze",
                    files={"file": ("x.csv", _csv(three_phase((1,) * 3, (1,) * 3)), "text/csv")})
    assert r.status_code == 422


def test_csv_non_numeric_is_400(client):
    r = client.post("/api/v1/ai/waveform-analyze",
                    files={"file": ("x.csv", b"voltage_phase_a,voltage_phase_b,voltage_phase_c,current_phase_a,"
                                              b"current_phase_b,current_phase_c\nabc,1,1,1,1,1\n", "text/csv")},
                    data={"v_base": "1", "i_base": "1"})
    assert r.status_code == 400
    assert r.json()["detail"]["error_code"] == "NON_NUMERIC_OR_MISSING_VALUES"


def test_low_sampling_rate_uses_one_cycle_window(client):
    """TL_2 style data: 30 samples per cycle (1500 Hz)."""
    vb, ib = 414.11, 14.13
    df = three_phase((vb,) * 3, (ib,) * 3, cycles=20, spc=30)
    payload = {"asset_id": "F-7", "v_base": vb, "i_base": ib, "sampling_rate_hz": 1500,
               "samples": df.to_dict("records")}
    r = client.post("/api/v1/ai/waveform-stream", json=payload)
    assert r.status_code == 200, r.text
    assert r.json()["samples_per_window"] == 30
    assert r.json()["diagnosis_summary"] == "healthy"


def test_unsupported_sampling_rate_rejected(client):
    df = three_phase((1,) * 3, (1,) * 3, cycles=4, spc=30)
    r = client.post("/api/v1/ai/waveform-stream", json={
        "v_base": 1, "i_base": 1, "sampling_rate_hz": 200, "samples": df.to_dict("records")})
    assert r.status_code == 400
    assert r.json()["detail"]["error_code"] == "UNSUPPORTED_SAMPLING_RATE"


def test_stream_rejects_nan(client):
    r = client.post("/api/v1/ai/waveform-stream", content=(
        '{"v_base":1,"i_base":1,"samples":[{"voltage_phase_a":NaN,"voltage_phase_b":1,"voltage_phase_c":1,'
        '"current_phase_a":1,"current_phase_b":1,"current_phase_c":1}]}'),
        headers={"content-type": "application/json"})
    assert r.status_code == 422


# --------------------------------------------------------------------------- release gate
def test_unreleased_model_is_blocked_unless_explicitly_allowed():
    strict = WaveformFaultAnalyzer(BUNDLE, allow_unreleased=False)
    if strict.bundle["release_ready"]:
        assert strict.ready
        return
    assert not strict.ready
    out = strict.predict_single_rms(1, 1, 1, 1, 1, 1, 0, v_base=1, i_base=1)
    assert out["status"] == "unavailable"
    assert out["error_code"] == "MODEL_NOT_RELEASE_READY"
    assert out["release_blockers"]


def test_missing_bundle_is_unavailable(tmp_path):
    a = WaveformFaultAnalyzer(str(tmp_path / "nope.joblib"))
    assert not a.ready
    assert a.predict_single_rms(1, 1, 1, 1, 1, 1, 0, v_base=1, i_base=1)["status"] == "unavailable"


def test_v1_bundle_is_refused(tmp_path):
    import joblib
    legacy = dict(joblib.load(BUNDLE))
    for k in ("base_policy", "feature_ranges"):
        legacy.pop(k)
    p = tmp_path / "v1.joblib"
    joblib.dump(legacy, p)
    a = WaveformFaultAnalyzer(str(p), allow_unreleased=True)
    assert not a.ready
    assert a.predict_single_rms(1, 1, 1, 1, 1, 1, 0, v_base=1, i_base=1)["error_code"] == "INVALID_MODEL_BUNDLE"


def test_inference_is_deterministic(client):
    vb, ib = 11_000.0, 200.0
    a = single(client, (0.6 * vb, vb, vb), (3 * ib, ib, ib), 2 * ib, vb, ib).json()
    b = single(client, (0.6 * vb, vb, vb), (3 * ib, ib, ib), 2 * ib, vb, ib).json()
    assert a == b
