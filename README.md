# GridMind Waveform AI Service

FastAPI service that detects and classifies transmission-line faults from
three-phase voltage/current waveforms (or pre-computed RMS readings).

- **API version:** 2.0.0 (breaking change from 1.x: every request needs the asset's `v_base` and `i_base`)
- **Model:** `gridmind-waveform-v3.0.0`, trained on all four cases (TL_1–TL_4) of the
  *Dataset for Electrical Line Fault Detection & Classification* (figshare 30615710, simulated data)

## How it works

```
waveform -> 1-cycle windows (50 % overlap) -> RMS -> per-unit (asset bases) -> 16 features
        -> out-of-range guard -> detection model -> classification model -> ground-current physics check
        -> consecutive fault windows grouped into incidents
```

Everything runs in **per-unit of the asset's own bases**, so the same model works at
230 V, 11 kV or 220 kV. There is deliberately **no global base**: if the caller cannot
give the asset's bases, the request is rejected instead of guessing.

| Field | Meaning |
|---|---|
| `v_base` | Asset's normal-operation **phase** voltage RMS, same unit as the measurements |
| `i_base` | Asset's normal-operation phase current RMS (typical load, or rated if unknown) |
| `sampling_rate_hz` | Optional. Waveform sampling rate; the window is one 50 Hz cycle at this rate. Default 8350 Hz (167 samples/cycle) |

## Endpoints

| Method | Path | Use |
|---|---|---|
| GET | `/health` | Liveness, model loaded/ready, release state |
| GET | `/api/v1/ai/model-card` | Held-out (leave-one-network-out) metrics of the loaded model |
| POST | `/api/v1/ai/predict-single` | One RMS reading (meter / what-if screen) |
| POST | `/api/v1/ai/waveform-analyze` | CSV upload (multipart, ≤ 10 MB) |
| POST | `/api/v1/ai/waveform-stream` | JSON batch of samples from a gateway |

```bash
curl -X POST $API/api/v1/ai/predict-single -H 'content-type: application/json' -d '{
  "asset_id": "FDR-11", "v_base": 6350, "i_base": 200,
  "va_rms": 6340, "vb_rms": 6360, "vc_rms": 6350,
  "ia_rms": 198, "ib_rms": 203, "ic_rms": 200, "i0_rms": 4 }'

curl -X POST $API/api/v1/ai/waveform-analyze \
  -F file=@recording.csv -F v_base=19559 -F i_base=225.85 -F sampling_rate_hz=8350 -F asset_id=TL-4
```

CSV columns: `voltage_phase_a, voltage_phase_b, voltage_phase_c, current_phase_a, current_phase_b, current_phase_c`
(extra columns ignored, UTF-8 BOM accepted).

`diagnosis_summary` is `healthy`, `fault_detected` or **`uncertain`** (the reading lies outside
the operating envelope the model was trained on; the model's guess is still returned with
`reliability: "out_of_range"`, but it must not be acted on automatically).
`priority_score` is bounded 0–100 (severity class + depth of the worst voltage sag).

## Model quality (honest numbers)

Evaluated **leave-one-network-out**: train on two networks, test on the third, never seen.
TL_3 and TL_4 are the same grid, so they are held out together.

| Held-out network | Detection fault recall | Detection false-alarm rate | Fault type macro-F1 | Fault family accuracy |
|---|---|---|---|---|
| NET_A (TL_1) | 1.000 | 0.000 | 1.000 | 1.000 |
| NET_B (TL_2) | 1.000 | 0.000 | 0.793 | 1.000 |
| NET_C (TL_3+TL_4) | 1.000 | 0.000 | 0.700 | 1.000 |

**Release gate (passed):** on every held-out network, fault recall ≥ 0.95, false-alarm rate
≤ 0.05 and fault-family accuracy ≥ 0.95. The exact **faulted phase of a single line-to-ground
fault** (A/B/C) did not generalize when the measurement point sits behind a transformer the
model has not seen (TL_4), so it is reported as an *advisory*, not a gate, and every LG result
carries `"phase_identification": "unverified"` (all other families: `"validated"`).
Dashboards should show the family for LG faults and present the phase as a hint only.
Full metrics: `models/gridmind_waveform_bundle.metrics.json`.

Limits that do not show up in any metric: the data is simulated, steady-state, 50 Hz, one
fault location per case; no field validation has been done yet.

## Configuration (environment variables)

| Variable | Default | Notes |
|---|---|---|
| `PORT` | 8000 | Set by Railway automatically |
| `MODEL_BUNDLE_PATH` | `models/gridmind_waveform_bundle.joblib` | Load only trusted, version-controlled bundles (pickle) |
| `ALLOW_UNRELEASED_MODEL` | `false` | `true` serves a bundle that failed its release gate |
| `CORS_ALLOWED_ORIGINS` | `*` | Comma-separated dashboard origins in production |
| `WEB_CONCURRENCY` | 2 | Uvicorn workers |

## Run

```bash
pip install -r requirements-dev.txt
pytest -q
python serve.py                  # http://127.0.0.1:8000/docs (PORT env var honored)

docker build -t gridmind-ai . && docker run -p 8000:8000 gridmind-ai
```

**Railway** builds from the `Dockerfile` and starts `python serve.py` (both set in `railway.json`,
which overrides any Start Command typed in the dashboard). Health check: `/health`.

## Retraining

`training/train_gridmind_v3.py` (or the Kaggle notebook next to it) audits the data, trains,
evaluates leave-one-network-out and writes the bundle + `.metrics.json`.

```bash
pip install scikit-learn==1.6.1 pandas numpy joblib
python training/train_gridmind_v3.py --data-dir path/to/csvs --out models/gridmind_waveform_bundle.joblib
```

The data audit stops the run if the dataset changes in an unexpected way. Facts it checks:
the TL_1/TL_2/TL_4 detection files are row subsets of their classification files (not used);
`TL_3_fault_classification.csv` is a near-copy of TL_4's with 21 corrupted labels (excluded);
TL_2 is sampled at 30 samples/cycle, the others at 167. Training is deterministic: same data
and same versions give bit-identical models. CI checks that the bundle's scikit-learn version
equals the runtime pin.
