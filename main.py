import os
import re
from typing import Annotated, List, Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from services.waveform_service import WaveformFaultAnalyzer


API_VERSION = "2.0.0"   # 2.x = model contract v3 (per-unit, per-asset bases required)

app = FastAPI(
    title="GridMind Waveform AI Service",
    version=API_VERSION,
)


# ---------------------------------------------------------------------
# Runtime configuration (environment variables)
# ---------------------------------------------------------------------

MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024
MAX_LIVE_SAMPLES = 100_000
MAX_SAMPLING_RATE_HZ = 1_000_000.0

ASSET_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]+$")

# Production: CORS_ALLOWED_ORIGINS=https://your-dashboard-domain.com (comma separated).
cors_origins_raw = os.getenv("CORS_ALLOWED_ORIGINS", "*")
allowed_origins = [origin.strip() for origin in cors_origins_raw.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False if allowed_origins == ["*"] else True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

@app.exception_handler(RequestValidationError)
def validation_error_handler(request: Request, exc: RequestValidationError):
    # The default handler echoes the offending input; a NaN/Infinity input then makes
    # the 422 response itself fail JSON encoding (HTTP 500). Never echo raw inputs.
    errors = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")}
              for e in exc.errors()]
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": {"status": "invalid_input", "execution_mode": "real",
                            "error_code": "REQUEST_VALIDATION_FAILED", "errors": errors}},
    )


waveform_analyzer = WaveformFaultAnalyzer(
    bundle_path=os.getenv("MODEL_BUNDLE_PATH", "models/gridmind_waveform_bundle.joblib"),
)


# ---------------------------------------------------------------------
# Pydantic constrained types
# ---------------------------------------------------------------------

FiniteWaveformValue = Annotated[float, Field(allow_inf_nan=False)]
NonNegativeRMSValue = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
PositiveBaseValue = Annotated[
    float,
    Field(gt=0.0, allow_inf_nan=False,
          description="Asset's normal-operation phase RMS (same unit as the measurements)."),
]
SamplingRateValue = Annotated[float, Field(gt=0.0, le=MAX_SAMPLING_RATE_HZ, allow_inf_nan=False)]
AssetIdValue = Annotated[str, Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.:-]+$")]


# ---------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------

class WaveformSample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    voltage_phase_a: FiniteWaveformValue
    voltage_phase_b: FiniteWaveformValue
    voltage_phase_c: FiniteWaveformValue
    current_phase_a: FiniteWaveformValue
    current_phase_b: FiniteWaveformValue
    current_phase_c: FiniteWaveformValue


class LiveWaveformPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: AssetIdValue = "TL_1"
    v_base: PositiveBaseValue
    i_base: PositiveBaseValue
    sampling_rate_hz: Optional[SamplingRateValue] = None
    samples: Annotated[List[WaveformSample], Field(min_length=1, max_length=MAX_LIVE_SAMPLES)]


class SingleRMSPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: AssetIdValue = "TL_1"
    v_base: PositiveBaseValue
    i_base: PositiveBaseValue

    va_rms: NonNegativeRMSValue
    vb_rms: NonNegativeRMSValue
    vc_rms: NonNegativeRMSValue
    ia_rms: NonNegativeRMSValue
    ib_rms: NonNegativeRMSValue
    ic_rms: NonNegativeRMSValue
    # Required on purpose: a missing residual-current measurement must not become 0.0.
    i0_rms: NonNegativeRMSValue


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _invalid_asset_id(message: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail={"status": "invalid_input", "execution_mode": "real",
                "error_code": "INVALID_ASSET_ID", "error": message},
    )


def validate_asset_id(asset_id: str) -> str:
    if not asset_id:
        raise _invalid_asset_id("asset_id must not be empty.")
    if len(asset_id) > 100:
        raise _invalid_asset_id("asset_id must be 100 characters or fewer.")
    if not ASSET_ID_PATTERN.match(asset_id):
        raise _invalid_asset_id("asset_id may only contain letters, numbers, underscore, dash, dot, and colon.")
    return asset_id


def return_or_raise(result: dict) -> dict:
    result_status = result.get("status")
    if result_status == "invalid_input":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=result)
    if result_status == "unavailable":
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=result)
    return result


# ---------------------------------------------------------------------
# Health & model card
# ---------------------------------------------------------------------

@app.get("/health")
def health_check():
    card = waveform_analyzer.model_card()
    return {
        "status": "ok" if waveform_analyzer.ready else "degraded",
        "api_version": API_VERSION,
        "model_loaded": waveform_analyzer.bundle is not None,
        "model_ready": waveform_analyzer.ready,
        "model_version": card["model_version"] if card else None,
        "release_ready": card["release_ready"] if card else None,
        "running_unreleased_model": bool(card and not card["release_ready"] and waveform_analyzer.ready),
        "supported_modes": ["1_csv_batch_upload", "2_live_waveform_stream", "3_single_rms_reading"],
        "required_asset_fields": ["v_base", "i_base"],
        "validation": {
            "max_upload_size_mb": MAX_UPLOAD_SIZE_BYTES // (1024 * 1024),
            "max_live_samples": MAX_LIVE_SAMPLES,
            "asset_id_pattern": ASSET_ID_PATTERN.pattern,
        },
    }


@app.get("/api/v1/ai/model-card")
def model_card():
    card = waveform_analyzer.model_card()
    if card is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail={"status": "unavailable", "error_code": "MODEL_BUNDLE_NOT_LOADED"})
    return card


# ---------------------------------------------------------------------
# Mode 1: Historical CSV Batch Upload
# Plain `def`: FastAPI runs it in a worker thread, so a heavy file does not
# block /health or other requests (it was `async def` before).
# ---------------------------------------------------------------------

@app.post("/api/v1/ai/waveform-analyze")
def analyze_waveform_file(
    file: UploadFile = File(...),
    v_base: float = Form(..., gt=0.0, allow_inf_nan=False),
    i_base: float = Form(..., gt=0.0, allow_inf_nan=False),
    sampling_rate_hz: Optional[float] = Form(None, gt=0.0, le=MAX_SAMPLING_RATE_HZ, allow_inf_nan=False),
    asset_id: str = Form("TL_1"),
):
    asset_id = validate_asset_id(asset_id)

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"status": "invalid_input", "execution_mode": "real",
                    "error_code": "INVALID_FILE_TYPE", "error": "Only CSV files are accepted."},
        )

    content = file.file.read(MAX_UPLOAD_SIZE_BYTES + 1)

    if len(content) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail={"status": "invalid_input", "execution_mode": "real",
                    "error_code": "FILE_TOO_LARGE", "error": "Maximum CSV upload size is 10 MB."},
        )
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"status": "invalid_input", "execution_mode": "real",
                    "error_code": "EMPTY_FILE", "error": "The uploaded CSV file is empty."},
        )

    result = waveform_analyzer.analyze_csv_bytes(
        content, v_base=v_base, i_base=i_base, sampling_rate_hz=sampling_rate_hz, asset_id=asset_id,
    )
    return return_or_raise(result)


# ---------------------------------------------------------------------
# Mode 2: Live Waveform Stream (batches pushed by a gateway)
# ---------------------------------------------------------------------

@app.post("/api/v1/ai/waveform-stream")
def analyze_live_stream(payload: LiveWaveformPayload):
    df = pd.DataFrame([sample.model_dump() for sample in payload.samples])
    result = waveform_analyzer.analyze_dataframe(
        df, v_base=payload.v_base, i_base=payload.i_base,
        sampling_rate_hz=payload.sampling_rate_hz, asset_id=payload.asset_id,
    )
    return return_or_raise(result)


# ---------------------------------------------------------------------
# Mode 3: Single Pre-Computed RMS Reading
# ---------------------------------------------------------------------

@app.post("/api/v1/ai/predict-single")
def predict_single_rms(payload: SingleRMSPayload):
    result = waveform_analyzer.predict_single_rms(
        payload.va_rms, payload.vb_rms, payload.vc_rms,
        payload.ia_rms, payload.ib_rms, payload.ic_rms,
        payload.i0_rms,
        v_base=payload.v_base, i_base=payload.i_base, asset_id=payload.asset_id,
    )
    return return_or_raise(result)
