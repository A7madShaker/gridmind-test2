import os
import re
from typing import Annotated, List

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from services.waveform_service import WaveformFaultAnalyzer


app = FastAPI(
    title="GridMind Waveform AI Service",
    version="1.2.0",
)


# ---------------------------------------------------------------------
# Runtime configuration
# ---------------------------------------------------------------------

MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024
MAX_LIVE_SAMPLES = 100_000

ASSET_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]+$")

# Production recommendation:
# Set CORS_ALLOWED_ORIGINS=https://your-dashboard-domain.com
# For local/dev, default keeps it open.
cors_origins_raw = os.getenv("CORS_ALLOWED_ORIGINS", "*")
allowed_origins = [
    origin.strip()
    for origin in cors_origins_raw.split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False if allowed_origins == ["*"] else True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


waveform_analyzer = WaveformFaultAnalyzer(
    bundle_path="models/gridmind_waveform_bundle.joblib"
)


# ---------------------------------------------------------------------
# Pydantic constrained types
# ---------------------------------------------------------------------

FiniteWaveformValue = Annotated[
    float,
    Field(allow_inf_nan=False),
]

NonNegativeRMSValue = Annotated[
    float,
    Field(ge=0.0, allow_inf_nan=False),
]

AssetIdValue = Annotated[
    str,
    Field(
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_.:-]+$",
    ),
]


# ---------------------------------------------------------------------
# Schemas: Mode 2 Live Waveform Stream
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
    samples: Annotated[
        List[WaveformSample],
        Field(min_length=1, max_length=MAX_LIVE_SAMPLES),
    ]


# ---------------------------------------------------------------------
# Schema: Mode 3 Single Pre-computed RMS Reading
# ---------------------------------------------------------------------

class SingleRMSPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: AssetIdValue = "TL_1"

    va_rms: NonNegativeRMSValue
    vb_rms: NonNegativeRMSValue
    vc_rms: NonNegativeRMSValue

    ia_rms: NonNegativeRMSValue
    ib_rms: NonNegativeRMSValue
    ic_rms: NonNegativeRMSValue

    # Important:
    # This is required intentionally.
    # Missing residual-current measurement must not be silently interpreted as 0.0.
    i0_rms: NonNegativeRMSValue


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def validate_asset_id(asset_id: str) -> str:
    if not asset_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "status": "invalid_input",
                "execution_mode": "real",
                "error_code": "INVALID_ASSET_ID",
                "error": "asset_id must not be empty.",
            },
        )

    if len(asset_id) > 100:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "status": "invalid_input",
                "execution_mode": "real",
                "error_code": "INVALID_ASSET_ID",
                "error": "asset_id must be 100 characters or fewer.",
            },
        )

    if not ASSET_ID_PATTERN.match(asset_id):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "status": "invalid_input",
                "execution_mode": "real",
                "error_code": "INVALID_ASSET_ID",
                "error": (
                    "asset_id may only contain letters, numbers, underscore, "
                    "dash, dot, and colon."
                ),
            },
        )

    return asset_id


def return_or_raise(result: dict) -> dict:
    result_status = result.get("status")

    if result_status == "invalid_input":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result,
        )

    if result_status == "unavailable":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=result,
        )

    return result


# ---------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------

@app.get("/health")
def health_check():
    bundle = waveform_analyzer.bundle

    return {
        "status": "ok",
        "model_loaded": bundle is not None,
        "model_version": bundle.get("model_version") if bundle else None,
        "supported_modes": [
            "1_csv_batch_upload",
            "2_live_waveform_stream",
            "3_single_rms_reading",
        ],
        "validation": {
            "max_upload_size_mb": MAX_UPLOAD_SIZE_BYTES // (1024 * 1024),
            "max_live_samples": MAX_LIVE_SAMPLES,
            "asset_id_pattern": ASSET_ID_PATTERN.pattern,
        },
    }


# ---------------------------------------------------------------------
# Mode 1: Historical CSV Batch Upload
# ---------------------------------------------------------------------

@app.post("/api/v1/ai/waveform-analyze")
async def analyze_waveform_file(
    file: UploadFile = File(...),
    asset_id: str = Form("TL_1"),
):
    asset_id = validate_asset_id(asset_id)

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "status": "invalid_input",
                "execution_mode": "real",
                "error_code": "INVALID_FILE_TYPE",
                "error": "Only CSV files are accepted.",
            },
        )

    content = await file.read(MAX_UPLOAD_SIZE_BYTES + 1)

    if len(content) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail={
                "status": "invalid_input",
                "execution_mode": "real",
                "error_code": "FILE_TOO_LARGE",
                "error": "Maximum CSV upload size is 10 MB.",
            },
        )

    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "status": "invalid_input",
                "execution_mode": "real",
                "error_code": "EMPTY_FILE",
                "error": "The uploaded CSV file is empty.",
            },
        )

    result = waveform_analyzer.analyze_csv_bytes(
        content,
        asset_id=asset_id,
    )

    return return_or_raise(result)


# ---------------------------------------------------------------------
# Mode 2: Live Real-Time Waveform Stream
# ---------------------------------------------------------------------

@app.post("/api/v1/ai/waveform-stream")
def analyze_live_stream(payload: LiveWaveformPayload):
    df = pd.DataFrame(
        [sample.model_dump() for sample in payload.samples]
    )

    result = waveform_analyzer.analyze_dataframe(
        df,
        asset_id=payload.asset_id,
    )

    return return_or_raise(result)


# ---------------------------------------------------------------------
# Mode 3: Single Pre-Computed RMS Reading
# ---------------------------------------------------------------------

@app.post("/api/v1/ai/predict-single")
def predict_single_rms(payload: SingleRMSPayload):
    result = waveform_analyzer.predict_single_rms(
        va_rms=payload.va_rms,
        vb_rms=payload.vb_rms,
        vc_rms=payload.vc_rms,
        ia_rms=payload.ia_rms,
        ib_rms=payload.ib_rms,
        ic_rms=payload.ic_rms,
        i0_rms=payload.i0_rms,
        asset_id=payload.asset_id,
    )

    return return_or_raise(result)