import io
import os

import joblib
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "voltage_phase_a",
    "voltage_phase_b",
    "voltage_phase_c",
    "current_phase_a",
    "current_phase_b",
    "current_phase_c",
]

MAX_DATAFRAME_ROWS = 2_000_000


def build_feature_dict_from_rms(
    va_rms: float,
    vb_rms: float,
    vc_rms: float,
    ia_rms: float,
    ib_rms: float,
    ic_rms: float,
    i0_rms: float,
) -> dict:
    """
    Builds the exact 16-feature dictionary expected by the trained models.

    Important:
    Do not rename, remove, or reorder these feature names unless the model is
    retrained and the bundle feature_cols are updated accordingly.

    Note:
    i0_rms is kept for model compatibility. In the current model, it represents
    the RMS of residual current calculated from (Ia + Ib + Ic), not the classical
    symmetrical-component I0 divided by 3.
    """
    v_mean = (va_rms + vb_rms + vc_rms) / 3.0 + 1e-6
    i_mean = (ia_rms + ib_rms + ic_rms) / 3.0 + 1e-6

    return {
        "va_rms": float(va_rms),
        "vb_rms": float(vb_rms),
        "vc_rms": float(vc_rms),
        "ia_rms": float(ia_rms),
        "ib_rms": float(ib_rms),
        "ic_rms": float(ic_rms),
        "i0_rms": float(i0_rms),
        "va_ratio": float(va_rms / v_mean),
        "vb_ratio": float(vb_rms / v_mean),
        "vc_ratio": float(vc_rms / v_mean),
        "ia_ratio": float(ia_rms / i_mean),
        "ib_ratio": float(ib_rms / i_mean),
        "ic_ratio": float(ic_rms / i_mean),
        "i0_ratio": float(i0_rms / i_mean),
        "v_imbalance": float(
            (max(va_rms, vb_rms, vc_rms) - min(va_rms, vb_rms, vc_rms))
            / v_mean
        ),
        "i_imbalance": float(
            (max(ia_rms, ib_rms, ic_rms) - min(ia_rms, ib_rms, ic_rms))
            / i_mean
        ),
    }


def compute_window_features(window_array: np.ndarray) -> dict:
    """
    Extracts RMS, residual current RMS, and normalized ratios from a waveform window.

    Expected column order:
    0 voltage_phase_a
    1 voltage_phase_b
    2 voltage_phase_c
    3 current_phase_a
    4 current_phase_b
    5 current_phase_c
    """
    va = window_array[:, 0]
    vb = window_array[:, 1]
    vc = window_array[:, 2]

    ia = window_array[:, 3]
    ib = window_array[:, 4]
    ic = window_array[:, 5]

    va_rms = float(np.sqrt(np.mean(va ** 2)))
    vb_rms = float(np.sqrt(np.mean(vb ** 2)))
    vc_rms = float(np.sqrt(np.mean(vc ** 2)))

    ia_rms = float(np.sqrt(np.mean(ia ** 2)))
    ib_rms = float(np.sqrt(np.mean(ib ** 2)))
    ic_rms = float(np.sqrt(np.mean(ic ** 2)))

    # Kept as i0_rms for model compatibility.
    # This is residual current RMS from Ia + Ib + Ic.
    i0_rms = float(np.sqrt(np.mean((ia + ib + ic) ** 2)))

    return build_feature_dict_from_rms(
        va_rms=va_rms,
        vb_rms=vb_rms,
        vc_rms=vc_rms,
        ia_rms=ia_rms,
        ib_rms=ib_rms,
        ic_rms=ic_rms,
        i0_rms=i0_rms,
    )


def validate_waveform_dataframe(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame | None, dict | None]:
    """
    Validates waveform input before model inference.

    This prevents malformed CSV/live data from reaching the ML model and
    producing outputs that look valid but are not trustworthy.
    """
    if df.empty:
        return None, {
            "status": "invalid_input",
            "execution_mode": "real",
            "error_code": "EMPTY_DATASET",
            "error": "The waveform dataset is empty.",
        }

    if len(df) > MAX_DATAFRAME_ROWS:
        return None, {
            "status": "invalid_input",
            "execution_mode": "real",
            "error_code": "TOO_MANY_ROWS",
            "error": (
                f"Maximum supported waveform length is "
                f"{MAX_DATAFRAME_ROWS} rows, got {len(df)}."
            ),
        }

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        return None, {
            "status": "invalid_input",
            "execution_mode": "real",
            "error_code": "MISSING_COLUMNS",
            "error": (
                f"Missing required columns: {missing}. "
                "Expected waveform samples, not SCADA RMS logs."
            ),
            "missing_columns": missing,
            "required_columns": REQUIRED_COLUMNS,
        }

    numeric_df = df[REQUIRED_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce",
    )

    invalid_numeric_mask = numeric_df.isna()

    if invalid_numeric_mask.any().any():
        invalid_columns = [
            column
            for column in REQUIRED_COLUMNS
            if invalid_numeric_mask[column].any()
        ]

        return None, {
            "status": "invalid_input",
            "execution_mode": "real",
            "error_code": "NON_NUMERIC_OR_MISSING_VALUES",
            "error": (
                "Waveform columns must contain finite numeric values "
                "without missing cells."
            ),
            "invalid_columns": invalid_columns,
        }

    values = numeric_df.to_numpy(dtype=np.float64)
    finite_mask = np.isfinite(values)

    if not finite_mask.all():
        invalid_column_indices = np.where(~finite_mask)[1]
        invalid_columns = sorted(
            {
                REQUIRED_COLUMNS[index]
                for index in invalid_column_indices
            }
        )

        return None, {
            "status": "invalid_input",
            "execution_mode": "real",
            "error_code": "NON_FINITE_VALUES",
            "error": "NaN and Infinity are not accepted.",
            "invalid_columns": invalid_columns,
        }

    return numeric_df, None


class WaveformFaultAnalyzer:
    def __init__(
        self,
        bundle_path: str = "models/gridmind_waveform_bundle.joblib",
    ):
        self.bundle_path = bundle_path
        self.bundle = None

        if os.path.exists(bundle_path):
            self.bundle = joblib.load(bundle_path)

    def _validate_bundle_configuration(self) -> dict | None:
        if self.bundle is None:
            return {
                "status": "unavailable",
                "execution_mode": "real",
                "error_code": "MODEL_BUNDLE_NOT_LOADED",
                "error": f"Model artifact not found at {self.bundle_path}.",
            }

        required_keys = [
            "detection_model",
            "classification_model",
            "feature_cols",
            "fault_labels",
            "window_size",
            "step_size",
            "model_version",
        ]

        missing_keys = [
            key
            for key in required_keys
            if key not in self.bundle
        ]

        if missing_keys:
            return {
                "status": "unavailable",
                "execution_mode": "real",
                "error_code": "INVALID_MODEL_BUNDLE",
                "error": (
                    "Model bundle is missing required keys: "
                    f"{missing_keys}."
                ),
                "missing_keys": missing_keys,
            }

        feature_cols = self.bundle["feature_cols"]
        missing_features = [
            feature
            for feature in feature_cols
            if feature not in build_feature_dict_from_rms(
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                0.0,
            )
        ]

        if missing_features:
            return {
                "status": "unavailable",
                "execution_mode": "real",
                "error_code": "INVALID_FEATURE_CONFIGURATION",
                "error": (
                    "Model feature_cols contains unsupported features: "
                    f"{missing_features}."
                ),
                "missing_features": missing_features,
            }

        window_size = int(self.bundle["window_size"])
        step_size = int(self.bundle["step_size"])

        if window_size <= 0 or step_size <= 0:
            return {
                "status": "unavailable",
                "execution_mode": "real",
                "error_code": "INVALID_MODEL_CONFIGURATION",
                "error": (
                    "Model window_size and step_size must be positive integers."
                ),
            }

        return None

    def _infer_single_feature_row(self, feats: dict) -> dict:
        det_model = self.bundle["detection_model"]
        cls_model = self.bundle["classification_model"]
        feature_cols = self.bundle["feature_cols"]
        fault_labels = self.bundle["fault_labels"]

        X = pd.DataFrame([feats])[feature_cols]

        det_pred = int(det_model.predict(X)[0])
        det_prob = float(np.max(det_model.predict_proba(X)[0]))

        # Current bundle convention:
        # detection prediction 1 means healthy operation.
        # This should be moved to explicit bundle metadata in a future phase.
        if det_pred == 1:
            return {
                "is_fault": False,
                "fault_type_id": 1,
                "fault_code": "NORMAL",
                "fault_name": "Healthy Operation",
                "severity": "none",
                "confidence": round(det_prob, 4),
                "physics_verified": True,
                "i0_rms": round(feats["i0_rms"], 2),
                "max_current_rms": round(
                    max(
                        feats["ia_rms"],
                        feats["ib_rms"],
                        feats["ic_rms"],
                    ),
                    2,
                ),
                "priority_score": 0.0,
            }

        cls_pred = int(cls_model.predict(X)[0])
        cls_prob = float(np.max(cls_model.predict_proba(X)[0]))

        meta = fault_labels[cls_pred]

        # Temporary baseline:
        # 25.0 is a fixed residual-current threshold.
        # This must become asset-specific in the Asset Registry phase.
        has_ground_current = feats["i0_rms"] > 25.0
        physics_verified = bool(
            meta["ground_involved"] == has_ground_current
        )

        max_i = max(
            feats["ia_rms"],
            feats["ib_rms"],
            feats["ic_rms"],
        )

        # Temporary baseline:
        # 132.0 is treated as a fixed current base in the current model.
        # This must become rated_current_a from asset metadata.
        priority_score = round(
            (max_i / 132.0) * 50
            + (feats["i0_rms"] / 132.0) * 30,
            1,
        )

        return {
            "is_fault": True,
            "fault_type_id": cls_pred,
            "fault_code": meta["code"],
            "fault_name": meta["name"],
            "severity": meta["severity"],
            "confidence": round(cls_prob, 4),
            "physics_verified": physics_verified,
            "i0_rms": round(feats["i0_rms"], 2),
            "max_current_rms": round(max_i, 2),
            "priority_score": priority_score,
        }

    def predict_single_rms(
        self,
        va_rms: float,
        vb_rms: float,
        vc_rms: float,
        ia_rms: float,
        ib_rms: float,
        ic_rms: float,
        i0_rms: float,
        asset_id: str = "TL_1",
    ) -> dict:
        bundle_error = self._validate_bundle_configuration()

        if bundle_error:
            return bundle_error

        rms_values = [
            va_rms,
            vb_rms,
            vc_rms,
            ia_rms,
            ib_rms,
            ic_rms,
            i0_rms,
        ]

        if not np.isfinite(rms_values).all():
            return {
                "status": "invalid_input",
                "execution_mode": "real",
                "error_code": "NON_FINITE_RMS_VALUES",
                "error": "RMS inputs must be finite numeric values.",
            }

        if any(value < 0 for value in rms_values):
            return {
                "status": "invalid_input",
                "execution_mode": "real",
                "error_code": "NEGATIVE_RMS_VALUE",
                "error": "RMS inputs must be non-negative.",
            }

        feats = build_feature_dict_from_rms(
            va_rms=va_rms,
            vb_rms=vb_rms,
            vc_rms=vc_rms,
            ia_rms=ia_rms,
            ib_rms=ib_rms,
            ic_rms=ic_rms,
            i0_rms=i0_rms,
        )

        prediction = self._infer_single_feature_row(feats)

        return {
            "status": "success",
            "execution_mode": "real",
            "input_mode": "single_rms_reading",
            "model_version": self.bundle["model_version"],
            "asset_id": asset_id,
            "diagnosis_summary": (
                "fault_detected"
                if prediction["is_fault"]
                else "healthy"
            ),
            "result": prediction,
        }

    def analyze_csv_bytes(
        self,
        file_bytes: bytes,
        asset_id: str = "TL_1",
    ) -> dict:
        bundle_error = self._validate_bundle_configuration()

        if bundle_error:
            return bundle_error

        try:
            df = pd.read_csv(io.BytesIO(file_bytes))
        except Exception as exc:
            return {
                "status": "invalid_input",
                "execution_mode": "real",
                "error_code": "INVALID_CSV_FORMAT",
                "error": f"Invalid CSV format: {exc}",
            }

        return self.analyze_dataframe(
            df,
            asset_id=asset_id,
        )

    def analyze_dataframe(
        self,
        df: pd.DataFrame,
        asset_id: str = "TL_1",
    ) -> dict:
        bundle_error = self._validate_bundle_configuration()

        if bundle_error:
            return bundle_error

        validated_df, validation_error = validate_waveform_dataframe(df)

        if validation_error:
            return validation_error

        df = validated_df

        window_size = int(self.bundle["window_size"])
        step_size = int(self.bundle["step_size"])

        if len(df) < window_size:
            return {
                "status": "invalid_input",
                "execution_mode": "real",
                "error_code": "INSUFFICIENT_SAMPLES",
                "error": (
                    f"Minimum {window_size} samples "
                    f"(1 cycle at 50Hz in the current model configuration) "
                    f"required, got {len(df)}."
                ),
                "minimum_samples": window_size,
                "received_samples": len(df),
            }

        vals = df[REQUIRED_COLUMNS].to_numpy(dtype=np.float64)
        window_results = []

        for start in range(
            0,
            len(vals) - window_size + 1,
            step_size,
        ):
            end = start + window_size

            feats = compute_window_features(
                vals[start:end]
            )

            res = self._infer_single_feature_row(feats)
            res["sample_start"] = start
            res["sample_end"] = end

            window_results.append(res)

        incidents = self._consolidate_incidents(window_results)
        overall_status = "fault_detected" if incidents else "healthy"

        return {
            "status": "success",
            "execution_mode": "real",
            "model_version": self.bundle["model_version"],
            "asset_id": asset_id,
            "diagnosis_summary": overall_status,
            "total_samples": len(df),
            "total_windows_analyzed": len(window_results),
            "fault_windows_count": sum(
                1
                for window in window_results
                if window["is_fault"]
            ),
            "detected_incidents_count": len(incidents),
            "incidents": incidents,
        }

    def _consolidate_incidents(self, windows: list) -> list:
        incidents = []
        current = None

        for window in windows:
            if not window["is_fault"]:
                if current:
                    incidents.append(current)
                    current = None

                continue

            if (
                current
                and current["fault_code"] == window["fault_code"]
            ):
                current["sample_end"] = window["sample_end"]
                current["window_count"] += 1
                current["duration_ms"] = round(
                    (
                        current["sample_end"]
                        - current["sample_start"]
                    )
                    * 0.12,
                    2,
                )
                current["peak_current_rms"] = max(
                    current["peak_current_rms"],
                    window["max_current_rms"],
                )
                current["peak_i0_rms"] = max(
                    current["peak_i0_rms"],
                    window["i0_rms"],
                )
                current["priority_score"] = max(
                    current["priority_score"],
                    window["priority_score"],
                )
                current["confidence"] = max(
                    current["confidence"],
                    window["confidence"],
                )
                current["physics_verified"] = (
                    current["physics_verified"]
                    and window["physics_verified"]
                )

            else:
                if current:
                    incidents.append(current)

                current = {
                    "incident_id": f"INC-{len(incidents) + 1:03d}",
                    "fault_code": window["fault_code"],
                    "fault_name": window["fault_name"],
                    "severity": window["severity"],
                    "sample_start": window["sample_start"],
                    "sample_end": window["sample_end"],
                    "window_count": 1,
                    "duration_ms": round(
                        (
                            window["sample_end"]
                            - window["sample_start"]
                        )
                        * 0.12,
                        2,
                    ),
                    "confidence": window["confidence"],
                    "physics_verified": window["physics_verified"],
                    "peak_current_rms": window["max_current_rms"],
                    "peak_i0_rms": window["i0_rms"],
                    "priority_score": window["priority_score"],
                }

        if current:
            incidents.append(current)

        incidents.sort(
            key=lambda item: item["priority_score"],
            reverse=True,
        )

        return incidents