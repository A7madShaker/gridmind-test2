"""
GridMind waveform inference service (model contract v3).

Pipeline per 1-cycle window:
  validate -> RMS -> per-unit (asset bases) -> 16 features -> out-of-range guard
  -> detection model -> (if fault) classification model -> ground-current physics check
  -> consolidate consecutive fault windows into incidents.

Contract with the training script (train_gridmind_v3.py):
  * feature names/order == FEATURE_COLS
  * features are in per-unit of the asset's own v_base / i_base (base_policy
    "per_asset_required"); there is NO global base, so callers must send both.
  * one window == one fundamental cycle at the caller's sampling rate.
"""
from __future__ import annotations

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

FEATURE_COLS = [
    "va_rms", "vb_rms", "vc_rms",
    "ia_rms", "ib_rms", "ic_rms",
    "i0_rms",
    "va_ratio", "vb_ratio", "vc_ratio",
    "ia_ratio", "ib_ratio", "ic_ratio",
    "i0_ratio",
    "v_imbalance", "i_imbalance",
]

SUPPORTED_BUNDLE_POLICY = "per_asset_required"
MAX_DATAFRAME_ROWS = 2_000_000
MIN_SAMPLES_PER_CYCLE = 16      # below this an RMS over one cycle is not meaningful
MAX_SAMPLES_PER_CYCLE = 4096
RANGE_TOLERANCE = 0.05          # 5 % of the training range width on each side

FAMILY_OF = {1: "NORMAL", 2: "LLL", 3: "LLG", 4: "LLG", 5: "LLG",
             6: "LL", 7: "LL", 8: "LL", 9: "LG", 10: "LG", 11: "LG"}
SEVERITY_BASE = {"critical": 70.0, "high": 50.0, "medium": 30.0, "none": 0.0}


def _error(status: str, code: str, message: str, **extra) -> dict:
    return {"status": status, "execution_mode": "real", "error_code": code, "error": message, **extra}


# ---------------------------------------------------------------------------
# Features (identical math to the training script)
# ---------------------------------------------------------------------------
def build_feature_dict_from_rms(
    va_rms: float, vb_rms: float, vc_rms: float,
    ia_rms: float, ib_rms: float, ic_rms: float,
    i0_rms: float,
    *,
    v_base: float,
    i_base: float,
) -> dict:
    """
    The exact 16 features the models expect, in per-unit of the asset bases.

    i0_rms is the RMS of the residual current (Ia + Ib + Ic), i.e. 3*I0, not I0.
    """
    va, vb, vc = va_rms / v_base, vb_rms / v_base, vc_rms / v_base
    ia, ib, ic = ia_rms / i_base, ib_rms / i_base, ic_rms / i_base
    i0 = i0_rms / i_base
    v_mean = (va + vb + vc) / 3.0 + 1e-6
    i_mean = (ia + ib + ic) / 3.0 + 1e-6
    return {
        "va_rms": float(va), "vb_rms": float(vb), "vc_rms": float(vc),
        "ia_rms": float(ia), "ib_rms": float(ib), "ic_rms": float(ic),
        "i0_rms": float(i0),
        "va_ratio": float(va / v_mean), "vb_ratio": float(vb / v_mean), "vc_ratio": float(vc / v_mean),
        "ia_ratio": float(ia / i_mean), "ib_ratio": float(ib / i_mean), "ic_ratio": float(ic / i_mean),
        "i0_ratio": float(i0 / i_mean),
        "v_imbalance": float((max(va, vb, vc) - min(va, vb, vc)) / v_mean),
        "i_imbalance": float((max(ia, ib, ic) - min(ia, ib, ic)) / i_mean),
    }


def window_rms(window_array: np.ndarray) -> dict:
    """RMS of one window. Column order = REQUIRED_COLUMNS."""
    rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
    ia, ib, ic = window_array[:, 3], window_array[:, 4], window_array[:, 5]
    return {
        "va_rms": rms(window_array[:, 0]), "vb_rms": rms(window_array[:, 1]), "vc_rms": rms(window_array[:, 2]),
        "ia_rms": rms(ia), "ib_rms": rms(ib), "ic_rms": rms(ic),
        "i0_rms": rms(ia + ib + ic),
    }


def compute_window_features(window_array: np.ndarray, *, v_base: float, i_base: float) -> dict:
    return build_feature_dict_from_rms(**window_rms(window_array), v_base=v_base, i_base=i_base)


def validate_waveform_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame | None, dict | None]:
    """Rejects malformed CSV/live data before it can reach the model."""
    if df.empty:
        return None, _error("invalid_input", "EMPTY_DATASET", "The waveform dataset is empty.")

    if len(df) > MAX_DATAFRAME_ROWS:
        return None, _error("invalid_input", "TOO_MANY_ROWS",
                            f"Maximum supported waveform length is {MAX_DATAFRAME_ROWS} rows, got {len(df)}.")

    df = df.rename(columns=lambda c: str(c).replace("﻿", "").strip())
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return None, _error("invalid_input", "MISSING_COLUMNS",
                            f"Missing required columns: {missing}. Expected waveform samples, not SCADA RMS logs.",
                            missing_columns=missing, required_columns=REQUIRED_COLUMNS)

    numeric_df = df[REQUIRED_COLUMNS].apply(pd.to_numeric, errors="coerce")
    invalid_numeric_mask = numeric_df.isna()
    if invalid_numeric_mask.any().any():
        return None, _error("invalid_input", "NON_NUMERIC_OR_MISSING_VALUES",
                            "Waveform columns must contain finite numeric values without missing cells.",
                            invalid_columns=[c for c in REQUIRED_COLUMNS if invalid_numeric_mask[c].any()])

    values = numeric_df.to_numpy(dtype=np.float64)
    finite_mask = np.isfinite(values)
    if not finite_mask.all():
        cols = sorted({REQUIRED_COLUMNS[i] for i in np.where(~finite_mask)[1]})
        return None, _error("invalid_input", "NON_FINITE_VALUES", "NaN and Infinity are not accepted.",
                            invalid_columns=cols)

    return numeric_df, None


def _validate_bases(v_base, i_base) -> dict | None:
    for name, value in (("v_base", v_base), ("i_base", i_base)):
        if value is None or not np.isfinite(value) or value <= 0:
            return _error("invalid_input", "INVALID_ASSET_BASE",
                          f"{name} must be a positive finite number (the asset's normal-operation phase RMS).")
    return None


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------
class WaveformFaultAnalyzer:
    def __init__(self, bundle_path: str = "models/gridmind_waveform_bundle.joblib",
                 allow_unreleased: bool | None = None):
        self.bundle_path = bundle_path
        self.allow_unreleased = (
            os.getenv("ALLOW_UNRELEASED_MODEL", "false").lower() == "true"
            if allow_unreleased is None else allow_unreleased
        )
        self.bundle = None
        self.load_error = None
        if os.path.exists(bundle_path):
            try:
                self.bundle = joblib.load(bundle_path)   # trusted, version-controlled file only
            except Exception as exc:                       # noqa: BLE001 - reported via /health
                self.load_error = f"{type(exc).__name__}: {exc}"
        self._config_error = self._check_bundle()
        self._unverified_phase = set((self.bundle or {}).get("unverified_phase_families", ["LG"]))

    # -- bundle checks (run once at start-up) ---------------------------------
    def _check_bundle(self) -> dict | None:
        if self.bundle is None:
            return _error("unavailable", "MODEL_BUNDLE_NOT_LOADED",
                          self.load_error or f"Model artifact not found at {self.bundle_path}.")
        required = ["detection_model", "classification_model", "feature_cols", "fault_labels", "model_version",
                    "base_policy", "window_cycles", "f0_hz", "window_size", "feature_ranges",
                    "i0_ground_threshold_pu", "release_ready", "healthy_label"]
        missing = [k for k in required if k not in self.bundle]
        if missing:
            return _error("unavailable", "INVALID_MODEL_BUNDLE",
                          f"Model bundle is missing required keys: {missing}. This API needs a v3 bundle.",
                          missing_keys=missing)
        if self.bundle["base_policy"] != SUPPORTED_BUNDLE_POLICY:
            return _error("unavailable", "UNSUPPORTED_MODEL_CONTRACT",
                          f"Bundle base_policy={self.bundle['base_policy']!r}, expected {SUPPORTED_BUNDLE_POLICY!r}.")
        if list(self.bundle["feature_cols"]) != FEATURE_COLS:
            return _error("unavailable", "INVALID_FEATURE_CONFIGURATION",
                          "Bundle feature_cols differ from the service's feature contract.")
        if int(self.bundle["window_size"]) < MIN_SAMPLES_PER_CYCLE or int(self.bundle["window_cycles"]) != 1:
            return _error("unavailable", "INVALID_MODEL_CONFIGURATION", "Unsupported window configuration.")
        if not self.bundle["release_ready"] and not self.allow_unreleased:
            return _error("unavailable", "MODEL_NOT_RELEASE_READY",
                          "The loaded model failed its release gate. Set ALLOW_UNRELEASED_MODEL=true only for "
                          "a supervised pilot.", release_blockers=self.bundle.get("release_blockers", []))
        return None

    @property
    def ready(self) -> bool:
        return self._config_error is None

    def model_card(self) -> dict | None:
        b = self.bundle
        if b is None:
            return None
        det = b.get("metrics", {}).get("detection", {}).get("held_out_networks", {})
        cls = b.get("metrics", {}).get("classification", {}).get("held_out_networks", {})
        return {
            "model_version": b.get("model_version"),
            "release_ready": bool(b.get("release_ready")),
            "release_blockers": b.get("release_blockers", []),
            "release_advisories": b.get("release_advisories", []),
            "unverified_phase_families": sorted(self._unverified_phase),
            "evaluation": "leave-one-network-out (held-out network never seen in training)",
            "detection": {n: {k: m.get(k) for k in ("fault_recall", "false_alarm_rate", "n")} for n, m in det.items()},
            "classification": {n: {k: m.get(k) for k in ("accuracy", "macro_f1", "family_accuracy", "n")}
                               for n, m in cls.items()},
            "base_policy": b.get("base_policy"),
            "i0_ground_threshold_pu": b.get("i0_ground_threshold_pu"),
            "default_samples_per_cycle": b.get("window_size"),
            "f0_hz": b.get("f0_hz"),
        }

    # -- core inference ---------------------------------------------------------
    def _out_of_range(self, X: pd.DataFrame) -> list[list[str]]:
        ranges = self.bundle["feature_ranges"]
        lo = np.array([ranges[c][0] for c in FEATURE_COLS])
        hi = np.array([ranges[c][1] for c in FEATURE_COLS])
        tol = (hi - lo) * RANGE_TOLERANCE
        mask = (X[FEATURE_COLS].to_numpy() < lo - tol) | (X[FEATURE_COLS].to_numpy() > hi + tol)
        return [[FEATURE_COLS[j] for j in np.flatnonzero(row)] for row in mask]

    def _infer_batch(self, feats: list[dict]) -> list[dict]:
        """One predict call per model for the whole batch."""
        b = self.bundle
        X = pd.DataFrame(feats)[FEATURE_COLS]
        det_proba = b["detection_model"].predict_proba(X)
        det_classes = b["detection_model"].classes_
        det_pred = det_classes[np.argmax(det_proba, axis=1)]
        healthy = int(b["healthy_label"])

        fault_idx = np.flatnonzero(det_pred != healthy)
        cls_pred, cls_conf = {}, {}
        if len(fault_idx):
            proba = b["classification_model"].predict_proba(X.iloc[fault_idx])
            classes = b["classification_model"].classes_
            for k, i in enumerate(fault_idx):
                cls_pred[i] = int(classes[np.argmax(proba[k])])
                cls_conf[i] = float(np.max(proba[k]))

        thr = b["i0_ground_threshold_pu"]
        oor = self._out_of_range(X)
        results = []
        for i, f in enumerate(feats):
            has_ground_current = bool(f["i0_rms"] > thr) if thr is not None else None
            min_v = min(f["va_rms"], f["vb_rms"], f["vc_rms"])
            common = {
                "i0_pu": round(f["i0_rms"], 4),
                "max_current_pu": round(max(f["ia_rms"], f["ib_rms"], f["ic_rms"]), 4),
                "min_voltage_pu": round(min_v, 4),
                "reliability": "out_of_range" if oor[i] else "in_range",
                "out_of_range_features": oor[i],
            }
            if i not in cls_pred:
                results.append({
                    "is_fault": False, "fault_type_id": healthy, "fault_code": "NORMAL",
                    "fault_family": "NORMAL", "fault_name": "Healthy Operation", "severity": "none",
                    "confidence": round(float(np.max(det_proba[i])), 4),
                    "physics_verified": (not has_ground_current) if has_ground_current is not None else None,
                    "priority_score": 0.0, **common,
                })
                continue
            label = cls_pred[i]
            meta = b["fault_labels"][label]
            # Bounded 0..100: severity class + depth of the worst voltage sag.
            priority = SEVERITY_BASE[meta["severity"]] + 30.0 * float(np.clip(1.0 - min_v, 0.0, 1.0))
            family = FAMILY_OF.get(label, "UNKNOWN")
            results.append({
                "is_fault": True, "fault_type_id": label, "fault_code": meta["code"],
                "fault_family": family, "fault_name": meta["name"],
                # Exact faulted phase did not generalize to unseen topologies for these families.
                "phase_identification": "unverified" if family in self._unverified_phase else "validated",
                "severity": meta["severity"],
                "confidence": round(cls_conf[i], 4),
                "detection_confidence": round(float(np.max(det_proba[i])), 4),
                "physics_verified": (meta["ground_involved"] == has_ground_current)
                if has_ground_current is not None else None,
                "priority_score": round(float(np.clip(priority, 0.0, 100.0)), 1), **common,
            })
        return results

    # -- public API ------------------------------------------------------------
    def predict_single_rms(self, va_rms, vb_rms, vc_rms, ia_rms, ib_rms, ic_rms, i0_rms,
                           *, v_base: float, i_base: float, asset_id: str = "TL_1") -> dict:
        if self._config_error:
            return self._config_error
        values = [va_rms, vb_rms, vc_rms, ia_rms, ib_rms, ic_rms, i0_rms]
        if not np.isfinite(values).all():
            return _error("invalid_input", "NON_FINITE_RMS_VALUES", "RMS inputs must be finite numeric values.")
        if any(v < 0 for v in values):
            return _error("invalid_input", "NEGATIVE_RMS_VALUE", "RMS inputs must be non-negative.")
        base_error = _validate_bases(v_base, i_base)
        if base_error:
            return base_error

        feats = build_feature_dict_from_rms(va_rms, vb_rms, vc_rms, ia_rms, ib_rms, ic_rms, i0_rms,
                                            v_base=v_base, i_base=i_base)
        prediction = self._infer_batch([feats])[0]
        if prediction["reliability"] == "out_of_range":
            summary = "uncertain"
        else:
            summary = "fault_detected" if prediction["is_fault"] else "healthy"
        return {
            "status": "success", "execution_mode": "real", "input_mode": "single_rms_reading",
            "model_version": self.bundle["model_version"], "asset_id": asset_id,
            "diagnosis_summary": summary, "result": prediction,
        }

    def analyze_csv_bytes(self, file_bytes: bytes, *, v_base: float, i_base: float,
                          sampling_rate_hz: float | None = None, asset_id: str = "TL_1") -> dict:
        if self._config_error:
            return self._config_error
        try:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig")
        except Exception as exc:   # noqa: BLE001 - surfaced as a 400
            return _error("invalid_input", "INVALID_CSV_FORMAT", f"Invalid CSV format: {exc}")
        return self.analyze_dataframe(df, v_base=v_base, i_base=i_base,
                                      sampling_rate_hz=sampling_rate_hz, asset_id=asset_id)

    def analyze_dataframe(self, df: pd.DataFrame, *, v_base: float, i_base: float,
                          sampling_rate_hz: float | None = None, asset_id: str = "TL_1") -> dict:
        if self._config_error:
            return self._config_error
        base_error = _validate_bases(v_base, i_base)
        if base_error:
            return base_error
        validated_df, validation_error = validate_waveform_dataframe(df)
        if validation_error:
            return validation_error

        f0 = float(self.bundle["f0_hz"])
        if sampling_rate_hz is None:
            spc = int(self.bundle["window_size"])
            fs = spc * f0
        else:
            if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
                return _error("invalid_input", "INVALID_SAMPLING_RATE", "sampling_rate_hz must be positive.")
            fs = float(sampling_rate_hz)
            spc = int(round(fs / f0))
        if not MIN_SAMPLES_PER_CYCLE <= spc <= MAX_SAMPLES_PER_CYCLE:
            return _error("invalid_input", "UNSUPPORTED_SAMPLING_RATE",
                          f"{spc} samples per {f0:g} Hz cycle; supported range is "
                          f"{MIN_SAMPLES_PER_CYCLE}..{MAX_SAMPLES_PER_CYCLE}.")
        step = max(1, spc // 2)

        if len(validated_df) < spc:
            return _error("invalid_input", "INSUFFICIENT_SAMPLES",
                          f"Minimum {spc} samples (one {f0:g} Hz cycle) required, got {len(validated_df)}.",
                          minimum_samples=spc, received_samples=len(validated_df))

        vals = validated_df[REQUIRED_COLUMNS].to_numpy(dtype=np.float64)
        starts = list(range(0, len(vals) - spc + 1, step))
        feats = [compute_window_features(vals[s:s + spc], v_base=v_base, i_base=i_base) for s in starts]
        windows = self._infer_batch(feats)
        for s, w in zip(starts, windows):
            w["sample_start"], w["sample_end"] = s, s + spc

        incidents = self._consolidate_incidents(windows, fs)
        n_oor = sum(1 for w in windows if w["reliability"] == "out_of_range")
        if incidents:
            overall = "fault_detected"
        elif n_oor:
            overall = "uncertain"
        else:
            overall = "healthy"

        return {
            "status": "success", "execution_mode": "real",
            "model_version": self.bundle["model_version"], "asset_id": asset_id,
            "diagnosis_summary": overall,
            "sampling_rate_hz": fs, "samples_per_window": spc,
            "total_samples": len(validated_df),
            "total_windows_analyzed": len(windows),
            "fault_windows_count": sum(1 for w in windows if w["is_fault"]),
            "out_of_range_windows_count": n_oor,
            "detected_incidents_count": len(incidents),
            "incidents": incidents,
        }

    @staticmethod
    def _consolidate_incidents(windows: list, fs: float) -> list:
        incidents, current = [], None
        ms = lambda n: round(n * 1000.0 / fs, 2)
        for w in windows:
            if not w["is_fault"]:
                if current:
                    incidents.append(current)
                    current = None
                continue
            if current and current["fault_code"] == w["fault_code"]:
                current["sample_end"] = w["sample_end"]
                current["window_count"] += 1
                current["duration_ms"] = ms(current["sample_end"] - current["sample_start"])
                current["peak_current_pu"] = max(current["peak_current_pu"], w["max_current_pu"])
                current["peak_i0_pu"] = max(current["peak_i0_pu"], w["i0_pu"])
                current["min_voltage_pu"] = min(current["min_voltage_pu"], w["min_voltage_pu"])
                current["priority_score"] = max(current["priority_score"], w["priority_score"])
                current["confidence"] = max(current["confidence"], w["confidence"])
                if w["physics_verified"] is False:
                    current["physics_verified"] = False
                if w["reliability"] == "out_of_range":
                    current["reliability"] = "out_of_range"
            else:
                if current:
                    incidents.append(current)
                current = {
                    "incident_id": None,
                    "fault_code": w["fault_code"], "fault_family": w["fault_family"],
                    "phase_identification": w["phase_identification"],
                    "fault_name": w["fault_name"], "severity": w["severity"],
                    "sample_start": w["sample_start"], "sample_end": w["sample_end"],
                    "window_count": 1, "duration_ms": ms(w["sample_end"] - w["sample_start"]),
                    "confidence": w["confidence"], "physics_verified": w["physics_verified"],
                    "peak_current_pu": w["max_current_pu"], "peak_i0_pu": w["i0_pu"],
                    "min_voltage_pu": w["min_voltage_pu"],
                    "priority_score": w["priority_score"], "reliability": w["reliability"],
                }
        if current:
            incidents.append(current)
        for k, inc in enumerate(incidents, 1):          # ids follow time order
            inc["incident_id"] = f"INC-{k:03d}"
        incidents.sort(key=lambda item: item["priority_score"], reverse=True)
        return incidents
