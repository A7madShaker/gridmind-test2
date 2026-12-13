"""
GridMind waveform model v3 - ONE model trained on ALL transmission-line cases (TL_1..TL_4).

Facts about the figshare dataset (Biswas et al., 2025) that this script checks on every
run, because the design depends on them (the run stops if any of them changes):
  * Files start with a UTF-8 BOM and the label column is `types` (lower-case).
  * The *_fault_detection.csv files of TL_1, TL_2 and TL_4 are strict row subsets of the
    same case's *_fault_classification.csv (1000 rows of each fault type spliced together)
    -> redundant, not used. Detection is trained from the classification files
    (label != 1 -> fault), whose segments are contiguous and unspliced.
  * TL_3_fault_classification.csv is a near-copy of TL_4_fault_classification.csv
    (21 910 / 21 999 rows identical) with 21 corrupted labels, two of them the invalid
    label 0 -> excluded as a corrupt duplicate. TL_3_fault_detection.csv is genuine TL_3
    data and is used for detection.
  * TL_2 is sampled at ~30 samples/cycle, the others at ~167. A fixed 167-sample
    window is 5.5 cycles on TL_2, so the window is ONE CYCLE of the file's own
    sampling rate (estimated from the healthy waveform), not a fixed sample count.
  * TL_3 and TL_4 are the same grid (faults at the load end vs. the source end), so
    the honest "unseen network" test holds out NETWORKS: {TL_1}, {TL_2}, {TL_3, TL_4}.

Feature contract with the API: the SAME 16 feature names in the SAME order, values in
per-unit of the asset's own bases (bundle["base_policy"] == "per_asset_required").

Usage
  python train_gridmind_v3.py --data-dir /path/to/csvs [--out bundle.joblib]
  (Kaggle: no args needed, it searches /kaggle/input recursively)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# ---------------------------------------------------------------------------
# Config (all of it is stored in the bundle)
# ---------------------------------------------------------------------------
MODEL_VERSION = "gridmind-waveform-v3.0.0"
PINNED_SKLEARN = "1.6.1"          # must equal the API's requirements.txt (pickle compat)
F0_HZ = 50.0
DEFAULT_SAMPLES_PER_CYCLE = 167   # API default when the caller gives no sampling rate
SEED = 42

# TL-3 and TL-4 share one grid (dataset description), so they form one network group.
NETWORK_OF = {"TL_1": "NET_A", "TL_2": "NET_B", "TL_3": "NET_C", "TL_4": "NET_C"}

GATE = {  # worst held-out NETWORK must pass. Tune with the team, never remove.
    "det_min_fault_recall": 0.95,
    "det_max_false_alarm_rate": 0.05,
    "cls_min_family_accuracy": 0.95,
}
# Reported but NOT blocking (team decision, 2026-12-13): exact faulted phase of an LG fault
# is not reliable on an unseen network topology (TL_4 measures behind a transformer), so the
# API labels it "unverified" instead. Raise it to a gate once field data covers that case.
ADVISORY = {"cls_min_macro_f1": 0.80}
UNVERIFIED_PHASE_FAMILIES = ["LG"]

# Field-tolerance augmentation (training folds only, never the held-out network).
# The simulated healthy state is perfectly balanced (imbalance ~0.2 %), so without this
# the trees learn "any imbalance > 0.3 % = fault" and false-alarm on real feeders.
#   v_scale / i_scale : base uncertainty (nameplate vs. actual) and load level
#   v_phase / i_phase : per-phase gain -> normal unbalance (EN 50160 allows 2 % V)
#   i0_add_pu         : residual current of unbalanced loads / CT mismatch
AUGMENT = {"copies": 8, "v_scale": (0.95, 1.05), "i_scale": (0.6, 1.4),
           "v_phase": (0.98, 1.02), "i_phase": (0.93, 1.07), "i0_add_pu": (0.0, 0.05)}

FEATURE_COLS = [
    "va_rms", "vb_rms", "vc_rms",
    "ia_rms", "ib_rms", "ic_rms",
    "i0_rms",
    "va_ratio", "vb_ratio", "vc_ratio",
    "ia_ratio", "ib_ratio", "ic_ratio",
    "i0_ratio",
    "v_imbalance", "i_imbalance",
]
WAVE_COLS = [
    "voltage_phase_a", "voltage_phase_b", "voltage_phase_c",
    "current_phase_a", "current_phase_b", "current_phase_c",
]
HEALTHY, FAULT = 1, 2
DET_LABELS = {1, 2}
CLS_LABELS = set(range(1, 12))

FAULT_LABELS = {
    1: {"code": "NORMAL", "name": "Healthy Operation", "severity": "none", "ground_involved": False},
    2: {"code": "LLL", "name": "Three-Phase Symmetrical Fault (ABC)", "severity": "critical", "ground_involved": False},
    3: {"code": "LLG_AB", "name": "Double Line-to-Ground Fault (AB-G)", "severity": "high", "ground_involved": True},
    4: {"code": "LLG_BC", "name": "Double Line-to-Ground Fault (BC-G)", "severity": "high", "ground_involved": True},
    5: {"code": "LLG_CA", "name": "Double Line-to-Ground Fault (CA-G)", "severity": "high", "ground_involved": True},
    6: {"code": "LL_AB", "name": "Line-to-Line Fault (A-B)", "severity": "high", "ground_involved": False},
    7: {"code": "LL_BC", "name": "Line-to-Line Fault (B-C)", "severity": "high", "ground_involved": False},
    8: {"code": "LL_CA", "name": "Line-to-Line Fault (C-A)", "severity": "high", "ground_involved": False},
    9: {"code": "LG_A", "name": "Single Line-to-Ground Fault (A-G)", "severity": "medium", "ground_involved": True},
    10: {"code": "LG_B", "name": "Single Line-to-Ground Fault (B-G)", "severity": "medium", "ground_involved": True},
    11: {"code": "LG_C", "name": "Single Line-to-Ground Fault (C-G)", "severity": "medium", "ground_involved": True},
}

FAMILY_OF = {2: "LLL", 3: "LLG", 4: "LLG", 5: "LLG", 6: "LL", 7: "LL", 8: "LL", 9: "LG", 10: "LG", 11: "LG"}

RF_PARAMS = dict(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                 random_state=SEED, n_jobs=-1)

FILE_RE = re.compile(r"^TL[_-]?(\d+)[_-]fault[_-](detection|classification)\.csv$", re.IGNORECASE)


class DataError(SystemExit):
    """Fatal data problem: stop loudly, never train on input we do not understand."""


def log(msg=""):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# 1. Discovery & loading
# ---------------------------------------------------------------------------
def discover(roots: list[str]) -> dict[tuple[str, str], Path]:
    found: dict[tuple[str, str], Path] = {}
    for root in roots:
        for p in sorted(Path(root).rglob("*.csv")):
            m = FILE_RE.match(p.name)
            if not m:
                continue
            key = (f"TL_{int(m.group(1))}", m.group(2).lower())
            if key in found:
                raise DataError(f"Duplicate file for {key}: {found[key]} and {p}")
            found[key] = p
    if not found:
        raise DataError(f"No TL_*_fault_*.csv files under {roots}")
    unknown = sorted({c for c, _ in found} - set(NETWORK_OF))
    if unknown:
        raise DataError(f"Cases {unknown} have no network group in NETWORK_OF; add them explicitly.")
    return dict(sorted(found.items(), key=lambda kv: (int(kv[0][0].split("_")[1]), kv[0][1])))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")          # strips the BOM
    df.columns = [c.strip() for c in df.columns]
    label_col = next((c for c in df.columns if c.lower() == "types"), None)
    missing = [c for c in WAVE_COLS if c not in df.columns] + ([] if label_col else ["types"])
    if missing:
        raise DataError(f"{path.name}: missing columns {missing}. Found: {list(df.columns)}")
    df = df.rename(columns={label_col: "label"})[WAVE_COLS + ["label"]]
    df = df.apply(pd.to_numeric, errors="coerce")
    bad = int((df["label"].isna().to_numpy()
               | (~np.isfinite(df[WAVE_COLS].to_numpy(dtype=np.float64))).any(axis=1)).sum())
    if bad:
        # Dropping rows would splice two unrelated instants into one window -> refuse.
        raise DataError(f"{path.name}: {bad} rows with NaN/Inf/non-numeric values. Clean the file first.")
    df["label"] = df["label"].astype(int)
    return df


# ---------------------------------------------------------------------------
# 2. Data audit -> deterministic inclusion policy
# ---------------------------------------------------------------------------
def isolated_flips(labels: np.ndarray) -> int:
    """Single samples whose label differs from both neighbours, which agree."""
    l = labels
    return int(np.sum((l[1:-1] != l[:-2]) & (l[:-2] == l[2:])))


def row_keys(df: pd.DataFrame) -> pd.Series:
    return pd.Series(list(map(tuple, np.round(df[WAVE_COLS].to_numpy(), 6))))


def near_identical_fraction(a: pd.DataFrame, b: pd.DataFrame) -> float:
    if len(a) != len(b):
        return 0.0
    A, B = a[WAVE_COLS].to_numpy(), b[WAVE_COLS].to_numpy()
    scale = np.abs(B).max(axis=0) + 1e-12
    return float(np.mean((np.abs(A - B) / scale).max(axis=1) < 1e-3))


def audit(files: dict, frames: dict) -> tuple[dict, dict]:
    """Returns (usage, report). usage[key] in {"use", "excluded"} with a reason."""
    report, usage = {}, {}
    for key, df in frames.items():
        allowed = CLS_LABELS if key[1] == "classification" else DET_LABELS
        labels = set(df["label"].unique())
        report[key] = {
            "file": files[key].name, "sha256": sha256(files[key]), "rows": int(len(df)),
            "labels": {int(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
            "invalid_labels": sorted(int(x) for x in labels - allowed),
            "isolated_label_flips": isolated_flips(df["label"].to_numpy()),
        }

    # Rule 1: a detection file that is a strict subset of its own case's classification file.
    for (case, kind), df in frames.items():
        cls_key = (case, "classification")
        if kind == "detection" and cls_key in frames:
            cls_rows = set(row_keys(frames[cls_key]))
            if row_keys(df).isin(cls_rows).all():
                usage[(case, kind)] = ("excluded", f"strict row subset of {files[cls_key].name}")

    # Rule 2: near-duplicate files across cases -> drop the one with label defects.
    keys = list(frames)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if a[0] == b[0] or a in usage or b in usage:
                continue
            frac = near_identical_fraction(frames[a], frames[b])
            if frac >= 0.99:
                defects = lambda k: len(report[k]["invalid_labels"]) + report[k]["isolated_label_flips"]
                if defects(a) == defects(b):
                    raise DataError(f"{files[a].name} and {files[b].name} are {frac:.2%} identical and "
                                    f"equally clean: cannot decide which one is genuine.")
                bad, good = (a, b) if defects(a) > defects(b) else (b, a)
                usage[bad] = ("excluded", f"{frac:.2%} identical to {files[good].name} but with "
                                          f"{defects(bad)} label defects (corrupt copy)")

    for key in frames:
        usage.setdefault(key, ("use", ""))
        r = report[key]
        if usage[key][0] == "use" and (r["invalid_labels"] or r["isolated_label_flips"]):
            raise DataError(f"{r['file']}: label defects {r} and no clean duplicate to replace it.")
        r["usage"], r["reason"] = usage[key]
    return usage, report


def samples_per_cycle(df: pd.DataFrame, name: str) -> int:
    """One fundamental cycle in samples, from the healthy phase-A voltage (2 methods must agree)."""
    v = df.loc[df["label"] == HEALTHY, "voltage_phase_a"].to_numpy()
    if len(v) < 200:
        raise DataError(f"{name}: too few healthy samples ({len(v)}) to estimate the sampling rate.")
    x = v - v.mean()
    z = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    zc = float(np.median(np.diff(z)))
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    fft = len(x) / (int(np.argmax(spec[1:])) + 1)
    if abs(zc - fft) / zc > 0.05:
        raise DataError(f"{name}: samples/cycle estimates disagree (zero-cross {zc:.1f}, FFT {fft:.1f}).")
    return int(round(zc))


# ---------------------------------------------------------------------------
# 3. Windows & features (same math as services/waveform_service.py)
# ---------------------------------------------------------------------------
def window_raw_rms(w: np.ndarray) -> dict:
    va, vb, vc, ia, ib, ic = (w[:, k] for k in range(6))
    rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
    return {"va": rms(va), "vb": rms(vb), "vc": rms(vc),
            "ia": rms(ia), "ib": rms(ib), "ic": rms(ic), "i0": rms(ia + ib + ic)}


def features_from_rms(r: dict, v_base: float, i_base: float) -> dict:
    va, vb, vc = r["va"] / v_base, r["vb"] / v_base, r["vc"] / v_base
    ia, ib, ic = r["ia"] / i_base, r["ib"] / i_base, r["ic"] / i_base
    i0 = r["i0"] / i_base
    v_mean = (va + vb + vc) / 3.0 + 1e-6
    i_mean = (ia + ib + ic) / 3.0 + 1e-6
    return {
        "va_rms": va, "vb_rms": vb, "vc_rms": vc,
        "ia_rms": ia, "ib_rms": ib, "ic_rms": ic,
        "i0_rms": i0,
        "va_ratio": va / v_mean, "vb_ratio": vb / v_mean, "vc_ratio": vc / v_mean,
        "ia_ratio": ia / i_mean, "ib_ratio": ib / i_mean, "ic_ratio": ic / i_mean,
        "i0_ratio": i0 / i_mean,
        "v_imbalance": (max(va, vb, vc) - min(va, vb, vc)) / v_mean,
        "i_imbalance": (max(ia, ib, ic) - min(ia, ib, ic)) / i_mean,
    }


def build_windows(df: pd.DataFrame, case: str, kind: str, spc: int) -> pd.DataFrame:
    """1-cycle windows, 50 % overlap, inside each contiguous label block only."""
    step = max(1, spc // 2)
    block = (df["label"] != df["label"].shift()).cumsum().to_numpy()
    vals, labels = df[WAVE_COLS].to_numpy(dtype=np.float64), df["label"].to_numpy()
    rows = []
    for b in np.unique(block):
        idx = np.flatnonzero(block == b)
        for pos, start in enumerate(range(0, len(idx) - spc + 1, step)):
            r = window_raw_rms(vals[idx[start]:idx[start] + spc])
            r.update(label=int(labels[idx[0]]), case=case, network=NETWORK_OF[case], source=kind, pos=pos)
            rows.append(r)
    return pd.DataFrame(rows)


def featurize(raw: pd.DataFrame, bases: dict, aug: dict | None = None) -> pd.DataFrame:
    """aug: per-window arrays from draw_augmentation(); None = clean features."""
    recs = raw[["va", "vb", "vc", "ia", "ib", "ic", "i0", "case"]].to_dict("records")
    feats = []
    for k, r in enumerate(recs):
        vb_, ib_ = bases[r["case"]]
        if aug is not None:
            r = dict(r)
            for j, ph in enumerate("abc"):
                r["v" + ph] *= aug["v_phase"][k, j]
                r["i" + ph] *= aug["i_phase"][k, j]
            r["i0"] += aug["i0_add_pu"][k] * ib_
            vb_, ib_ = vb_ / aug["v_scale"][k], ib_ / aug["i_scale"][k]
        feats.append(features_from_rms(r, vb_, ib_))
    out = pd.DataFrame(feats)[FEATURE_COLS]
    for c in ("label", "case", "network", "source", "pos"):
        out[c] = raw[c].to_numpy()
    return out


def augmented(raw: pd.DataFrame, bases: dict, seed: int) -> pd.DataFrame:
    """Original windows + AUGMENT['copies'] copies with perturbed bases (deterministic)."""
    rng = np.random.default_rng(seed)
    n = len(raw)
    parts = [featurize(raw, bases)]
    for _ in range(AUGMENT["copies"]):
        aug = {"v_scale": rng.uniform(*AUGMENT["v_scale"], n), "i_scale": rng.uniform(*AUGMENT["i_scale"], n),
               "v_phase": rng.uniform(*AUGMENT["v_phase"], (n, 3)), "i_phase": rng.uniform(*AUGMENT["i_phase"], (n, 3)),
               "i0_add_pu": rng.uniform(*AUGMENT["i0_add_pu"], n)}
        parts.append(featurize(raw, bases, aug))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# 4. Evaluation: leave-one-NETWORK-out
# ---------------------------------------------------------------------------
def rf() -> RandomForestClassifier:
    return RandomForestClassifier(**RF_PARAMS)


def score(y_true, y_pred, labels, binary=False) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    out = {
        "n": int(len(y_true)),
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(rep["macro avg"]["f1-score"]),
        "per_class": {str(k): {m: float(rep[str(k)][m]) for m in ("precision", "recall", "f1-score", "support")}
                      for k in labels if str(k) in rep},
        "confusion_labels": [int(x) for x in labels],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if binary:
        h, f = y_true == HEALTHY, y_true == FAULT
        out["false_alarm_rate"] = float(np.mean(y_pred[h] != HEALTHY)) if h.any() else None
        out["fault_recall"] = float(np.mean(y_pred[f] == FAULT)) if f.any() else None
        out["n_healthy"], out["n_fault"] = int(h.sum()), int(f.sum())
    return out


def leave_one_network_out(raw: pd.DataFrame, bases: dict, task: str, labels: list[int]) -> dict:
    res, yt_all, yp_all = {}, [], []
    for net in sorted(raw["network"].unique()):
        tr_raw, te_raw = raw[raw["network"] != net], raw[raw["network"] == net]
        if te_raw.empty or tr_raw["label"].nunique() < 2:
            continue
        tr = augmented(tr_raw, bases, SEED)
        te = featurize(te_raw, bases)
        pred = rf().fit(tr[FEATURE_COLS], tr["label"]).predict(te[FEATURE_COLS])
        res[net] = score(te["label"], pred, labels, binary=(task == "detection"))
        res[net]["cases"] = sorted(te_raw["case"].unique())
        # per case inside the held-out network
        res[net]["per_case"] = {c: score(te.loc[te["case"] == c, "label"], pred[(te["case"] == c).to_numpy()],
                                         labels, binary=(task == "detection"))
                                for c in sorted(te["case"].unique())}
        if task == "classification":   # fault family (LLL / LLG / LL / LG), phase ignored
            fam = lambda y: [FAMILY_OF[int(v)] for v in y]
            res[net]["family_accuracy"] = float(np.mean(np.array(fam(te["label"])) == np.array(fam(pred))))
        yt_all += list(te["label"]); yp_all += list(pred)
    return {"held_out_networks": res,
            "pooled": score(yt_all, yp_all, labels, binary=(task == "detection")) if yt_all else None}


def print_eval(name: str, ev: dict, binary: bool):
    log(f"\n===== {name}: leave-one-NETWORK-out =====")
    for net, m in ev["held_out_networks"].items():
        extra = (f"  fault_recall={m['fault_recall']:.3f} ({m['n_fault']})  "
                 f"false_alarm={m['false_alarm_rate']:.3f} ({m['n_healthy']} healthy windows)") if binary else ""
        if "family_accuracy" in m:
            extra = f"  family_acc={m['family_accuracy']:.3f}"
        log(f"  test={net} {m['cases']}: n={m['n']:4d} acc={m['accuracy']:.3f} macroF1={m['macro_f1']:.3f}{extra}")
    p = ev["pooled"]
    log(f"  pooled: acc={p['accuracy']:.3f} macroF1={p['macro_f1']:.3f}")
    log(f"  labels {p['confusion_labels']}\n{np.array(p['confusion_matrix'])}")


def advisories(cls: dict) -> list[str]:
    f1 = [m["macro_f1"] for m in cls["held_out_networks"].values()]
    if f1 and min(f1) < ADVISORY["cls_min_macro_f1"]:
        return [f"classification worst-network macro-F1 {min(f1):.3f} < {ADVISORY['cls_min_macro_f1']} "
                f"(exact LG phase unverified on unseen topologies)"]
    return []


def release_gate(det: dict, cls: dict) -> list[str]:
    reasons = []
    nets = det["held_out_networks"].values()
    recall = [m["fault_recall"] for m in nets if m["fault_recall"] is not None]
    fa = [m["false_alarm_rate"] for m in nets if m["false_alarm_rate"] is not None]
    f1 = [m["macro_f1"] for m in cls["held_out_networks"].values()]
    if not recall or min(recall) < GATE["det_min_fault_recall"]:
        reasons.append(f"detection worst-network fault recall {min(recall, default=None)} < {GATE['det_min_fault_recall']}")
    if not fa or max(fa) > GATE["det_max_false_alarm_rate"]:
        reasons.append(f"detection worst-network false-alarm rate {max(fa, default=None)} > {GATE['det_max_false_alarm_rate']}")
    fam = [m["family_accuracy"] for m in cls["held_out_networks"].values()]
    if not fam or min(fam) < GATE["cls_min_family_accuracy"]:
        reasons.append(f"classification worst-network family accuracy {min(fam, default=None)} < {GATE['cls_min_family_accuracy']}")
    if not f1:
        reasons.append("classification: no held-out network evaluated")
    return reasons


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", action="append", help="folder(s) holding the TL_*_fault_*.csv files")
    ap.add_argument("--out", help="output .joblib path")
    args, _ = ap.parse_known_args(argv)        # tolerates Jupyter's `-f kernel.json`

    if sklearn.__version__ != PINNED_SKLEARN:
        log(f"WARNING: scikit-learn {sklearn.__version__} != pinned {PINNED_SKLEARN}: the API cannot load "
            f"this pickle safely. Install scikit-learn=={PINNED_SKLEARN} and re-run.")

    roots = args.data_dir or ["/kaggle/input"]
    out = Path(args.out or ("/kaggle/working/gridmind_waveform_bundle.joblib"
                            if os.path.isdir("/kaggle/working") else "gridmind_waveform_bundle.joblib"))

    files = discover(roots)
    frames = {k: load_csv(p) for k, p in files.items()}
    usage, report = audit(files, frames)
    log("Data audit:")
    for k, r in report.items():
        log(f"  {r['file']:32s} rows={r['rows']:6d} {r['usage'].upper():8s} {r['reason']}")

    used = [k for k in frames if usage[k][0] == "use"]
    spc = {}
    for k in used:
        spc[k] = samples_per_cycle(frames[k], files[k].name)
        report[k]["samples_per_cycle"] = spc[k]
    log("Samples per cycle: " + ", ".join(f"{files[k].name}={v}" for k, v in spc.items()))

    raw = pd.concat([build_windows(frames[k], k[0], k[1], spc[k]) for k in used], ignore_index=True)

    # Detection data: every used file, label -> healthy / fault.
    raw_det = raw.copy()
    raw_det["label"] = np.where(raw_det["label"] == HEALTHY, HEALTHY, FAULT)
    # Classification data: fault windows of the classification files.
    raw_cls = raw[(raw["source"] == "classification") & (raw["label"] != HEALTHY)].reset_index(drop=True)

    # Per-case per-unit bases from that case's healthy windows (all used files of the case).
    bases, base_report = {}, {}
    for case in sorted(raw["case"].unique()):
        h = raw[(raw["case"] == case) & (raw["label"] == HEALTHY)]
        if h.empty:
            raise DataError(f"{case}: no healthy windows - cannot derive bases.")
        vb_, ib_ = float(h[["va", "vb", "vc"]].to_numpy().mean()), float(h[["ia", "ib", "ic"]].to_numpy().mean())
        if vb_ <= 0 or ib_ <= 0:
            raise DataError(f"{case}: non-positive base (v={vb_}, i={ib_}).")
        bases[case] = (vb_, ib_)
        base_report[case] = {"v_base": vb_, "i_base": ib_, "n_healthy_windows": int(len(h)),
                             "network": NETWORK_OF[case]}
        log(f"{case} ({NETWORK_OF[case]}): v_base={vb_:.2f}  i_base={ib_:.3f}  ({len(h)} healthy windows)")

    log("\nWindows (detection):\n" + raw_det.groupby(["network", "case"])["label"].value_counts().unstack(fill_value=0).to_string())
    log("Windows (classification):\n" + raw_cls.groupby("case")["label"].value_counts().unstack(fill_value=0).to_string())

    det_eval = leave_one_network_out(raw_det, bases, "detection", [HEALTHY, FAULT])
    print_eval("DETECTION (1=healthy, 2=fault)", det_eval, binary=True)
    cls_eval = leave_one_network_out(raw_cls, bases, "classification", sorted(FAULT_LABELS)[1:])
    print_eval("CLASSIFICATION (fault types 2..11)", cls_eval, binary=False)

    # Final models: all networks, with augmentation.
    det_train = augmented(raw_det, bases, SEED)
    cls_train = augmented(raw_cls, bases, SEED + 1)
    det_model = rf().fit(det_train[FEATURE_COLS], det_train["label"])
    cls_model = rf().fit(cls_train[FEATURE_COLS], cls_train["label"])
    # Single-threaded inference: parallel probability averaging changes the float
    # summation order (~1e-16) between runs. n_jobs=1 makes outputs bit-for-bit stable.
    det_model.n_jobs = cls_model.n_jobs = 1

    # Ground-current threshold in pu, from the field-tolerance (augmented) fault windows:
    # the clean simulation has i0 == 0 exactly for non-ground faults, which would put the
    # threshold at ~0.003 pu and trip on any real feeder's normal residual current.
    fc = cls_train
    is_gnd = fc["label"].map(lambda k: FAULT_LABELS[int(k)]["ground_involved"]).to_numpy()
    hi_non = float(np.percentile(fc.loc[~is_gnd, "i0_rms"], 99))
    lo_gnd = float(np.percentile(fc.loc[is_gnd, "i0_rms"], 1))
    separable = lo_gnd > hi_non
    thr = math.sqrt(max(hi_non, 1e-6) * lo_gnd) if separable else None
    log(f"\ni0 (pu): non-ground p99={hi_non:.4f}  ground p1={lo_gnd:.4f}  -> "
        + (f"threshold={thr:.4f}" if separable else "OVERLAP: no reliable threshold"))

    # Operating envelope for the API's out-of-range guard (augmented = field tolerance included).
    env = pd.concat([det_train[FEATURE_COLS], cls_train[FEATURE_COLS]], ignore_index=True)
    ranges = {c: [float(env[c].min()), float(env[c].max())] for c in FEATURE_COLS}

    reasons = release_gate(det_eval, cls_eval)
    if not separable:
        reasons.append("ground / non-ground i0 distributions overlap")

    bundle = {
        "model_version": MODEL_VERSION,
        # API contract
        "feature_cols": FEATURE_COLS,
        "fault_labels": FAULT_LABELS,
        "detection_model": det_model,
        "classification_model": cls_model,
        "healthy_label": HEALTHY,
        "normalization": "per_unit",
        "base_policy": "per_asset_required",
        "window_cycles": 1,
        "step_fraction": 0.5,
        "f0_hz": F0_HZ,
        "window_size": DEFAULT_SAMPLES_PER_CYCLE,          # kept for older readers
        "step_size": DEFAULT_SAMPLES_PER_CYCLE // 2,
        "i0_ground_threshold_pu": thr,
        "feature_ranges": ranges,
        # quality
        "metrics": {"detection": det_eval, "classification": cls_eval},
        "release_ready": not reasons,
        "release_blockers": reasons,
        "release_advisories": advisories(cls_eval),
        "gate": GATE,
        "advisory_thresholds": ADVISORY,
        "unverified_phase_families": UNVERIFIED_PHASE_FAMILIES,
        # provenance
        "training_case_bases": base_report,
        "provenance": {
            "data_audit": {f"{c}/{k}": r for (c, k), r in report.items()},
            "network_groups": NETWORK_OF,
            "augmentation": AUGMENT,
            "rf_params": {k: v for k, v in RF_PARAMS.items() if k != "n_jobs"},
            "seed": SEED,
            "python": platform.python_version(),
            "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out)

    summary = {
        "model_version": MODEL_VERSION,
        "release_ready": bundle["release_ready"],
        "release_blockers": reasons,
        "release_advisories": bundle["release_advisories"],
        "i0_ground_threshold_pu": thr,
        "detection_worst_network": {
            "fault_recall": min(m["fault_recall"] for m in det_eval["held_out_networks"].values()),
            "false_alarm_rate": max(m["false_alarm_rate"] for m in det_eval["held_out_networks"].values()),
        },
        "classification_worst_network_macro_f1": min(m["macro_f1"] for m in cls_eval["held_out_networks"].values()),
        "classification_worst_network_family_accuracy": min(m["family_accuracy"] for m in cls_eval["held_out_networks"].values()),
    }
    metrics_path = out.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps({**summary, "metrics": bundle["metrics"], "provenance": bundle["provenance"],
                                        "training_case_bases": base_report, "feature_ranges": ranges},
                                       indent=2, default=str))
    log(f"\nSaved bundle : {out} ({out.stat().st_size / 1024:.1f} KB)")
    log(f"Saved metrics: {metrics_path}")
    log(json.dumps(summary, indent=2, default=str))
    if reasons:
        log("\n*** NOT RELEASE-READY: do not deploy this bundle to production. ***")
    return bundle


if __name__ == "__main__":
    main()
