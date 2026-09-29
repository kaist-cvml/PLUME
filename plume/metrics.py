"""Event and field verification metrics for PLUME.

Extracted verbatim from the research tree so the public release carries no
dependency on the Aurora foundation-model package. Thresholds follow Korean
public-guidance boundaries: PM2.5 > 35 ug/m3, PM10 > 80 ug/m3.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

PM_THRESHOLDS = {"pm2p5": 35.0, "pm10": 80.0}
POLLUTANT_LABELS = {"pm2p5": "PM2.5", "pm10": "PM10"}


def binary_metrics(pred: np.ndarray, target: np.ndarray, threshold: float) -> Dict[str, object]:
    """Binary event metrics in percent, with strict finite-value filtering.

    IMPORTANT: NaN/Inf predictions must not silently become "False" events.
    NumPy would evaluate ``np.nan > threshold`` as False, which can produce
    apparently valid but misleading F1/Acc/FAR/DR while MAE/RMSE become NaN.
    This function filters non-finite prediction/target pairs first and records
    how many points were dropped.
    """
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)

    n_before = int(min(pred.size, target.size))
    if n_before == 0:
        return {
            "threshold": float(threshold),
            "n": 0,
            "n_before_finite_filter": 0,
            "n_dropped_nonfinite": 0,
            "accuracy": 0.0,
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "false_alarm_rate": 0.0,
            "detection_rate": 0.0,
            "confusion_matrix_raw": [[0, 0], [0, 0]],
        }

    pred = pred[:n_before]
    target = target[:n_before]
    finite = np.isfinite(pred) & np.isfinite(target)
    n_after = int(finite.sum())

    if n_after == 0:
        return {
            "threshold": float(threshold),
            "n": 0,
            "n_before_finite_filter": n_before,
            "n_dropped_nonfinite": n_before,
            "accuracy": 0.0,
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "false_alarm_rate": 0.0,
            "detection_rate": 0.0,
            "confusion_matrix_raw": [[0, 0], [0, 0]],
        }

    pred = pred[finite]
    target = target[finite]
    yp = pred > threshold
    yt = target > threshold
    cm = confusion_matrix(yt, yp, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    accuracy = float(np.mean(yp == yt)) * 100.0
    precision = float(precision_score(yt, yp, zero_division=0)) * 100.0
    recall = float(recall_score(yt, yp, zero_division=0)) * 100.0
    f1 = float(f1_score(yt, yp, zero_division=0)) * 100.0
    far = float(fp / (fp + tn) * 100.0) if (fp + tn) > 0 else 0.0
    dr = float(tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "n": int(n_after),
        "n_before_finite_filter": int(n_before),
        "n_dropped_nonfinite": int(n_before - n_after),
        "accuracy": round(accuracy, 4),
        "f1": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "false_alarm_rate": round(far, 4),
        "detection_rate": round(dr, 4),
        "confusion_matrix_raw": cm.astype(int).tolist(),
    }


def finalize_lead_metrics(
    lead_store: Dict[str, Dict[int, Tuple[List[np.ndarray], List[np.ndarray]]]],
    step_hours: int = 6,
    variables: Sequence[str] = ("pm2p5", "pm10"),
) -> List[Dict[str, object]]:
    """Per-lead-time MAE/RMSE/bias + event metrics. One row per (variable, lead)."""
    rows: List[Dict[str, object]] = []
    for var in variables:
        leads = lead_store.get(var, {})
        for t in sorted(leads.keys()):
            yt_list, yp_list = leads[t]
            if not yt_list:
                continue
            yt = np.concatenate(yt_list, axis=0).astype(np.float64, copy=False)
            yp = np.concatenate(yp_list, axis=0).astype(np.float64, copy=False)
            finite = np.isfinite(yt) & np.isfinite(yp)
            yt_f, yp_f = yt[finite], yp[finite]
            bm = binary_metrics(yp_f, yt_f, PM_THRESHOLDS[var])
            (tn, fp), (fn, tp) = bm["confusion_matrix_raw"]
            tn, fp, fn, tp = float(tn), float(fp), float(fn), float(tp)
            nn = tn + fp + fn + tp
            csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
            rand = (tp + fp) * (tp + fn) / nn if nn > 0 else 0.0
            ets = (tp - rand) / (tp + fp + fn - rand) if (tp + fp + fn - rand) != 0 else 0.0
            pod = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            pofd = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            corr = (float(np.corrcoef(yp_f, yt_f)[0, 1]) if yt_f.size > 2 and np.std(yp_f) > 0 and np.std(yt_f) > 0 else float("nan"))
            # Amplitude / event-conditioned diagnostics: the regression-to-mean
            # (peak-flattening / high-PM under-prediction) signature. Low p95 ratio
            # or var ratio, or large event_underprediction = the model is squashing
            # peaks toward the mean even when aggregate MAE looks fine.
            thr = PM_THRESHOLDS[var]
            if yt_f.size:
                p90o, p95o = float(np.percentile(yt_f, 90)), float(np.percentile(yt_f, 95))
                p90p, p95p = float(np.percentile(yp_f, 90)), float(np.percentile(yp_f, 95))
                var_o, var_p = float(np.var(yt_f)), float(np.var(yp_f))
                ev = (yt_f >= thr) & (yp_f < yt_f)
                event_under = float(np.mean(yt_f[ev] - yp_f[ev])) if bool(ev.any()) else 0.0
            else:
                p90o = p95o = p90p = p95p = var_o = var_p = event_under = float("nan")
            rows.append({
                "variable": POLLUTANT_LABELS.get(var, var),
                "lead_index": int(t),
                "lead_hour": int((t + 1) * int(step_hours)),
                "n": int(yt_f.size),
                "mae": round(float(np.mean(np.abs(yp_f - yt_f))), 6) if yt_f.size else float("nan"),
                "rmse": round(float(np.sqrt(np.mean((yp_f - yt_f) ** 2))), 6) if yt_f.size else float("nan"),
                "bias": round(float(np.mean(yp_f - yt_f)), 6) if yt_f.size else float("nan"),
                "corr": round(corr, 4) if corr == corr else float("nan"),
                "f1": bm["f1"],
                "accuracy": bm["accuracy"],
                "false_alarm_rate": bm["false_alarm_rate"],
                "detection_rate": bm["detection_rate"],
                "csi": round(100.0 * csi, 4),
                "ets": round(100.0 * ets, 4),
                "tss": round(100.0 * (pod - pofd), 4),
                "p90_obs": round(p90o, 4) if p90o == p90o else float("nan"),
                "p90_pred": round(p90p, 4) if p90p == p90p else float("nan"),
                "p95_obs": round(p95o, 4) if p95o == p95o else float("nan"),
                "p95_pred": round(p95p, 4) if p95p == p95p else float("nan"),
                "p95_ratio": round(p95p / p95o, 4) if (p95o == p95o and p95o > 0) else float("nan"),
                "var_ratio": round(var_p / var_o, 4) if (var_o == var_o and var_o > 0) else float("nan"),
                "event_underprediction": round(event_under, 4) if event_under == event_under else float("nan"),
            })
    return rows


def finalize_metrics(
    y_true: Dict[str, List[np.ndarray]],
    y_pred: Dict[str, List[np.ndarray]],
    variables: Sequence[str] = ("pm2p5", "pm10"),
) -> Dict[str, Dict[str, object]]:
    metrics: Dict[str, Dict[str, object]] = {}
    for var in variables:
        if not y_true.get(var):
            metrics[var] = binary_metrics(np.array([]), np.array([]), PM_THRESHOLDS[var])
            metrics[var]["pollutant"] = POLLUTANT_LABELS.get(var, var)
            continue
        yt = np.concatenate(y_true[var], axis=0).astype(np.float64, copy=False)
        yp = np.concatenate(y_pred[var], axis=0).astype(np.float64, copy=False)
        finite = np.isfinite(yt) & np.isfinite(yp)
        yt_f = yt[finite]
        yp_f = yp[finite]
        m = binary_metrics(yp_f, yt_f, PM_THRESHOLDS[var])
        m["pollutant"] = POLLUTANT_LABELS.get(var, var)
        m["n_before_finite_filter_final"] = int(yt.size)
        m["n_dropped_nonfinite_final"] = int(yt.size - finite.sum())
        if yt_f.size == 0:
            m["mae"] = float("nan")
            m["rmse"] = float("nan")
            m["bias"] = float("nan")
        else:
            m["mae"] = round(float(np.mean(np.abs(yp_f - yt_f))), 6)
            m["rmse"] = round(float(np.sqrt(np.mean((yp_f - yt_f) ** 2))), 6)
            m["bias"] = round(float(np.mean(yp_f - yt_f)), 6)
        metrics[var] = m
    return metrics


def finalize_region_metrics(
    by_region,
    region_vocab: Dict[str, int],
    variables: Sequence[str] = ("pm2p5", "pm10"),
) -> List[Dict[str, object]]:
    inv_vocab = {int(v): str(k) for k, v in region_vocab.items()}
    rows: List[Dict[str, object]] = []
    for var in variables:
        for rid, pair in sorted(by_region.get(var, {}).items(), key=lambda x: x[0]):
            if not pair[0]:
                continue
            yt = np.concatenate(pair[0], axis=0).astype(np.float64, copy=False)
            yp = np.concatenate(pair[1], axis=0).astype(np.float64, copy=False)
            finite = np.isfinite(yt) & np.isfinite(yp)
            yt_f = yt[finite]
            yp_f = yp[finite]
            m = binary_metrics(yp_f, yt_f, PM_THRESHOLDS[var])
            rows.append({
                "variable": var,
                "pollutant": POLLUTANT_LABELS.get(var, var),
                "region_id": int(rid),
                "region_name": inv_vocab.get(int(rid), f"REGION_{rid}"),
                "n": int(m["n"]),
                "n_before_finite_filter": int(yt.size),
                "n_dropped_nonfinite": int(yt.size - finite.sum()),
                "threshold": float(m["threshold"]),
                "f1": float(m["f1"]),
                "accuracy": float(m["accuracy"]),
                "precision": float(m["precision"]),
                "recall": float(m["recall"]),
                "false_alarm_rate": float(m["false_alarm_rate"]),
                "detection_rate": float(m["detection_rate"]),
                "mae": round(float(np.mean(np.abs(yp_f - yt_f))), 6) if yt_f.size else float("nan"),
                "rmse": round(float(np.sqrt(np.mean((yp_f - yt_f) ** 2))), 6) if yt_f.size else float("nan"),
                "bias": round(float(np.mean(yp_f - yt_f)), 6) if yt_f.size else float("nan"),
            })
    return rows


def write_json(path: str | Path, data: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_region_csv(path: str | Path, rows: List[Dict[str, object]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("variable,pollutant,region_id,region_name,n,threshold,f1,accuracy,precision,recall,false_alarm_rate,detection_rate,mae,rmse,bias\n", encoding="utf-8")
        return
    import csv

    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
