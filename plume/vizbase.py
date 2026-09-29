#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Visualization & analysis tools for the 120-hour CAMS-grid forecast test.

matplotlib-only (cartopy/seaborn are not required). Reuses the AQI color scheme
from test.py. Everything is saved to files (PNG + CSV + Markdown).

Products:
  - per_lead_metrics.png      : MAE/RMSE/bias/F1 vs forecast lead time
  - leadtime_maps_<var>_<YYYYMMDD>.png : one random day per month, prediction
                                          maps + OBS overlay at key leads
  - scatter_<var>.png         : pred-vs-OBS density at selected leads
  - region_bars.png           : per-region MAE/F1 (pooled over leads)
  - discussion.md             : auto-generated analysis & improvement notes
"""

from __future__ import annotations

import glob
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
from matplotlib.colors import (ListedColormap, BoundaryNorm, TwoSlopeNorm,
                               LinearSegmentedColormap, Normalize, to_rgba)

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    _HAVE_CARTOPY = True
except Exception:  # pragma: no cover
    ccrs = None  # type: ignore
    cfeature = None  # type: ignore
    _HAVE_CARTOPY = False

# AQI palette + category bounds (ug m-3), mirrored from test.py.
AQI_COLORS = ["#0066ff", "#27ae60", "#f1c40f", "#c0392b"]  # good, moderate, bad, very-bad
AQI_LABELS = ["Good", "Moderate", "Bad", "Very Bad"]
VIS_BOUNDS = {"pm2p5": [0, 15, 35, 75, 800], "pm10": [0, 30, 80, 150, 1000]}
PM_THRESHOLDS = {"pm2p5": 35.0, "pm10": 80.0}
PRETTY = {"pm2p5": "PM2.5", "pm10": "PM10"}
plt.rcParams.update({"figure.dpi": 120, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def _setup_cjk_font() -> Optional[str]:
    """Register a CJK-capable font so Chinese/Korean region names render (no tofu)."""
    import matplotlib.font_manager as fm
    patterns = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK*.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK*.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothic*.ttf",
        "/usr/share/fonts/**/NotoSansCJK*", "/usr/share/fonts/**/NanumGothic*",
    ]
    for patt in patterns:
        for path in sorted(glob.glob(patt, recursive=True)):
            if not os.path.exists(path):
                continue
            try:
                fm.fontManager.addfont(path)
                name = fm.FontProperties(fname=path).get_name()
                plt.rcParams["font.family"] = [name, "DejaVu Sans"]
                plt.rcParams["axes.unicode_minus"] = False
                return name
            except Exception:
                continue
    return None


_CJK_FONT = _setup_cjk_font()


def aqi_cmap_norm(pollutant: str):
    bounds = VIS_BOUNDS[pollutant]
    cmap = ListedColormap(AQI_COLORS)
    cmap.set_bad("#dddddd")
    norm = BoundaryNorm(bounds, cmap.N)
    return cmap, norm, bounds


def banded_gradient_cmap(pollutant: str):
    """AQI colormap where HUE encodes the air-quality class and LIGHTNESS encodes
    the sub-value within that class (light->saturated within each band).

    This lets a reader see at a glance both whether the *class* is right and
    whether the *approximate value* is right (not just the 4-way category).
    Returns (cmap, norm, bounds, vmax).
    """
    b = VIS_BOUNDS[pollutant]            # [0, b1, b2, b3, big]
    vmax = float(b[3]) * 2.0             # PM2.5 -> 150, PM10 -> 300
    segs = [(b[0], b[1]), (b[1], b[2]), (b[2], b[3]), (b[3], vmax)]
    pairs = [("#cfe3ff", "#1f6dff"),     # good:      light blue  -> blue
             ("#d4efdf", "#1e8449"),     # moderate:  light green -> green
             ("#fdebd0", "#e67e22"),     # bad:       light orange-> orange
             ("#f5b7b1", "#7b241c")]     # very bad:  light red   -> dark red
    span = vmax - b[0]
    n_total = 256
    colors: List = []
    for (a, c), (c0, c1) in zip(segs, pairs):
        ncol = max(2, int(round((c - a) / span * n_total)))
        rc0, rc1 = np.array(to_rgba(c0)), np.array(to_rgba(c1))
        for k in range(ncol):
            t = k / (ncol - 1)
            colors.append((1 - t) * rc0 + t * rc1)
    cmap = ListedColormap(colors)
    cmap.set_bad("#dddddd")
    return cmap, Normalize(b[0], vmax), b, vmax


def aqi_continuous_cmap(pollutant: str):
    """Smooth colormap interpolating the AQI category colors (no boundary speckle).

    Anchored so the category boundaries keep their AQI colors, but the field
    renders as a continuous gradient. Returns (cmap, norm, bounds, vmax).
    """
    b = VIS_BOUNDS[pollutant]            # [0, b1, b2, b3, big]
    vmax = float(b[3]) * 2.0             # PM2.5 -> 150, PM10 -> 300
    anchors = [0.0, b[1] / vmax, b[2] / vmax, b[3] / vmax, 1.0]
    cols = [AQI_COLORS[0], AQI_COLORS[1], AQI_COLORS[2], AQI_COLORS[3], "#6e1b12"]
    cmap = LinearSegmentedColormap.from_list(f"aqi_{pollutant}", list(zip(anchors, cols)))
    cmap.set_bad("#dddddd")
    return cmap, Normalize(0.0, vmax), b, vmax


def crop_to_box(lat: np.ndarray, lon: np.ndarray, eval_box: Sequence[float]):
    """Return (lat_c, lon_c, row_idx, col_idx) restricting to the [S,W,N,E] box.

    Keeps map extents identical for global and eastasia runs (and bounds memory
    for the global 451x900 grid). lon is matched in 0-360 convention.
    """
    s, w, n, e = [float(x) for x in eval_box]
    lat = np.asarray(lat, dtype=np.float64)
    lon360 = np.asarray(lon, dtype=np.float64) % 360.0
    rows = np.where((lat >= s) & (lat <= n))[0]
    cols = np.where((lon360 >= (w % 360.0)) & (lon360 <= (e % 360.0)))[0]
    if rows.size == 0:
        rows = np.arange(lat.size)
    if cols.size == 0:
        cols = np.arange(lon.size)
    return lat[rows], ((lon360[cols] + 180) % 360 - 180), rows, cols


def select_monthly_random_days(dates_available: Sequence[datetime], seed: int = 2023,
                               count: int = 1) -> List[datetime]:
    """Pick ``count`` random available init datetimes per (year, month), on DISTINCT days."""
    rng = np.random.default_rng(int(seed))
    by_month: Dict[Tuple[int, int], List[datetime]] = {}
    for d in dates_available:
        by_month.setdefault((d.year, d.month), []).append(d)
    chosen: List[datetime] = []
    for key in sorted(by_month):
        by_day: Dict[object, List[datetime]] = {}
        for d in sorted(by_month[key]):
            by_day.setdefault(d.date(), []).append(d)
        days = sorted(by_day)
        k = min(max(int(count), 1), len(days))
        pick = sorted(int(i) for i in rng.choice(len(days), size=k, replace=False).tolist())
        for i in pick:
            cands = by_day[days[i]]
            chosen.append(cands[int(rng.integers(0, len(cands)))])
    return chosen


# ---------------------------------------------------------------------------
# Forecast-verification scores from a confusion matrix [[tn, fp], [fn, tp]]
# ---------------------------------------------------------------------------
def extended_scores(cm: Sequence[Sequence[float]]) -> Dict[str, float]:
    (tn, fp), (fn, tp) = cm
    tn, fp, fn, tp = float(tn), float(fp), float(fn), float(tp)
    n = tn + fp + fn + tp
    csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    hits_rand = (tp + fp) * (tp + fn) / n if n > 0 else 0.0
    ets = (tp - hits_rand) / (tp + fp + fn - hits_rand) if (tp + fp + fn - hits_rand) != 0 else 0.0
    pod = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    pofd = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tss = pod - pofd
    return {"csi": round(csi, 4), "ets": round(ets, 4), "tss": round(tss, 4)}


# ---------------------------------------------------------------------------
# Plot 1: metrics vs lead time
# ---------------------------------------------------------------------------
def plot_per_lead_metrics(lead_rows: List[Dict[str, object]], out_dir: Path) -> Optional[Path]:
    if not lead_rows:
        return None
    by_var: Dict[str, List[Dict[str, object]]] = {}
    for r in lead_rows:
        by_var.setdefault(str(r["variable"]), []).append(r)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    panels = [("mae", "MAE (µg/m³)"), ("rmse", "RMSE (µg/m³)"),
              ("f1", "F1 (%)  — event detection"), ("bias", "Bias (µg/m³)")]
    colors = {"PM2.5": "#c0392b", "PM10": "#2c3e50"}
    for ax, (key, label) in zip(axes.ravel(), panels):
        for var, rows in by_var.items():
            rows = sorted(rows, key=lambda r: r["lead_hour"])
            x = [r["lead_hour"] for r in rows]
            y = [r[key] for r in rows]
            ax.plot(x, y, marker="o", ms=4, lw=2, label=var, color=colors.get(var))
        if key == "bias":
            ax.axhline(0, color="gray", ls="--", lw=1)
        ax.set_xlabel("Forecast lead time (h)")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.legend()
    fig.suptitle("Skill vs forecast lead time (full test period)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = out_dir / "per_lead_metrics.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


# ---------------------------------------------------------------------------
# Plot 2: random-day lead-time maps (prediction + OBS overlay)
# ---------------------------------------------------------------------------
def _add_basemap(ax, extent, left_labels: bool = True, bottom_labels: bool = True) -> None:
    """Coastlines + national borders + subtle land/ocean + labeled gridlines."""
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#eaf2f8", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f7f7f2", zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.6, edgecolor="#333333", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.4, edgecolor="#777777", zorder=5)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.4, linestyle="--")
    gl.top_labels = False
    gl.right_labels = False
    gl.left_labels = bool(left_labels)
    gl.bottom_labels = bool(bottom_labels)
    gl.xlabel_style = {"size": 7}
    gl.ylabel_style = {"size": 7}


def _adaptive_lead_hours(requested: Sequence[int], step_hours: int, n_steps: int, max_n: int = 6) -> List[int]:
    """Lead hours (in this model's stepping) to display. Keep requested leads that the model
    actually produces; if fewer than 2 fit (e.g. the 6h-default {6,24,48,72,120} on a 1h/6-step
    model -> only 6h exists, so it looked like "only 6h shows"), fall back to up to max_n
    evenly-spaced ACTUAL leads (always including the last). Makes viz step_hours-aware."""
    avail = [int(step_hours) * k for k in range(1, int(n_steps) + 1)]
    kept = [h for h in requested if h in avail]
    if len(kept) >= 2:
        return kept
    if not avail:
        return list(kept)
    if len(avail) <= max_n:
        return avail
    stride = max(1, len(avail) // max_n)
    sel = avail[::stride][:max_n]
    if avail[-1] not in sel:
        sel.append(avail[-1])
    return sel


def plot_leadtime_maps(
    out_dir: Path,
    var: str,
    init_time: datetime,
    lat: np.ndarray,
    lon: np.ndarray,
    pred_ugm3: np.ndarray,   # [T, H, W]
    obs_ugm3: np.ndarray,    # [T, H, W]
    obs_mask: np.ndarray,    # [T, H, W]
    step_hours: int,
    lead_hours_to_show: Sequence[int] = (6, 24, 48, 72, 120),
    extent: Optional[Sequence[float]] = None,
) -> Optional[Path]:
    """Publication-quality map panel of the 120h forecast for one init day.

    Three SEPARATE rows (not overlaid) on the same AQI scale so prediction and
    observation can be compared both as a field and point-by-point:
      Row 1 — predicted PM field (gridded)
      Row 2 — observed PM at stations (points)
      Row 3 — error (pred − OBS) at stations (diverging)
    The colormap is a banded gradient: hue = AQI class, lightness = sub-value.
    """
    cmap, norm, bounds, vmax = banded_gradient_cmap(var)
    T = pred_ugm3.shape[0]
    cols = _adaptive_lead_hours(lead_hours_to_show, step_hours, T)
    idxs = [h // step_hours - 1 for h in cols]
    if not idxs:
        return None
    if extent is None:
        extent = [float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())]
    lon2d, lat2d = np.meshgrid(lon, lat)
    err_lim = max(10.0, float(VIS_BOUNDS[var][2]))
    proj = ccrs.PlateCarree() if _HAVE_CARTOPY else None
    n = len(idxs)
    fig, axes = plt.subplots(3, n, figsize=(3.4 * n, 9.6), squeeze=False,
                             subplot_kw={"projection": proj} if _HAVE_CARTOPY else None)
    tkw = {"transform": ccrs.PlateCarree()} if _HAVE_CARTOPY else {}

    im_field = im_obs = im_err = None
    for j, (h, t) in enumerate(zip(cols, idxs)):
        m = obs_mask[t] > 0
        ys, xs = np.where(m) if m.any() else (np.array([], int), np.array([], int))

        # Row 1: predicted field
        ax = axes[0][j]
        if _HAVE_CARTOPY:
            _add_basemap(ax, extent, left_labels=(j == 0), bottom_labels=False)
        im_field = ax.pcolormesh(lon2d, lat2d, np.ma.masked_invalid(pred_ugm3[t]),
                                 cmap=cmap, norm=norm, shading="auto", zorder=2, **tkw)
        ax.set_title(f"+{h} h", fontsize=11, fontweight="bold")

        # Row 2: observed stations (same scale, separate panel)
        axo = axes[1][j]
        if _HAVE_CARTOPY:
            _add_basemap(axo, extent, left_labels=(j == 0), bottom_labels=False)
        if xs.size:
            im_obs = axo.scatter(lon[xs], lat[ys], c=obs_ugm3[t][m], cmap=cmap, norm=norm,
                                 s=16, edgecolors="k", linewidths=0.25, zorder=6, **tkw)

        # Row 3: error (pred - OBS) at stations
        axe = axes[2][j]
        if _HAVE_CARTOPY:
            _add_basemap(axe, extent, left_labels=(j == 0), bottom_labels=True)
        if xs.size:
            im_err = axe.scatter(lon[xs], lat[ys], c=(pred_ugm3[t][m] - obs_ugm3[t][m]),
                                 cmap="RdBu_r", norm=TwoSlopeNorm(0.0, -err_lim, err_lim),
                                 s=16, edgecolors="k", linewidths=0.2, zorder=6, **tkw)

    row_labels = ["Prediction\n(field)", "Observation\n(stations)", "Error\n(pred − OBS)"]
    for i, lab in enumerate(row_labels):
        axes[i][0].text(-0.36, 0.5, lab, transform=axes[i][0].transAxes,
                        rotation=90, va="center", ha="center", fontsize=11, fontweight="bold")

    cb_ticks = [b for b in bounds if b <= vmax] + [vmax]
    if im_field is not None:
        cb1 = fig.colorbar(im_field, ax=(axes[0].tolist() + axes[1].tolist()),
                           fraction=0.018, pad=0.01, ticks=cb_ticks, extend="max")
        cb1.ax.set_ylabel(f"{PRETTY[var]} (µg/m³)\nhue = AQI class, shade = value", fontsize=8)
    if im_err is not None:
        cb2 = fig.colorbar(im_err, ax=axes[2].tolist(), fraction=0.018, pad=0.01, extend="both")
        cb2.ax.set_ylabel("pred − OBS (µg/m³)", fontsize=9)

    fig.suptitle(f"{PRETTY[var]}  120 h forecast — init {init_time:%Y-%m-%d %HZ}",
                 fontsize=13, fontweight="bold")
    p = out_dir / f"leadtime_maps_{var}_{init_time:%Y%m%d_%H}.png"
    fig.savefig(p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return p


# ---------------------------------------------------------------------------
# Plot 3: pred-vs-OBS density at selected leads
# ---------------------------------------------------------------------------
def plot_scatter_by_lead(
    out_dir: Path, var: str,
    lead_store_var: Dict[int, Tuple[List[np.ndarray], List[np.ndarray]]],
    step_hours: int, leads_to_show: Sequence[int] = (6, 24, 72, 120),
) -> Optional[Path]:
    idxs = [h // step_hours - 1 for h in leads_to_show]
    pairs = [(h, t) for h, t in zip(leads_to_show, idxs) if t in lead_store_var]
    if not pairs:
        return None
    thr = PM_THRESHOLDS[var]
    fig, axes = plt.subplots(1, len(pairs), figsize=(4 * len(pairs), 4), squeeze=False)
    for ax, (h, t) in zip(axes[0], pairs):
        yt = np.concatenate(lead_store_var[t][0]) if lead_store_var[t][0] else np.array([])
        yp = np.concatenate(lead_store_var[t][1]) if lead_store_var[t][1] else np.array([])
        fin = np.isfinite(yt) & np.isfinite(yp)
        yt, yp = yt[fin], yp[fin]
        if yt.size:
            hb = ax.hexbin(yt, yp, gridsize=40, bins="log", cmap="viridis", mincnt=1)
            lim = float(np.nanpercentile(np.concatenate([yt, yp]), 99.5)) if yt.size else 1.0
            ax.plot([0, lim], [0, lim], "r--", lw=1)
            ax.axhline(thr, color="gray", ls=":", lw=0.8); ax.axvline(thr, color="gray", ls=":", lw=0.8)
            ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_xlabel("OBS (µg/m³)"); ax.set_ylabel("Pred (µg/m³)")
        ax.set_title(f"+{h}h")
    fig.suptitle(f"{PRETTY[var]} prediction vs OBS by lead", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = out_dir / f"scatter_{var}.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


# ---------------------------------------------------------------------------
# Plot 4: per-region bars (pooled over leads)
# ---------------------------------------------------------------------------
def plot_region_bars(region_rows: List[Dict[str, object]], out_dir: Path, top_n: int = 20) -> Optional[Path]:
    if not region_rows:
        return None
    rows = [r for r in region_rows if r.get("variable") in ("PM2.5", "pm2p5")]
    rows = [r for r in rows if r.get("n", 0) and float(r.get("n", 0)) > 0]
    if not rows:
        rows = region_rows
    rows = sorted(rows, key=lambda r: float(r.get("mae", 0) or 0), reverse=True)[:top_n]
    names = [str(r.get("region_name", r.get("region_id", "?")))[:18] for r in rows]
    mae = [float(r.get("mae", 0) or 0) for r in rows]
    f1 = [float(r.get("f1", 0) or 0) for r in rows]
    fig, ax = plt.subplots(figsize=(12, max(4, 0.4 * len(names))))
    y = np.arange(len(names))
    ax.barh(y, mae, color="#c0392b", alpha=0.8)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xlabel("PM2.5 MAE (µg/m³)")
    ax2 = ax.twiny()
    ax2.plot(f1, y, "o", color="#2c3e50", ms=5)
    ax2.set_xlabel("F1 (%) — dots")
    ax.set_title("Per-region PM2.5 MAE (bars) and F1 (dots), pooled over leads", fontweight="bold")
    fig.tight_layout()
    p = out_dir / "region_bars.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


# ---------------------------------------------------------------------------
# Diagnostic 1: event-detection skill (F1/CSI/ETS/TSS/POD/FAR) vs lead
# ---------------------------------------------------------------------------
def plot_event_skill_by_lead(lead_rows: List[Dict[str, object]], out_dir: Path) -> Optional[Path]:
    if not lead_rows or "csi" not in lead_rows[0]:
        return None
    by_var: Dict[str, List[Dict[str, object]]] = {}
    for r in lead_rows:
        by_var.setdefault(str(r["variable"]), []).append(r)
    fig, axes = plt.subplots(1, len(by_var), figsize=(6.5 * len(by_var), 5), squeeze=False)
    series = [("f1", "F1"), ("csi", "CSI"), ("ets", "ETS"), ("tss", "TSS"),
              ("detection_rate", "POD/hit"), ("false_alarm_rate", "FAR")]
    for ax, (var, rows) in zip(axes[0], sorted(by_var.items())):
        rows = sorted(rows, key=lambda r: r["lead_hour"])
        x = [r["lead_hour"] for r in rows]
        for key, lab in series:
            ax.plot(x, [r.get(key, np.nan) for r in rows], marker="o", ms=3, lw=1.6, label=lab)
        ax.axhline(50, color="gray", ls=":", lw=0.8)
        thr = PM_THRESHOLDS["pm2p5"] if var.upper().replace(".", "") == "PM25" else PM_THRESHOLDS["pm10"]
        ax.set_title(f"{var}  event skill (threshold {int(thr)} µg/m³)")
        ax.set_xlabel("Forecast lead time (h)"); ax.set_ylabel("Score (%)")
        ax.set_ylim(0, 100); ax.legend(ncol=2, fontsize=8)
    fig.suptitle("Event-detection skill vs lead time", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = out_dir / "event_skill_by_lead.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


# ---------------------------------------------------------------------------
# Diagnostic 2: conditional bias by OBS concentration (regression-to-mean)
# ---------------------------------------------------------------------------
def plot_conditional_bias(out_dir: Path, var: str, lead_store_var: Dict[int, Tuple[List, List]],
                          step_hours: int, leads_to_show: Sequence[int] = (6, 24, 72, 120)) -> Optional[Path]:
    edges = np.array([0, 15, 35, 50, 75, 100, 150, 250, 400], dtype=float) if var == "pm2p5" \
        else np.array([0, 30, 80, 120, 150, 250, 400, 600, 900], dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    n_steps = (max(lead_store_var.keys()) + 1) if lead_store_var else 0
    leads_use = _adaptive_lead_hours(leads_to_show, step_hours, n_steps)
    idxs = [(h // step_hours - 1) for h in leads_use]
    pairs = [(h, t) for h, t in zip(leads_use, idxs) if t in lead_store_var]
    if not pairs:
        return None
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(pairs)))
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for (h, t), col in zip(pairs, cmap):
        yt = np.concatenate(lead_store_var[t][0]) if lead_store_var[t][0] else np.array([])
        yp = np.concatenate(lead_store_var[t][1]) if lead_store_var[t][1] else np.array([])
        fin = np.isfinite(yt) & np.isfinite(yp); yt, yp = yt[fin], yp[fin]
        if yt.size == 0:
            continue
        which = np.digitize(yt, edges) - 1
        mb = [np.mean(yp[which == b] - yt[which == b]) if np.any(which == b) else np.nan for b in range(len(centers))]
        ax.plot(centers, mb, marker="o", ms=4, lw=1.8, color=col, label=f"+{h}h")
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.set_xlabel(f"Observed {PRETTY[var]} (µg/m³)")
    ax.set_ylabel("Mean error  (pred − OBS)")
    ax.set_title(f"{PRETTY[var]} conditional bias vs observed level\n(downward slope = under-prediction of high pollution = regression to the mean)")
    ax.legend(title="lead")
    fig.tight_layout()
    p = out_dir / f"conditional_bias_{var}.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


# ---------------------------------------------------------------------------
# Diagnostic 3: error distribution by lead (box plot)
# ---------------------------------------------------------------------------
def plot_error_distribution(out_dir: Path, var: str, lead_store_var: Dict[int, Tuple[List, List]],
                            step_hours: int) -> Optional[Path]:
    leads = sorted(lead_store_var.keys())
    data, labels = [], []
    for t in leads:
        yt = np.concatenate(lead_store_var[t][0]) if lead_store_var[t][0] else np.array([])
        yp = np.concatenate(lead_store_var[t][1]) if lead_store_var[t][1] else np.array([])
        fin = np.isfinite(yt) & np.isfinite(yp)
        err = (yp - yt)[fin]
        if err.size:
            data.append(err); labels.append((t + 1) * step_hours)
    if not data:
        return None
    fig, ax = plt.subplots(figsize=(max(9, 0.5 * len(data)), 5))
    bp = ax.boxplot(data, showfliers=False, patch_artist=True, whis=(5, 95),
                    medianprops=dict(color="k"))
    for patch in bp["boxes"]:
        patch.set_facecolor("#5dade2"); patch.set_alpha(0.7)
    ax.axhline(0, color="r", ls="--", lw=1)
    ax.set_xticklabels([f"+{h}" for h in labels], rotation=0, fontsize=8)
    ax.set_xlabel("Forecast lead time (h)"); ax.set_ylabel("Error (pred − OBS, µg/m³)")
    ax.set_title(f"{PRETTY[var]} error distribution by lead (box = IQR, whiskers = 5–95%)")
    fig.tight_layout()
    p = out_dir / f"error_distribution_{var}.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


# ---------------------------------------------------------------------------
# Diagnostic 4: Taylor diagram (std ratio + correlation) across leads
# ---------------------------------------------------------------------------
def plot_taylor(out_dir: Path, var: str, lead_store_var: Dict[int, Tuple[List, List]],
                step_hours: int) -> Optional[Path]:
    pts = []
    for t in sorted(lead_store_var.keys()):
        yt = np.concatenate(lead_store_var[t][0]) if lead_store_var[t][0] else np.array([])
        yp = np.concatenate(lead_store_var[t][1]) if lead_store_var[t][1] else np.array([])
        fin = np.isfinite(yt) & np.isfinite(yp); yt, yp = yt[fin], yp[fin]
        if yt.size < 3 or np.std(yt) <= 0 or np.std(yp) <= 0:
            continue
        corr = float(np.corrcoef(yp, yt)[0, 1])
        pts.append(((t + 1) * step_hours, float(np.std(yp) / np.std(yt)), max(corr, 0.0)))
    if not pts:
        return None
    fig = plt.figure(figsize=(7, 6.5))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_thetamin(0); ax.set_thetamax(90)
    rmax = max(1.6, max(p[1] for p in pts) * 1.15)
    leads = [p[0] for p in pts]
    sc = None
    for lead, rstd, corr in pts:
        th = np.arccos(np.clip(corr, 0, 1))
        sc = ax.scatter(th, rstd, c=[lead], cmap="plasma", vmin=min(leads), vmax=max(leads),
                        s=55, edgecolor="k", zorder=5)
    ax.plot(0, 1.0, "k*", ms=18, zorder=6)  # reference (perfect = OBS)
    ax.annotate("OBS", (0, 1.0), textcoords="offset points", xytext=(6, 6), fontweight="bold")
    cticks = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
    ax.set_thetagrids(np.degrees(np.arccos(cticks)), labels=[str(c) for c in cticks])
    ax.set_rmax(rmax)
    ax.set_rlabel_position(115)
    ax.text(np.radians(45), rmax * 1.12, "correlation", ha="center", fontsize=10)
    ax.text(np.radians(-2), rmax * 0.5, "normalized std (pred/OBS)", rotation=0, fontsize=9)
    cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.1)
    cb.set_label("Forecast lead time (h)")
    ax.set_title(f"{PRETTY[var]} Taylor diagram (per lead)\nideal = ★  (corr=1, std ratio=1)",
                 fontsize=12, fontweight="bold", pad=20)
    p = out_dir / f"taylor_{var}.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


# ---------------------------------------------------------------------------
# Diagnostic 5: region x lead MAE heatmap
# ---------------------------------------------------------------------------
def plot_region_lead_heatmap(region_lead_rows: List[Dict[str, object]], out_dir: Path,
                             var: str = "PM2.5", top_n: int = 18) -> Optional[Path]:
    rows = [r for r in region_lead_rows if r.get("variable") == var]
    if not rows:
        return None
    regions: Dict[str, int] = {}
    for r in rows:
        regions[str(r["region_name"])] = regions.get(str(r["region_name"]), 0) + int(r["n"])
    keep = [k for k, _ in sorted(regions.items(), key=lambda kv: kv[1], reverse=True)[:top_n]]
    leads = sorted({int(r["lead_hour"]) for r in rows})
    ridx = {name: i for i, name in enumerate(keep)}
    lidx = {h: j for j, h in enumerate(leads)}
    M = np.full((len(keep), len(leads)), np.nan)
    for r in rows:
        nm = str(r["region_name"])
        if nm in ridx:
            M[ridx[nm], lidx[int(r["lead_hour"])]] = float(r["mae"])
    fig, ax = plt.subplots(figsize=(max(8, 0.5 * len(leads)), max(5, 0.4 * len(keep))))
    im = ax.imshow(M, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    ax.set_xticks(range(len(leads))); ax.set_xticklabels([f"+{h}" for h in leads], fontsize=7, rotation=0)
    ax.set_yticks(range(len(keep))); ax.set_yticklabels(keep, fontsize=8)
    ax.set_xlabel("Forecast lead time (h)"); ax.set_ylabel("Region")
    ax.set_title(f"{var} MAE (µg/m³) by region and lead — spatial weakness map", fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label("MAE (µg/m³)")
    fig.tight_layout()
    p = out_dir / "region_lead_heatmap.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


# ---------------------------------------------------------------------------
# Diagnostic 6: Korea 19-region performance by lead (MAE + F1 heatmaps)
# ---------------------------------------------------------------------------
def plot_korea_region_lead(region_lead_rows: List[Dict[str, object]], out_dir: Path,
                           var: str = "PM2.5") -> Optional[Path]:
    rr = [r for r in region_lead_rows if r.get("variable") == var
          and str(r.get("region_name", "")).startswith("KR_")]
    if not rr:
        return None
    # order Korea regions by overall MAE (worst at top)
    agg: Dict[str, float] = {}
    cnt: Dict[str, float] = {}
    for r in rr:
        agg[r["region_name"]] = agg.get(r["region_name"], 0.0) + float(r["mae"]) * int(r["n"])
        cnt[r["region_name"]] = cnt.get(r["region_name"], 0.0) + int(r["n"])
    regions = sorted(agg, key=lambda k: agg[k] / max(cnt[k], 1), reverse=True)
    leads = sorted({int(r["lead_hour"]) for r in rr})
    ridx = {n: i for i, n in enumerate(regions)}
    lidx = {h: j for j, h in enumerate(leads)}
    MAE = np.full((len(regions), len(leads)), np.nan)
    F1 = np.full((len(regions), len(leads)), np.nan)
    for r in rr:
        i, j = ridx[r["region_name"]], lidx[int(r["lead_hour"])]
        MAE[i, j] = float(r["mae"]); F1[i, j] = float(r["f1"])
    labels = [n.replace("KR_", "") for n in regions]
    fig, axes = plt.subplots(1, 2, figsize=(max(11, len(leads)), max(5, 0.45 * len(regions))))
    for ax, M, cmap, title, cl in [
        (axes[0], MAE, "YlOrRd", f"{var} MAE (µg/m³)", "MAE"),
        (axes[1], F1, "RdYlGn", f"{var} F1 (%) — event detection", "F1 %"),
    ]:
        im = ax.imshow(M, aspect="auto", cmap=cmap, interpolation="nearest",
                       vmin=(0 if cl == "F1 %" else None), vmax=(100 if cl == "F1 %" else None))
        ax.set_xticks(range(len(leads))); ax.set_xticklabels([f"+{h}" for h in leads], fontsize=7)
        ax.set_yticks(range(len(regions))); ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Forecast lead time (h)"); ax.set_title(title, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label(cl)
    axes[0].set_ylabel("Korea region")
    fig.suptitle(f"Korea per-region {var} skill by lead time", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = out_dir / f"korea_region_lead_{var.lower().replace('.', '')}.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


def plot_region_group_by_lead(region_lead_rows: List[Dict[str, object]], out_dir: Path,
                              var: str = "PM2.5") -> Optional[Path]:
    """n-weighted mean MAE & F1 by lead for Korea (KR_) vs China (CN_) groups."""
    rr = [r for r in region_lead_rows if r.get("variable") == var]
    if not rr:
        return None
    groups = {"Korea (KR)": "KR_", "China (CN)": "CN_"}
    leads = sorted({int(r["lead_hour"]) for r in rr})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"Korea (KR)": "#1f77b4", "China (CN)": "#d62728"}
    for gname, pref in groups.items():
        mae_l, f1_l = [], []
        for h in leads:
            sub = [r for r in rr if int(r["lead_hour"]) == h and str(r["region_name"]).startswith(pref)]
            tot = sum(int(r["n"]) for r in sub)
            if tot > 0:
                mae_l.append(sum(float(r["mae"]) * int(r["n"]) for r in sub) / tot)
                f1_l.append(sum(float(r["f1"]) * int(r["n"]) for r in sub) / tot)
            else:
                mae_l.append(np.nan); f1_l.append(np.nan)
        axes[0].plot(leads, mae_l, marker="o", ms=4, lw=2, label=gname, color=colors[gname])
        axes[1].plot(leads, f1_l, marker="o", ms=4, lw=2, label=gname, color=colors[gname])
    axes[0].set_ylabel("MAE (µg/m³)"); axes[0].set_title(f"{var} MAE by lead — Korea vs China")
    axes[1].set_ylabel("F1 (%)"); axes[1].set_title(f"{var} event F1 by lead — Korea vs China")
    for ax in axes:
        ax.set_xlabel("Forecast lead time (h)"); ax.legend()
    fig.tight_layout()
    p = out_dir / f"region_group_by_lead_{var.lower().replace('.', '')}.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


# ---------------------------------------------------------------------------
# Auto discussion / improvement notes
# ---------------------------------------------------------------------------
def write_discussion(out_dir: Path, lead_rows: List[Dict[str, object]], run_label: str) -> Path:
    by_var: Dict[str, List[Dict[str, object]]] = {}
    for r in lead_rows:
        by_var.setdefault(str(r["variable"]), []).append(r)
    L: List[str] = [f"# 120h forecast analysis — {run_label}", ""]
    for var, rows in by_var.items():
        rows = sorted(rows, key=lambda r: r["lead_hour"])
        if not rows:
            continue
        first, last = rows[0], rows[-1]
        # lead where F1 first drops below 50 and where MAE first doubles vs +6h
        f1_50 = next((r["lead_hour"] for r in rows if float(r["f1"]) < 50), None)
        mae0 = float(first["mae"]) or 1e-9
        mae_2x = next((r["lead_hour"] for r in rows if float(r["mae"]) >= 2 * mae0), None)
        bias_dir = "under-predicts" if float(last["bias"]) < 0 else "over-predicts"
        mae_peak = max(rows, key=lambda r: float(r["mae"]))
        corr0 = first.get("corr", float("nan"))
        L += [
            f"## {var}", "",
            f"- +6h: MAE {first['mae']:.1f}, RMSE {first['rmse']:.1f}, F1 {first['f1']:.1f}"
            + (f", corr {corr0:.2f}" if corr0 == corr0 else ""),
            f"- +120h: MAE {last['mae']:.1f}, RMSE {last['rmse']:.1f}, F1 {last['f1']:.1f}, bias {last['bias']:+.1f} ({bias_dir} at long range)",
            f"- F1 drops below 50% at: {('+%dh' % f1_50) if f1_50 else 'never (stays ≥50%)'}",
            f"- MAE doubles vs +6h at: {('+%dh' % mae_2x) if mae_2x else 'never within 120h'}",
            f"- Worst MAE: {mae_peak['mae']:.1f} at +{mae_peak['lead_hour']}h"
            + (" (mid-range error hump — check diurnal/CMAQ phase)" if mae_peak["lead_hour"] not in (rows[-1]["lead_hour"],) else ""),
            "",
            f"**Strengths:** strong short-range skill (F1 {first['f1']:.0f} at +6h); "
            f"event detection stays usable (F1 ≥ 50) to +{(f1_50 if f1_50 else last['lead_hour'])}h.",
            f"**Weaknesses:** {bias_dir} at long range (bias {last['bias']:+.1f}); "
            f"see conditional_bias_{'pm2p5' if '2' in var else 'pm10'}.png for regression-to-mean (high-pollution under-prediction).",
            "",
        ]
    L += [
        "## Discussion — how to improve", "",
        "1. **Curriculum rollout** — train 1→2→4→…→20 steps so long-lead drift is supervised, not just short-lead.",
        "2. **Per-pollutant CMAQ weak-supervision** — PM10 over-prediction suggests lowering `--cmaq-loss-weight` for PM10 (it tracks CMAQ's high bias).",
        "3. **Rollout step-weighting** — already exp-decayed; try re-weighting *up* the mid/long leads once short-lead is solid.",
        "4. **Fitted PM prior** — replace hand coefficients with the NNLS/Ridge fit (per season/region) for sharper long-lead correction.",
        "5. **Bias correction by lead** — the systematic per-lead bias here can be removed with a simple per-lead/region affine post-correction.",
        "6. **Longer history / real meteorology** — add wind/PBL/RH (currently placeholders) to constrain transport at long lead.",
        "",
        "_Figures in this directory: per_lead_metrics.png, leadtime_maps_*.png, scatter_*.png, region_bars.png._",
    ]
    p = out_dir / "discussion.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p
