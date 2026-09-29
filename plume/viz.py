"""Monthly spatial-map visualization for the direct lead-conditioned CNN.

For 2-3 random init dates per month of 2023 (fixed seed for cross-epoch
comparability) it renders, per pollutant, the multi-lead forecast panel using
the EXACT same plotting code the existing test harness uses:
``aurora.aurora_camsgrid_viz.plot_leadtime_maps`` (prediction field / observed
stations / error rows, AQI banded colour scale). Output layout:

    <exp>/viz/epoch%03d/month_MM/leadtime_maps_<var>_<YYYYMMDD>_<HH>.png
    <exp>/viz/epoch%03d/index.md
    <exp>/viz_dates_2023_seed20260702.json   (selected dates, written once)
"""

from __future__ import annotations

import json
import sys
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import plume.vizbase as cviz  # noqa: E402
from plume.gridio import DEFAULT_EAST_ASIA_BOX  # noqa: E402
from data.dataset import DirectLeadDataset, parse_yyyymmddhh  # noqa: E402

VIZ_SEED = 20260702
_LOG_CLAMP = float(np.log1p(5000.0))


def _indices_for_init(dataset: DirectLeadDataset, init_dt) -> List[int]:
    io = int((init_dt - dataset._epoch0).total_seconds() // 3600)
    return np.where(dataset.samples[:, 0] == io)[0].tolist()


def plot_leadtime_maps_continuous(out_dir, var, init_time, lat, lon, pred_ugm3, base_ugm3,
                                  obs_ugm3, obs_mask, step_hours,
                                  lead_hours_to_show=(6, 24, 48, 72, 120), extent=None,
                                  base_name="CMAQ"):
    """Continuous, real-forecast-style panel (reuses the AQI cmap + basemap helpers).

    Row 1 — predicted PM FIELD (continuous pcolormesh) with sparse OBS stations
            overlaid as small dots (truth where it exists).
    Row 2 — the dense BASE field (CMAQ forecast, or persistence) the residual sits on.
    Row 3 — error (pred − OBS) at stations (diverging).
    OBS is genuine point data, so it stays as small overlay dots; everything else
    is a smooth field, giving the weather-map look.
    """
    plt = cviz.plt
    cmap, norm, bounds, vmax = cviz.banded_gradient_cmap(var)
    T = pred_ugm3.shape[0]
    cols = cviz._adaptive_lead_hours(lead_hours_to_show, step_hours, T)
    idxs = [h // step_hours - 1 for h in cols]
    if not idxs:
        return None
    if extent is None:
        extent = [float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())]
    lon2d, lat2d = np.meshgrid(lon, lat)
    err_lim = max(10.0, float(cviz.VIS_BOUNDS[var][2]))
    HAVE = cviz._HAVE_CARTOPY
    proj = cviz.ccrs.PlateCarree() if HAVE else None
    tkw = {"transform": cviz.ccrs.PlateCarree()} if HAVE else {}
    n = len(idxs)
    fig, axes = plt.subplots(3, n, figsize=(3.4 * n, 9.6), squeeze=False,
                             subplot_kw={"projection": proj} if HAVE else None)
    im_field = im_base = im_err = None
    for j, (h, t) in enumerate(zip(cols, idxs)):
        m = obs_mask[t] > 0
        ys, xs = np.where(m) if m.any() else (np.array([], int), np.array([], int))
        ax = axes[0][j]
        if HAVE:
            cviz._add_basemap(ax, extent, left_labels=(j == 0), bottom_labels=False)
        im_field = ax.pcolormesh(lon2d, lat2d, np.ma.masked_invalid(pred_ugm3[t]),
                                 cmap=cmap, norm=norm, shading="auto", zorder=2, **tkw)
        if xs.size:
            ax.scatter(lon[xs], lat[ys], c=obs_ugm3[t][m], cmap=cmap, norm=norm,
                       s=11, edgecolors="k", linewidths=0.3, zorder=6, **tkw)
        ax.set_title(f"+{h} h", fontsize=11, fontweight="bold")

        axb = axes[1][j]
        if HAVE:
            cviz._add_basemap(axb, extent, left_labels=(j == 0), bottom_labels=False)
        im_base = axb.pcolormesh(lon2d, lat2d, np.ma.masked_invalid(base_ugm3[t]),
                                 cmap=cmap, norm=norm, shading="auto", zorder=2, **tkw)

        axe = axes[2][j]
        if HAVE:
            cviz._add_basemap(axe, extent, left_labels=(j == 0), bottom_labels=True)
        if xs.size:
            im_err = axe.scatter(lon[xs], lat[ys], c=(pred_ugm3[t][m] - obs_ugm3[t][m]),
                                 cmap="RdBu_r", norm=cviz.TwoSlopeNorm(0.0, -err_lim, err_lim),
                                 s=12, edgecolors="k", linewidths=0.2, zorder=6, **tkw)

    row_labels = ["Forecast field\n(+ OBS dots)", f"{base_name} field", "Error\n(pred − OBS)"]
    for i, lab in enumerate(row_labels):
        axes[i][0].text(-0.36, 0.5, lab, transform=axes[i][0].transAxes, rotation=90,
                        va="center", ha="center", fontsize=11, fontweight="bold")
    if im_field is not None:
        cb = fig.colorbar(im_field, ax=(axes[0].tolist() + axes[1].tolist()),
                          fraction=0.018, pad=0.01, extend="max")
        cb.ax.set_ylabel(f"{cviz.PRETTY[var]} (µg/m³)", fontsize=8)
    if im_err is not None:
        cb2 = fig.colorbar(im_err, ax=axes[2].tolist(), fraction=0.018, pad=0.01, extend="both")
        cb2.ax.set_ylabel("pred − OBS (µg/m³)", fontsize=9)
    fig.suptitle(f"{cviz.PRETTY[var]}  120 h forecast (continuous) — init {init_time:%Y-%m-%d %HZ}",
                 fontsize=13, fontweight="bold")
    p = out_dir / f"leadtime_maps_{var}_{init_time:%Y%m%d_%H}.png"
    fig.savefig(p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return p


@torch.no_grad()
def visualize_epoch(model, dataset: DirectLeadDataset, device, *, out_root: str, epoch: int,
                    dates: Optional[Sequence] = None, dates_per_month: int = 2,
                    leads_to_show: Sequence[int] = (6, 24, 48, 72, 120),
                    eval_box: Sequence[float] = DEFAULT_EAST_ASIA_BOX,
                    amp: bool = True, seed: int = VIZ_SEED,
                    viz_style: str = "scatter", base_label: str = "persist",
                    predict_fn=None) -> Dict:
    model.eval()
    out_root = Path(out_root)
    tvars = dataset.target_vars
    step = dataset.step_hours
    T = dataset.max_lead_steps

    # fixed monthly date selection (written once at <exp>/viz_dates_...json)
    dates_file = out_root.parent / f"viz_dates_2023_seed{seed}.json"
    if dates is None:
        if dates_file.exists():
            dates = [parse_yyyymmddhh(int(x)) for x in json.loads(dates_file.read_text())]
        else:
            dates = cviz.select_monthly_random_days(dataset.unique_inits, seed=seed, count=dates_per_month)
            dates_file.parent.mkdir(parents=True, exist_ok=True)
            from data.dataset import yyyymmddhh
            dates_file.write_text(json.dumps([yyyymmddhh(d) for d in dates], indent=2))

    lat, lon = dataset.lat, dataset.lon
    lat_c, lon_c, ri, ci = cviz.crop_to_box(lat, lon, eval_box)
    extent = [float(lon_c.min()), float(lon_c.max()), float(lat_c.min()), float(lat_c.max())]

    epoch_dir = out_root / f"epoch{epoch:03d}"
    index_lines = [f"# Monthly spatial maps — epoch {epoch}", ""]
    n_saved = 0

    autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if (amp and device.type == "cuda") \
        else torch.autocast(device_type="cpu", enabled=False)

    for init_dt in dates:
        idxs = _indices_for_init(dataset, init_dt)
        if not idxs:
            continue
        # gather the (up to T) leads available for this init
        items = [dataset[i] for i in idxs]
        P, Hh, Ww = len(tvars), lat.size, lon.size
        pred_full = np.full((P, T, Hh, Ww), np.nan, np.float32)
        base_full = np.full((P, T, Hh, Ww), np.nan, np.float32)
        obs_full = np.zeros((P, T, Hh, Ww), np.float32)
        mask_full = np.zeros((P, T, Hh, Ww), np.float32)

        if predict_fn is not None:                  # rollout: predictions over all leads at once
            roll = predict_fn(init_dt)              # [P, T, H, W] ug/m3
            pred_full[:, :roll.shape[1]] = roll[:, :T]
        else:
            xb = torch.stack([it["x"] for it in items]).to(device)
            pm0b = torch.stack([it["pm0_log"] for it in items]).to(device)
            leadb = torch.tensor([it["lead_step"] for it in items], device=device)
            with autocast:
                out = model(xb, pm0b, leadb)
            pred_ug = np.clip(np.expm1(np.clip(out["pred_log"].float().cpu().numpy(), -20.0, _LOG_CLAMP)), 0.0, None)
            for j, it in enumerate(items):
                t = int(it["lead_step"]) - 1
                base = np.clip(np.expm1(np.clip(it["pm0_log"].numpy(), -20.0, _LOG_CLAMP)), 0.0, None)
                for pi in range(P):
                    pred_full[pi, t] = pred_ug[j, pi]
                    base_full[pi, t] = base[pi]
        for j, it in enumerate(items):
            t = int(it["lead_step"]) - 1
            obs = it["target_ugm3"].numpy()
            tm = it["target_mask"].numpy()
            for pi in range(P):
                obs_full[pi, t] = obs[pi]
                mask_full[pi, t] = tm[pi]

        base_name = "CMAQ" if base_label == "cmaq" else "Persistence"
        mdir = epoch_dir / f"month_{init_dt.month:02d}"
        mdir.mkdir(parents=True, exist_ok=True)
        for pi, v in enumerate(tvars):
            pc = pred_full[pi][:, ri][:, :, ci]
            oc = obs_full[pi][:, ri][:, :, ci]
            mc = mask_full[pi][:, ri][:, :, ci]
            if viz_style == "continuous":
                bc = base_full[pi][:, ri][:, :, ci]
                p = plot_leadtime_maps_continuous(mdir, v, init_dt, lat_c, lon_c, pc, bc, oc, mc,
                                                  step_hours=step, lead_hours_to_show=leads_to_show,
                                                  extent=extent, base_name=base_name)
            else:
                p = cviz.plot_leadtime_maps(mdir, v, init_dt, lat_c, lon_c, pc, oc, mc,
                                            step_hours=step, lead_hours_to_show=leads_to_show, extent=extent)
            if p is not None:
                n_saved += 1
                index_lines.append(f"- month {init_dt.month:02d} | {v} | init {init_dt:%Y-%m-%d %HZ} "
                                   f"-> `month_{init_dt.month:02d}/{Path(p).name}`")

    epoch_dir.mkdir(parents=True, exist_ok=True)
    (epoch_dir / "index.md").write_text("\n".join(index_lines) + "\n")
    return {"epoch": epoch, "n_images": n_saved, "n_dates": len(list(dates))}
