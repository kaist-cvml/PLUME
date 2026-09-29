"""Full-year 2023 / 120h validation for the direct lead-conditioned CNN.

Reuses the repo's canonical scorers (binary_metrics / finalize_* from
aurora.aurora_camsgrid_utils_units) so the F1 / FAR / recall / accuracy numbers
are computed identically to the Aurora eaval120 baseline and are directly
comparable. Reports BOTH false-alarm conventions explicitly:

    fpr        = FP / (FP + TN)        (binary_metrics 'false_alarm_rate')
    far_ratio  = FP / (TP + FP) = 100 - precision   (forecast-verification FAR)

Outputs (mirroring runs/test_eaval120_fy2023_120h/):
    metrics.json, region_metrics.csv, per_lead_metrics.csv,
    monthly_metrics.csv, finite_diagnostics.json, region_vocab.json

This module exposes ``evaluate(...)`` which the training loop calls every epoch,
and a CLI ``main()`` that loads a checkpoint and runs the same evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from plume.gridio import DEFAULT_EAST_ASIA_BOX, obs_daily_paths  # noqa: E402
from plume.metrics import (  # noqa: E402
    PM_THRESHOLDS, POLLUTANT_LABELS, binary_metrics,
    finalize_metrics, finalize_lead_metrics, finalize_region_metrics,
    write_json, write_region_csv,
)
from datetime import timedelta  # noqa: E402
from data.dataset import (  # noqa: E402
    DirectLeadDataset, GRID_NAME, KOREA_REGION_IDS, PM_VARS, H, W, parse_yyyymmddhh,
)
from models.model import build_model  # noqa: E402

_LOG_CLAMP = math.log1p(5000.0)

# CN dust-source corridor (paper region 3): InnerMongolia/Ningxia/Shanxi/Gansu/Shaanxi.
# MUST stay identical to DSC_IDS in tools/eval/ablation_full_metrics.py — the pooled
# "dsc" entry below is what makes per-epoch val cover region x metric x PM completely
# (per-province region_metrics.csv can NOT recover pooled F1 — F1 is nonlinear).
DSC_REGION_IDS = (21, 26, 29, 40, 45)


def pred_log_to_ugm3(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.expm1(np.clip(arr, -20.0, _LOG_CLAMP)), 0.0, None)


def load_region_vocab(obs_root: str, ref_ts) -> Dict[str, int]:
    try:
        meta = json.loads(Path(obs_daily_paths(obs_root, ref_ts, GRID_NAME)["meta"]).read_text())
        vocab = {str(k): int(v) for k, v in meta.get("region_vocab", {}).items()}
        vocab.setdefault("NO_REGION", 0)
        return vocab
    except Exception:
        return {"NO_REGION": 0}


def _binm_row(obs: np.ndarray, pred: np.ndarray, var: str) -> Dict[str, float]:
    m = binary_metrics(pred, obs, PM_THRESHOLDS[var])
    far_ratio = round(100.0 - float(m["precision"]), 4) if m["n"] else 0.0
    row = {
        "n": int(m["n"]), "f1": float(m["f1"]), "accuracy": float(m["accuracy"]),
        "precision": float(m["precision"]), "recall": float(m["recall"]),
        "fpr": float(m["false_alarm_rate"]), "far_ratio": far_ratio,
        "mae": round(float(np.mean(np.abs(pred - obs))), 4) if obs.size else float("nan"),
        "bias": round(float(np.mean(pred - obs)), 4) if obs.size else float("nan"),
        "rmse": round(float(np.sqrt(np.mean((pred - obs) ** 2))), 4) if obs.size else float("nan"),
    }
    # standard AQ-paper additions: continuous (r, R2, IOA) + categorical (CSI, ETS, HSS)
    if obs.size >= 2:
        op, pp = obs.astype(np.float64), pred.astype(np.float64)
        so, sp = op.std(), pp.std()
        r = float(((op - op.mean()) * (pp - pp.mean())).mean() / (so * sp)) if so > 0 and sp > 0 else 0.0
        om = op.mean()
        denom_ioa = float(np.sum((np.abs(pp - om) + np.abs(op - om)) ** 2))
        ioa = float(1.0 - np.sum((pp - op) ** 2) / denom_ioa) if denom_ioa > 0 else 0.0
        thr = PM_THRESHOLDS[var]
        po, pf = op > thr, pp > thr
        tp = int((po & pf).sum()); fp = int((~po & pf).sum())
        fn = int((po & ~pf).sum()); tn = int((~po & ~pf).sum())
        N = max(1, tp + fp + fn + tn)
        csi = 100.0 * tp / max(1, tp + fp + fn)
        ar = (tp + fp) * (tp + fn) / N                      # random hits
        ets = 100.0 * (tp - ar) / (tp + fp + fn - ar) if (tp + fp + fn - ar) != 0 else 0.0
        hss_d = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
        hss = 100.0 * 2.0 * (tp * tn - fp * fn) / hss_d if hss_d != 0 else 0.0
        row.update({"r": round(r, 4), "r2": round(r * r, 4), "ioa": round(ioa, 4),
                    "csi": round(csi, 3), "ets": round(ets, 3), "hss": round(hss, 3)})
    return row


@torch.no_grad()
def evaluate(model, dataset: DirectLeadDataset, device, *, step_hours: int = 6,
             region_vocab: Optional[Dict[str, int]] = None, out_dir: Optional[str] = None,
             write: bool = False, max_batches: int = 0, amp: bool = True,
             batch_size: int = 32, num_workers: int = 4, baseline: bool = True,
             tag: str = "", dump_counts: Optional[str] = None,
             dump_scores: Optional[str] = None) -> Dict:
    """Run full evaluation over ``dataset`` and return a summary dict.

    EA = OBS-valid cells inside the East-Asia box. Korea = EA cells with region
    id in 1..19. Per-lead / per-region / per-month tables are derived from the
    same accumulated EA-valid cells.
    """
    model.eval()
    tvars = dataset.target_vars
    ea_mask = torch.from_numpy(dataset.ea_mask).to(device)  # [H,W] bool
    q_labels = [f"q{int(round(t * 100)):02d}" for t in getattr(model, "q_levels", ()) or ()]

    # accumulators: per var, flat arrays of EA-valid cells
    acc = {v: {"obs": [], "pred": [], "per": [], "rid": [], "lead": [], "mon": []} for v in tvars}

    # optional per-(init,lead,var,region) sufficient statistics, enough to rebuild
    # every pooled binary/continuous metric except IOA -> initialization-block bootstrap
    cnt_acc: Dict = {}
    # optional per-(init,lead,var,region) label-split margin histograms for the
    # operating-point frontier: score = ln((p+1)/(thr+1)) so bin 0 boundary sits
    # exactly at the deployed decision (p > thr <=> score > 0). 320 interior bins
    # on [-4, 4] plus the two overflow bins; any monotone rescoring of p gives the
    # same ROC/PR family, so sweeping this margin IS the decision-offset sweep.
    sc_acc: Dict = {}
    SC_EDGES = np.linspace(-4.0, 4.0, 321)

    def _cnt_add(init_key: int, lead_k: int, v: str, o, p, r):
        thr = PM_THRESHOLDS[v]
        po, pf = o > thr, p > thr
        o64, p64 = o.astype(np.float64), p.astype(np.float64)
        if dump_scores:
            sc_bin = np.clip(np.digitize(
                np.log((p64 + 1.0) / (thr + 1.0)), SC_EDGES), 0, 321)
        for reg, m in (("ea", None),
                       ("kr", np.isin(r, KOREA_REGION_IDS)),
                       ("dsc", np.isin(r, DSC_REGION_IDS))):
            if m is None:
                oo, pp_, pom, pfm = o64, p64, po, pf
                binb = sc_bin if dump_scores else None
            else:
                if not m.any():
                    continue
                oo, pp_, pom, pfm = o64[m], p64[m], po[m], pf[m]
                binb = sc_bin[m] if dump_scores else None
            if dump_counts:
                row = cnt_acc.setdefault((init_key, lead_k, v, reg),
                                         np.zeros(11, np.float64))
                row += np.array([
                    float((pom & pfm).sum()), float((~pom & pfm).sum()),
                    float((pom & ~pfm).sum()), float((~pom & ~pfm).sum()),
                    float(oo.size), oo.sum(), pp_.sum(),
                    (oo ** 2).sum(), (pp_ ** 2).sum(), (oo * pp_).sum(),
                    np.abs(pp_ - oo).sum()])
            if dump_scores:
                h = sc_acc.setdefault((init_key, lead_k, v, reg),
                                      np.zeros((2, 322), np.float32))
                np.add.at(h[0], binb[~pom], 1.0)
                np.add.at(h[1], binb[pom], 1.0)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True, drop_last=False)
    autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if (amp and device.type == "cuda") \
        else torch.autocast(device_type="cpu", enabled=False)

    nb = 0
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        pm0 = batch["pm0_log"].to(device, non_blocking=True)
        lead = batch["lead_step"].to(device, non_blocking=True)
        with autocast:
            out = model(x, pm0, lead)
        # JOINT-LEAD model: one forward emits every lead; unpack [B,T,P,H,W] on CPU.
        pj = out.get("pred_log_joint")
        if pj is not None:
            pj_ug = np.clip(np.expm1(np.clip(pj.float().cpu().numpy(), -20.0, _LOG_CLAMP)), 0.0, None)
            per_np = np.clip(np.expm1(np.clip(pm0.float().cpu().numpy(), -20.0, _LOG_CLAMP)), 0.0, None)
            obs_np = batch["target_ugm3"].numpy()          # [B,T,P,H,W]
            msk_np = batch["target_mask"].numpy() > 0.5
            rid_np = batch["region_id"].numpy()            # [B,H,W]
            tts = batch["target_times"].numpy()            # [B,T]
            ea_np = dataset.ea_mask
            for pi, v in enumerate(tvars):
                for b in range(pj_ug.shape[0]):
                    for t in range(pj_ug.shape[1]):
                        sel = msk_np[b, t, pi] & ea_np
                        if not sel.any():
                            continue
                        acc[v]["obs"].append(obs_np[b, t, pi][sel].astype(np.float32))
                        acc[v]["pred"].append(pj_ug[b, t, pi][sel].astype(np.float32))
                        acc[v]["per"].append(per_np[b, pi][sel].astype(np.float32))
                        acc[v]["rid"].append(rid_np[b][sel].astype(np.int16))
                        n = int(sel.sum())
                        acc[v]["lead"].append(np.full(n, t + 1, np.int16))
                        acc[v]["mon"].append(np.full(n, parse_yyyymmddhh(int(tts[b, t])).month, np.int8))
                        if dump_counts or dump_scores:
                            _idt = (parse_yyyymmddhh(int(tts[b, t]))
                                    - timedelta(hours=(t + 1) * step_hours))
                            _cnt_add(int(_idt.strftime("%Y%m%d%H")), t + 1, v,
                                     obs_np[b, t, pi][sel], pj_ug[b, t, pi][sel],
                                     rid_np[b][sel])
            nb += 1
            if max_batches and nb >= max_batches:
                break
            continue
        pred_log = out["pred_log"].float()
        pred_ug = torch.clamp(torch.expm1(torch.clamp(pred_log, -20.0, _LOG_CLAMP)), min=0.0)
        per_ug = torch.clamp(torch.expm1(torch.clamp(pm0, -20.0, _LOG_CLAMP)), min=0.0)
        pq_ug = None
        if q_labels and out.get("pred_log_q") is not None:
            pq_ug = torch.clamp(torch.expm1(torch.clamp(out["pred_log_q"].float(),
                                                        -20.0, _LOG_CLAMP)), min=0.0)
        # event-frontier accumulation is OPT-IN (model.eval_event_frontier, set by runs
        # trained with --lambda-far-prob) — 3 extra full-year streams otherwise wasted.
        ev_probs = (torch.sigmoid(out["event_logits"].float())
                    if (getattr(model, "eval_event_frontier", False)
                        and out.get("event_logits") is not None) else None)
        obs = batch["target_ugm3"].to(device)
        tmask = batch["target_mask"].to(device) > 0.5
        rid = batch["region_id"].to(device)               # [B,H,W]
        leads = batch["lead_step"].cpu().numpy()
        mons = np.array([parse_yyyymmddhh(int(t)).month for t in batch["target_time"].cpu().numpy()])

        valid = tmask & ea_mask[None, None]                # [B,P,H,W]
        for pi, v in enumerate(tvars):
            vmask = valid[:, pi]                            # [B,H,W]
            for b in range(x.shape[0]):
                sel = vmask[b]
                if not bool(sel.any()):
                    continue
                o = obs[b, pi][sel].cpu().numpy()
                p = pred_ug[b, pi][sel].cpu().numpy()
                pe = per_ug[b, pi][sel].cpu().numpy()
                r = rid[b][sel].cpu().numpy()
                acc[v]["obs"].append(o.astype(np.float32))
                acc[v]["pred"].append(p.astype(np.float32))
                acc[v]["per"].append(pe.astype(np.float32))
                acc[v]["rid"].append(r.astype(np.int16))
                acc[v]["lead"].append(np.full(o.shape, leads[b], np.int16))
                acc[v]["mon"].append(np.full(o.shape, mons[b], np.int8))
                if dump_counts or dump_scores:
                    _idt = (parse_yyyymmddhh(int(batch["target_time"][b]))
                            - timedelta(hours=int(leads[b]) * step_hours))
                    _cnt_add(int(_idt.strftime("%Y%m%d%H")), int(leads[b]), v, o, p, r)
                if pq_ug is not None:
                    for qi, lab in enumerate(q_labels):
                        acc[v].setdefault(f"pred_{lab}", []).append(
                            pq_ug[b, qi, pi][sel].cpu().numpy().astype(np.float32))
                if ev_probs is not None:
                    # event-head decision frontiers: cast prob>=tau into pseudo-concentrations
                    # (thr+1 fires / thr-1 not) so the frontier reuses the binary-metric path.
                    # F1/recall/FAR are exact; mae/bias/rmse for these rows are meaningless.
                    thrv = PM_THRESHOLDS[v]
                    pv = ev_probs[b, pi][sel].cpu().numpy()
                    for tau, lab in ((0.3, "e30"), (0.5, "e50"), (0.7, "e70")):
                        acc[v].setdefault(f"pred_{lab}", []).append(
                            np.where(pv >= tau, thrv + 1.0, max(thrv - 1.0, 0.0)).astype(np.float32))
        nb += 1
        if max_batches and nb >= max_batches:
            break

    if dump_counts and cnt_acc:
        keys = sorted(cnt_acc)
        Path(dump_counts).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dump_counts,
            init=np.array([k[0] for k in keys], np.int64),
            lead=np.array([k[1] for k in keys], np.int16),
            var=np.array([k[2] for k in keys]),
            region=np.array([k[3] for k in keys]),
            stats=np.stack([cnt_acc[k] for k in keys]),
            columns=np.array(["tp", "fp", "fn", "tn", "n", "sum_o", "sum_p",
                              "sum_oo", "sum_pp", "sum_op", "sum_abserr"]))
    if dump_scores and sc_acc:
        keys = sorted(sc_acc)
        Path(dump_scores).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dump_scores,
            init=np.array([k[0] for k in keys], np.int64),
            lead=np.array([k[1] for k in keys], np.int16),
            var=np.array([k[2] for k in keys]),
            region=np.array([k[3] for k in keys]),
            hist=np.stack([sc_acc[k] for k in keys]),     # [N, 2(neg,pos), 322]
            edges=SC_EDGES)

    return _finalize_acc(acc, tvars, region_vocab, out_dir, write, tag, step_hours, baseline)


def _finalize_acc(acc, tvars, region_vocab, out_dir, write, tag, step_hours, baseline):
    """Concatenate accumulated EA-valid cells -> pooled/lead/region/month metrics +
    files. Shared by direct (evaluate) and rollout (rollout_evaluate)."""
    cat = {}
    for v in tvars:
        if acc[v]["obs"]:
            cat[v] = {k: np.concatenate(acc[v][k]) for k in acc[v]}
        else:
            cat[v] = {k: np.array([], dtype=np.float32) for k in acc[v]}

    # ---- pooled EA + Korea headline (model & persistence) ----------------
    summary: Dict = {"regions": {}, "model": {}, "persistence": {}}
    region_vocab = region_vocab or {"NO_REGION": 0}

    def pooled(region: str, src: str):
        res = {}
        for v in tvars:
            c = cat[v]
            if c["obs"].size == 0:
                res[v] = _binm_row(np.array([]), np.array([]), v); continue
            if region == "korea":
                rm = np.isin(c["rid"], np.array(KOREA_REGION_IDS, np.int16))
            elif region == "dsc":
                rm = np.isin(c["rid"], np.array(DSC_REGION_IDS, np.int16))
            else:
                rm = np.ones(c["obs"].shape, bool)
            o = c["obs"][rm]
            p = (c["pred"] if src == "model" else c["per"])[rm]
            res[v] = _binm_row(o, p, v)
        return res

    summary["model"]["eastasia"] = pooled("eastasia", "model")
    summary["model"]["korea"] = pooled("korea", "model")
    summary["model"]["dsc"] = pooled("dsc", "model")
    if baseline:
        summary["persistence"]["eastasia"] = pooled("eastasia", "persistence")
        summary["persistence"]["korea"] = pooled("korea", "persistence")
        summary["persistence"]["dsc"] = pooled("dsc", "persistence")

    # per-quantile (pred_q*) AND event-head (pred_e*) decision frontiers: pooled EA + Korea
    qkeys = sorted({k for v_ in tvars for k in cat[v_]
                    if k.startswith("pred_q") or k.startswith("pred_e")})
    if qkeys:
        kr_ids = np.array(KOREA_REGION_IDS, np.int16)
        summary["model_q"] = {}
        dsc_ids = np.array(DSC_REGION_IDS, np.int16)
        for qk in qkeys:
            entry = {"eastasia": {}, "korea": {}, "dsc": {}}
            for v in tvars:
                c = cat[v]
                if c["obs"].size == 0 or qk not in c:
                    continue
                entry["eastasia"][v] = _binm_row(c["obs"], c[qk], v)
                rm = np.isin(c["rid"], kr_ids)
                entry["korea"][v] = _binm_row(c["obs"][rm], c[qk][rm], v)
                rd = np.isin(c["rid"], dsc_ids)
                entry["dsc"][v] = _binm_row(c["obs"][rd], c[qk][rd], v)
            summary["model_q"][qk[len("pred_"):]] = entry

    if not write:
        return summary

    # ---- detailed tables for disk (model, EastAsia) ----------------------
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # FULL pooled rows incl. extended metrics (r/R2/IOA/CSI/ETS/HSS) — the legacy
    # metrics.json blocks below use the aurora finalize path and drop the new keys.
    write_json(out / f"metrics_extended{tag}.json",
               {"model": summary["model"], "persistence": summary.get("persistence", {}),
                "model_q": summary.get("model_q", {})})

    def _write_csv(paths: List[Path], fieldnames: List[str], rows: List[Dict]):
        for pth in paths:
            with open(pth, "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=fieldnames)
                wr.writeheader()
                for r in rows:
                    wr.writerow({k: r.get(k) for k in fieldnames})

    y_true = {v: [cat[v]["obs"]] for v in tvars}
    y_pred = {v: [cat[v]["pred"]] for v in tvars}
    metrics = finalize_metrics(y_true, y_pred, tvars)
    metrics_out = {
        "eastasia": metrics,
        "eastasia_korea": {v: summary["model"]["korea"][v] for v in tvars},
        "eastasia_dsc": {v: summary["model"]["dsc"][v] for v in tvars},
        "persistence_eastasia": summary["persistence"].get("eastasia", {}),
        "summary": summary["model"],
    }
    write_json(out / f"val_metrics{tag}.json", metrics_out)
    write_json(out / "metrics.json", metrics_out)   # baseline-compatible alias

    lead_store = {v: {} for v in tvars}
    by_region = {v: {} for v in tvars}
    for v in tvars:
        c = cat[v]
        if c["obs"].size == 0:
            continue
        for t in np.unique(c["lead"]):
            sel = c["lead"] == t
            lead_store[v][int(t) - 1] = ([c["obs"][sel]], [c["pred"][sel]])
        for rd in np.unique(c["rid"]):
            if int(rd) <= 0:
                continue
            sel = c["rid"] == rd
            by_region[v][int(rd)] = ([c["obs"][sel]], [c["pred"][sel]])

    # per-lead (11-column subset matching baseline per_lead_metrics.csv)
    lead_rows = finalize_lead_metrics(lead_store, step_hours=step_hours, variables=tvars)
    lead_cols = ["variable", "lead_index", "lead_hour", "n", "mae", "rmse", "bias",
                 "f1", "accuracy", "false_alarm_rate", "detection_rate"]
    _write_csv([out / f"val_lead_metrics{tag}.csv", out / "per_lead_metrics.csv"], lead_cols, lead_rows)

    region_rows = finalize_region_metrics(by_region, region_vocab, tvars)
    write_region_csv(out / f"val_region_metrics{tag}.csv", region_rows)
    write_region_csv(out / "region_metrics.csv", region_rows)

    # monthly table (model, EastAsia) — both FAR conventions
    mcols = ["variable", "month", "n", "f1", "recall", "precision", "fpr",
             "far_ratio", "accuracy", "mae", "rmse", "bias"]
    mrows = []
    for v in tvars:
        c = cat[v]
        if c["obs"].size == 0:
            continue
        for mo in range(1, 13):
            sel = c["mon"] == mo
            if not sel.any():
                continue
            row = _binm_row(c["obs"][sel], c["pred"][sel], v)
            mrows.append({"variable": POLLUTANT_LABELS.get(v, v), "month": mo,
                          **{k: row[k] for k in mcols if k in row}})
    _write_csv([out / f"val_monthly_metrics{tag}.csv", out / "monthly_metrics.csv"], mcols, mrows)

    finite = {v: {"n": int(cat[v]["obs"].size)} for v in tvars}
    write_json(out / f"finite_diagnostics{tag}.json", finite)
    write_json(out / "region_vocab.json", region_vocab)
    return summary


@torch.no_grad()
def joint_predict_init(model, dataset, init, device, amp=True):
    """Single forward of a joint-lead model for one init -> pred_ug [P,T,H,W] (viz)."""
    it = dataset[dataset.joint_index_of(init)]
    ac = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
          if (amp and device.type == "cuda") else torch.autocast(device_type="cpu", enabled=False))
    with ac:
        out = model(it["x"][None].to(device), it["pm0_log"][None].to(device),
                    torch.tensor([0], device=device))
    pj = out["pred_log_joint"][0].float().cpu().numpy()          # [T,P,H,W]
    return np.clip(np.expm1(np.clip(pj.transpose(1, 0, 2, 3), -20.0, _LOG_CLAMP)), 0.0, None)


# ---------------------------------------------------------------------------
# Rollout (autoregressive) inference — paradigm ablation vs direct
# ---------------------------------------------------------------------------
def _locf_base_ug(dataset, hr, hv, tvars):
    base0 = np.zeros((dataset.P, H, W), np.float32)
    for pi, v in enumerate(tvars):
        ci = PM_VARS.index(v)
        b = np.full((H, W), dataset.stats[f"{v}_log_mean"], np.float32)
        for fi in range(dataset.nf):
            if hv[ci, fi].any():
                b = np.where(hv[ci, fi], hr[ci, fi], b)
        base0[pi] = np.clip(np.expm1(np.clip(b, -20.0, _LOG_CLAMP)), 0.0, None)
    return base0


@torch.no_grad()
def rollout_predict_init(model, dataset, init, device, max_steps, amp=True):
    """Autoregressive: predict +step, slide the history window, repeat. Returns
    pred_ug [P, max_steps, H, W] (single-step model rolled out)."""
    hr, hv = dataset.real_history(init)                    # [2,nf,H,W]
    ac = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
          if (amp and device.type == "cuda") else torch.autocast(device_type="cpu", enabled=False))
    preds = np.zeros((dataset.P, max_steps, H, W), np.float32)
    lead1 = torch.tensor([1], device=device)
    for s in range(1, max_steps + 1):
        tt = init + timedelta(hours=s * dataset.step_hours)
        x, pm0_log = dataset.assemble_rollout_input(hr, hv, tt)
        with ac:
            out = model(torch.from_numpy(x)[None].to(device),
                        torch.from_numpy(pm0_log)[None].to(device), lead1)
        pl = out["pred_log"][0].float().cpu().numpy()      # [P,H,W] log1p
        preds[:, s - 1] = np.clip(np.expm1(np.clip(pl, -20.0, _LOG_CLAMP)), 0.0, None)
        hr = np.concatenate([hr[:, 1:], pl[:, None]], axis=1)            # slide + append prediction
        hv = np.concatenate([hv[:, 1:], np.ones((2, 1, H, W), bool)], axis=1)
    return preds


@torch.no_grad()
def rollout_evaluate(model, dataset, device, *, step_hours=6, region_vocab=None, out_dir=None,
                     write=False, max_batches=0, amp=True, batch_size=32, num_workers=4,
                     baseline=True, tag="") -> Dict:
    """Full-year rollout evaluation; same metrics/files as evaluate()."""
    model.eval()
    tvars = dataset.target_vars
    ea = dataset.ea_mask
    T = dataset.max_lead_steps
    acc = {v: {"obs": [], "pred": [], "per": [], "rid": [], "lead": [], "mon": []} for v in tvars}
    inits = dataset.unique_inits
    if max_batches:
        inits = inits[:max_batches]
    for init in inits:
        preds = rollout_predict_init(model, dataset, init, device, T, amp)   # [P,T,H,W]
        base0 = _locf_base_ug(dataset, *dataset.real_history(init), tvars)
        for s in range(1, T + 1):
            tt = init + timedelta(hours=s * step_hours)
            pm_t, m_t, reg_t = dataset._obs_pm_at(tt)
            for pi, v in enumerate(tvars):
                ci = PM_VARS.index(v)
                sel = m_t[ci] & ea
                if not sel.any():
                    continue
                acc[v]["obs"].append(pm_t[ci][sel].astype(np.float32))
                acc[v]["pred"].append(preds[pi, s - 1][sel].astype(np.float32))
                acc[v]["per"].append(base0[pi][sel].astype(np.float32))
                acc[v]["rid"].append(reg_t[sel].astype(np.int16))
                acc[v]["lead"].append(np.full(int(sel.sum()), s, np.int16))
                acc[v]["mon"].append(np.full(int(sel.sum()), tt.month, np.int8))
    return _finalize_acc(acc, tvars, region_vocab, out_dir, write, tag, step_hours, baseline)


def _fmt(r: Dict[str, float]) -> str:
    return (f"F1={r['f1']:.2f} rec={r['recall']:.2f} far={r['far_ratio']:.2f} "
            f"fpr={r['fpr']:.2f} acc={r['accuracy']:.2f} bias={r['bias']:+.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--obs-root", default="data/obs_asia_1h_0p25")
    ap.add_argument("--cmaq-root", default="data/cmaq_asia_1h_0p25")
    ap.add_argument("--val-start", default="2023010100")
    ap.add_argument("--val-end", default="2023123123")
    ap.add_argument("--step-hours", type=int, default=6)
    ap.add_argument("--max-lead-steps", type=int, default=20)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]

    ds = DirectLeadDataset(obs_root=args.obs_root, cmaq_root=args.cmaq_root,
                           start=args.val_start, end=args.val_end, norm_stats=ckpt["norm_stats"],
                           step_hours=args.step_hours, max_lead_steps=args.max_lead_steps,
                           target_vars=cfg["target_vars"], use_cmaq=cfg.get("use_cmaq", False),
                           residual_base=cfg.get("residual_base", "persistence"),
                           use_cmaq_components=cfg.get("use_cmaq_components", False),
                           speciated=cfg.get("speciated", False),
                           causal_student=cfg.get("causal_student", False), fused_init=cfg.get("fused_init", False),
                           init_species=cfg.get("init_species", False),
                           init_species_subset=cfg.get("init_species_subset", "all"),
                           init_gas=cfg.get("init_gas", False), init_met=cfg.get("init_met", False),
                           obs_gas=cfg.get("obs_gas", False),
                           chem_prompt=cfg.get("chem_prompt", False),
        unc_input=cfg.get("unc_input", False),
        unc_station_hist=cfg.get("unc_station_hist", False),
        uncertainty_feedback=cfg.get("transfer_uncertainty", False),
        uncertainty_feedback_mode=cfg.get("uncertainty_feedback_mode", "mdn5"),
                           flow_prompt=cfg.get("flow_prompt", False),
                           flow_lead_cap=cfg.get("flow_lead_cap", 0),
                           flow_adv_gate=cfg.get("flow_adv_gate", False), flow_adv_gate_floor=cfg.get("flow_adv_gate_floor", 0.0),
                           self_prompt=cfg.get("self_prompt", False),
                           action_feedback_ch=(10 if cfg.get("action_feedback_mode") == "world" else 8 if cfg.get("action_feedback_mode") in ("mid", "gap", "rand") else 12 if cfg.get("action_feedback_mode") == "randunc2" else 11 if cfg.get("action_feedback_mode") == "randunc" else 4 if cfg.get("action_feedback_mode") == "unconly" else 8 if cfg.get("action_feedback_mode") in ("certgate", "zerofb", "shufact", "noisefb") else 2 if cfg.get("action_feedback_mode") == "fieldfb"
                            else 6 if cfg.get("action_feedback_mode") in ("flow", "decision", "chain", "randpure")
                                               else (6 if cfg.get("action_levels") == "v2" else 4)
                                               + len(cfg.get("target_vars", ["a","b"])))
                           if cfg.get("action_feedback") else 0,
                           self_prompt_mode=cfg.get("self_prompt_mode", "v2"),
                           joint_leads=cfg.get("joint_leads", False),
                           history_offsets=cfg.get("history_offsets"),
                           trend_features=cfg.get("trend_features", False),
                           train=False, augment=False)
    model = build_model(cfg["model"], cfg["cin"], num_pollutants=len(cfg["target_vars"]),
                        width=cfg.get("width"), max_lead_steps=cfg["max_lead_steps"],
                        n_blocks=cfg.get("n_blocks", 9), event_head=cfg.get("event_head", True),
                        bounded_residual=cfg.get("bounded_residual", False),
                        residual_scale_init=cfg.get("residual_scale_init", 0.07),
                        temporal_encoder=cfg.get("temporal_encoder", "none"),
                        hist_layout=ds.hist_layout,
                        action_head=cfg.get("action_head", False),
                        action_scale_init=cfg.get("action_scale_init", 0.12),
                        action_gated=cfg.get("action_gated", False),
                        physchem_repa=cfg.get("physchem_repa", False),
                        global_mixer=cfg.get("global_mixer", "none"),
                        object_action=cfg.get("object_action", False),
                        fine_coarse_head=cfg.get("fine_coarse_head", False),
                        fine_coarse_interact=cfg.get("fine_coarse_interact", False),
                        event_bias=cfg.get("pevent_bias", False),
                        event_dual=cfg.get("pevent_dual", False),
                        action_levels=cfg.get("action_levels", "v1"),
                    cond_branch=cfg.get("cond_branch", "none"),
                    cond_idx=(_COND_IDX(ds, cfg) if cfg.get("cond_branch", "none") != "none" else None),
                    cond_inject=cfg.get("cond_inject", "std"),
                    cond_lead_gate=cfg.get("cond_lead_gate", False),
                    cond_head_split=cfg.get("cond_head_split", False),
                    cond_xattn=cfg.get("cond_xattn", False),
                        world_state=(cfg.get("action_feedback_mode") == "world"),
                        action_moe=cfg.get("action_moe", 0),
                        film_extra_dim=(6 if cfg.get("film_decision") else 0),
                        use_afno=cfg.get("use_afno", False),
                        quantile_head=cfg.get("quantile_head", False),
                        quantile_levels=tuple(cfg.get("quantile_levels") or (0.25, 0.75, 0.9)),
                        coarse_additive=cfg.get("coarse_additive", False),
                        coarse_gate_kernel=cfg.get("coarse_gate_kernel", 63),
                        joint_decode=cfg.get("joint_leads", False),
                        margin_station_gate=cfg.get("margin_station_gate", False),
                        margin_station_kappa=cfg.get("margin_station_kappa", False),
                        station_idx=(_STATION_IDX(ds, cfg)
                                     if (cfg.get("margin_station_gate") or cfg.get("margin_station_kappa"))
                                     else None),
                        unc_mdn=cfg.get("unc_mdn", False),
                        mdn_pi_init=cfg.get("mdn_pi_init", 0.10),
                        mdn_delta_init=cfg.get("mdn_delta_init", 0.50),
                        mdn_kappa_init=cfg.get("mdn_kappa_init", 0.4),
                        mdn_margin_free=cfg.get("mdn_margin_free", False),
                        mdn_faithful=cfg.get("mdn_faithful", False),
                        mdn_mean_preserving=cfg.get("mdn_mean_preserving", False),
                        mdn_decision=cfg.get("mdn_decision", "margin"),
                        thresholds=[PM_THRESHOLDS[v] for v in cfg["target_vars"]])
    if cfg.get("self_prompt", False):
        from models.model import SelfPromptWrapper
        _names = ds.channel_names()
        _self_idx = [i for i, n in enumerate(_names) if n.startswith("self_")]
        _fuv = [_names.index(f"flow_{c}_{v}") for v in cfg["target_vars"] for c in ("u", "v")]
        nsd = ckpt["norm_stats"]
        model = SelfPromptWrapper(model, _self_idx, _fuv,
                                  [nsd["pm2p5_log_mean"], nsd["pm10_log_mean"]],
                                  [nsd["pm2p5_log_std"], nsd["pm10_log_std"]],
                                  mode=cfg.get("self_prompt_mode", "v2"))
    if cfg.get("action_feedback", False):
        from models.model import ActionFeedbackWrapper
        _names = ds.channel_names()
        _fb = [i for i, n in enumerate(_names) if n.startswith("actfb_")]
        _fuv = ([_names.index(f"flow_{c}_{v}") for v in cfg["target_vars"] for c in ("u", "v")]
                if cfg.get("flow_prompt") else None)
        model = ActionFeedbackWrapper(model, _fb, mode=cfg.get("action_feedback_mode", "raw"),
                                  unc_err_idx=([_names.index(f"unc_err_{v}") for v in cfg["target_vars"]]
                                               if (cfg.get("unc_adv") and cfg.get("unc_input")) else None),
                                  film_stats=bool(cfg.get("film_decision")),
                                      flow_uv_idx=_fuv,
                                      unc_fb_idx=[i for i, n in enumerate(_names) if n.startswith("uncfb_")],
                                      unc_mode=cfg.get("uncertainty_feedback_mode", "mdn5"),
                                      unc_control=cfg.get("uncertainty_control", "none"))
    model.load_state_dict(ckpt["model"])
    model.eval_event_frontier = cfg.get("lambda_far_prob", 0.0) > 0
    model.to(device)
    base_label = "cmaq" if cfg.get("residual_base") == "cmaq" else "persist"
    print(f"[eval] val samples: {len(ds)}  channels: {ds.num_channels}")
    rv = load_region_vocab(args.obs_root, ds.unique_inits[0] if ds.unique_inits else None)
    summary = evaluate(model, ds, device, step_hours=args.step_hours, region_vocab=rv,
                       out_dir=args.out_dir, write=True, max_batches=args.max_batches,
                       batch_size=args.batch_size, num_workers=args.num_workers)
    for v in ds.target_vars:
        print(f"  EA  {v}: {_fmt(summary['model']['eastasia'][v])}")
        print(f"  KR  {v}: {_fmt(summary['model']['korea'][v])}")
        print(f"  DSC {v}: {_fmt(summary['model']['dsc'][v])}")
        print(f"  {base_label}EA {v}: {_fmt(summary['persistence']['eastasia'][v])}")
        for qlab, entry in summary.get("model_q", {}).items():
            if entry["eastasia"].get(v):
                print(f"  EA  {v} [{qlab}]: {_fmt(entry['eastasia'][v])}")


if __name__ == "__main__":
    main()
