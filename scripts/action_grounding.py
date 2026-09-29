#!/usr/bin/env python
"""Action monotonicity + physical grounding of the correction state P.

Two analyses in one pass over a year (feedback Sections 9.1 and 9.2), on frozen
deployed weights:

E2 ACTION MONOTONICITY. The relayed P state carries typed action channels
(0 ampP, 1 supP, 2 polarity = amp-sup, 3 activity) alongside content channels
(4-5 draft event probability, 6-7 applied log-residual). For each sample the
assembled state is re-injected with ONLY the four typed channels commanded to a
level c in {-1,-0.5,0,+0.5,+1} (amp=max(c,0), sup=max(-c,0), pol=c, act=|c|),
content channels untouched. If P is an action representation rather than an
arbitrarily named latent, the target decision margin must respond monotonically:
commanding AMPLIFY raises it, SUPPRESS lowers it. Reported per region x
pollutant x lead band, on all valid cells and on the contestable subset
(|baseline margin| < 0.2, i.e. cells the command can actually flip), with the
per-cell sign-consistency fraction and the decision flip rates.

E4 PHYSICAL GROUNDING. From the same baseline pass, the model's own action
probabilities are binned by an issue-time composition proxy (coarse fraction
(PM10-PM2.5)/PM10 from the initialization field) and by season, giving
P(AMPLIFY | composition, season) curves. This is evidence alignment, not
causality.

Usage (repo root):
  python tools/eval/action_response.py --ckpt <fcV1 best_composite> --year 2023 \
      --stride 3 --out runs/analysis/action_response_2023_s20260702.npz
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from plume.loader import build_dataset as _make_ds, build_model_from_ckpt as _build  # noqa: E402
from evaluate import (KOREA_REGION_IDS, DSC_REGION_IDS,   # noqa: E402
                                  PM_THRESHOLDS, parse_yyyymmddhh)

LEVELS = (-1.0, -0.5, 0.0, 0.5, 1.0)
BANDS = {"short_06_36h": (1, 6), "mid_42_78h": (7, 13), "long_84_120h": (14, 20)}
VARS = ("pm2p5", "pm10")
REGIONS = ("ea", "kr", "dsc")
CONTEST = 0.2                      # |margin| below this = decision-contestable
NQ = 5                             # composition quantile bins


def band_of(k: int) -> str:
    for name, (lo, hi) in BANDS.items():
        if lo <= k <= hi:
            return name
    return "long_84_120h"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--year", default="2023")
    ap.add_argument("--stride", type=int, default=3,
                    help="keep every Nth initialization (runtime control)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grounding-only", action="store_true",
                    help="skip the commanded-action interventions (E2) and keep "
                         "only the baseline pass that builds the E4 curves")
    args = ap.parse_args()
    dev = torch.device("cuda")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ds = _make_ds(ck, ck["config"], f"{args.year}010100", f"{args.year}123123")
    model = _build(ck, ck["config"], ds, dev)
    model.eval()
    assert hasattr(model, "unc_control"), "needs an ActionFeedbackWrapper checkpoint"
    step_hours = int(ck["config"].get("step_hours", 6))
    ea_mask = torch.from_numpy(ds.ea_mask).to(dev)

    # accumulators: (region, var, band, level) -> [sum d_margin, n, n_sign_ok,
    #                                              n_flip_fire, n_flip_off]
    acc: dict = {}
    accC: dict = {}                # same, restricted to contestable cells
    # E4: (var, season, comp-quantile) -> [sum ampP, sum supP, sum activity, n]
    ground: dict = {}
    qedges = None

    def add(store, key, dm, ok, ff, fo):
        row = store.setdefault(key, np.zeros(5, np.float64))
        row += np.array([float(dm.sum()), float(dm.size), float(ok.sum()),
                         float(ff.sum()), float(fo.sum())])

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    thr = torch.tensor([PM_THRESHOLDS[v] for v in VARS], device=dev).view(1, 2, 1, 1)
    nb = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for batch in loader:
            init_ids = batch["init_time"].numpy()
            keep = (np.arange(len(init_ids)) >= 0)
            if args.stride > 1:                       # subsample by init index
                keep = (init_ids // 100 % args.stride) == 0
            if not keep.any():
                continue
            sel = torch.from_numpy(np.where(keep)[0])
            x = batch["x"][sel].to(dev, non_blocking=True)
            pm0 = batch["pm0_log"][sel].to(dev, non_blocking=True)
            lead = batch["lead_step"][sel].to(dev, non_blocking=True)
            rid = batch["region_id"][sel].to(dev)
            model.fb_override = None
            out = model(x, pm0, lead)
            fb = out["transported_action"].float()            # [B,8,H,W]
            pl = out["pred_log"].float()
            ug = torch.clamp(torch.expm1(torch.clamp(pl, -20, 8.6)), min=0.0)
            m0 = torch.log((ug + 1.0) / (thr + 1.0))          # [B,2,H,W] margins

            # ---- E4 grounding (baseline pass only) -------------------------
            ug0 = torch.clamp(torch.expm1(torch.clamp(pm0[:, :2], -20, 8.6)), min=0.0)
            coarse = ((ug0[:, 1] - ug0[:, 0])
                      / torch.clamp(ug0[:, 1], min=1.0)).clamp(0, 1)   # [B,H,W]
            if qedges is None:
                qedges = torch.quantile(
                    coarse[ea_mask.expand_as(coarse)].float()[:200000],
                    torch.linspace(0, 1, NQ + 1, device=dev)).cpu().numpy()
            months = np.array([parse_yyyymmddhh(int(t)).month
                               for t in batch["target_time"][sel].numpy()])
            season = np.where(np.isin(months, [3, 4, 5]), "MAM",
                              np.where(np.isin(months, [6, 7, 8]), "JJA",
                                       np.where(np.isin(months, [9, 10, 11]),
                                                "SON", "DJF")))
            qb = torch.bucketize(coarse, torch.tensor(qedges[1:-1], device=dev))
            for b in range(x.shape[0]):
                mm = ea_mask
                for q in range(NQ):
                    sq = mm & (qb[b] == q)
                    n = int(sq.sum())
                    if n == 0:
                        continue
                    for reg in REGIONS:
                        rm2 = (mm if reg == "ea" else (mm & torch.isin(
                            rid[b], torch.tensor(
                                KOREA_REGION_IDS if reg == "kr"
                                else DSC_REGION_IDS, device=dev))))
                        sq2 = sq & rm2
                        n2 = int(sq2.sum())
                        if n2 == 0:
                            continue
                        key = (f"{reg}|{season[b]}", q)
                        row = ground.setdefault(key, np.zeros(4, np.float64))
                        row += np.array([float(fb[b, 0][sq2].sum()),
                                         float(fb[b, 1][sq2].sum()),
                                         float(fb[b, 3][sq2].sum()), float(n2)])

            # ---- E2 commanded-action response ------------------------------
            for c in ([] if args.grounding_only else LEVELS):
                fbc = fb.clone()
                fbc[:, 0] = max(c, 0.0)
                fbc[:, 1] = max(-c, 0.0)
                fbc[:, 2] = c
                fbc[:, 3] = abs(c)
                model.fb_override = fbc
                oc = model(x, pm0, lead)
                ugc = torch.clamp(torch.expm1(torch.clamp(
                    oc["pred_log"].float(), -20, 8.6)), min=0.0)
                mc = torch.log((ugc + 1.0) / (thr + 1.0))
                dm = mc - m0
                for b in range(x.shape[0]):
                    k = int(lead[b].item())
                    bd = band_of(k)
                    for vi, v in enumerate(VARS):
                        base = m0[b, vi]
                        d = dm[b, vi]
                        exp_sign = (d > 0) if c > 0 else (
                            (d < 0) if c < 0 else (d.abs() < 1e-6))
                        ff = (base <= 0) & (mc[b, vi] > 0)
                        fo = (base > 0) & (mc[b, vi] <= 0)
                        cont = base.abs() < CONTEST
                        for reg in REGIONS:
                            rm = (ea_mask if reg == "ea" else
                                  (ea_mask & torch.isin(
                                      rid[b], torch.tensor(
                                          KOREA_REGION_IDS if reg == "kr"
                                          else DSC_REGION_IDS, device=dev))))
                            if not bool(rm.any()):
                                continue
                            add(acc, (reg, v, bd, c), d[rm].cpu().numpy(),
                                exp_sign[rm].cpu().numpy(), ff[rm].cpu().numpy(),
                                fo[rm].cpu().numpy())
                            cm = rm & cont
                            if bool(cm.any()):
                                add(accC, (reg, v, bd, c), d[cm].cpu().numpy(),
                                    exp_sign[cm].cpu().numpy(),
                                    ff[cm].cpu().numpy(), fo[cm].cpu().numpy())
            model.fb_override = None
            nb += 1
            if nb % 50 == 0:
                print(f"[{nb}] batches", flush=True)

    def pack(store):
        keys = sorted(store, key=lambda k: (k[0], k[1], k[2], k[3]))
        if not keys:                       # --grounding-only leaves these empty
            return np.array([], dtype="<U1"), np.zeros((0, 5))
        return (np.array([f"{a}|{b}|{c}|{d}" for a, b, c, d in keys]),
                np.stack([store[k] for k in keys]))
    k1, v1 = pack(acc)
    k2, v2 = pack(accC)
    gk = sorted(ground)
    if not gk:
        raise SystemExit("no grounding cells accumulated (stride too large?)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out, all_keys=k1, all_stats=v1, cont_keys=k2, cont_stats=v2,
        ground_keys=np.array([f"{s}|{q}" for s, q in gk]),
        ground_stats=np.stack([ground[k] for k in gk]),
        qedges=np.array(qedges), levels=np.array(LEVELS),
        cols=np.array(["sum_dmargin", "n", "n_sign_ok", "n_flip_fire",
                       "n_flip_off"]))
    print(f"done -> {args.out}  ({nb} batches)")


if __name__ == "__main__":
    main()
