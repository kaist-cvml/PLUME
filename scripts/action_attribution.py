#!/usr/bin/env python
"""Do the CHEMICAL/PHYSICAL input channels actually STEER the action decision?

Claiming "chemistry-guided actions" because the backbone happens to ingest gas channels
is unfalsifiable -- every net is "guided" by every input it reads. The testable version:
INTERVENE on a channel group at inference and measure how far the action distribution
pi moves. If pi barely moves, chemistry is not steering the decision.

Per channel group we ablate (replace with the batch-shuffled version of the same channel,
which preserves each channel's marginal distribution while destroying its spatial
alignment with the sample) and report:

  KL(pi_real || pi_ablated)   mean per-cell, nats  -- how far the decision moved
  flip%                       cells whose argmax action changed
  d|AMP|, d|SUPP|             change in mean usage of the AMPLIFY / SUPPRESS grades
  dF1                         event-F1 change (does the decision shift matter?)

Read the numbers RELATIVE to the controls: `coords` (lat/lon/time -- should matter) and
`none` (no ablation -- exactly 0 by construction, a plumbing check).
"""
from __future__ import annotations
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from plume.loader import build_dataset as _make_ds, build_model_from_ckpt as _build  # noqa: E402

_LC = float(np.log1p(5000.0))

# channel groups by NAME (indices shift between configs -- never hard-code them)
GROUPS = {
    "chem_species": lambda n: n.startswith("cmaq_") and "_init_log" in n
                              and not n.startswith(("cmaq_pm2p5", "cmaq_pm10")),
    "chem_gas": lambda n: n in ("init_tcco", "init_tcno", "init_tcno2",
                               "init_gtco3", "init_tcso2", "init_pm1"),
    "flow": lambda n: n.startswith("flow_"),
    "pm_init": lambda n: n in ("cmaq_pm2p5_init_log", "cmaq_pm10_init_log",
                              "fused_pm2p5_init_log", "fused_pm10_init_log"),
    "pm_history": lambda n: "_log_h-" in n or n.endswith("_log_h0"),
    "coords": lambda n: n in ("lat_n", "lon_n", "doy_sin", "doy_cos",
                              "mon_sin", "mon_cos", "hod_sin", "hod_cos"),
    "none": lambda n: False,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="runs/action_evidence")
    ap.add_argument("--val-start", default="2023010100")
    ap.add_argument("--val-end", default="2023123123")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--max-batches", type=int, default=60)
    a = ap.parse_args()

    dev = torch.device("cuda")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    ds = _make_ds(ck, cfg, a.val_start, a.val_end)
    model = _build(ck, cfg, ds, dev)
    names = ds.channel_names()
    idx = {g: [i for i, n in enumerate(names) if f(n)] for g, f in GROUPS.items()}
    for g, ii in idx.items():
        print(f"[group] {g:14s} {len(ii):2d} ch  {[names[i] for i in ii][:5]}")

    # A fixed subset, STRATIFIED BY LEAD. A plain stride aliases against the (init, lead)
    # ordering -- stride 60 over 20 leads selected lead=1 only, and short leads are easy,
    # which silently inflated every F1. Take an equal quota per lead instead.
    n = len(ds)
    want = a.max_batches * a.batch_size
    leads = np.asarray(ds.samples[:, 1])
    uniq = np.unique(leads)
    per = max(1, want // len(uniq))
    sel = []
    for L in uniq:
        ii = np.flatnonzero(leads == L)
        sel.extend(ii[:: max(1, len(ii) // per)][:per].tolist())
    sel = sorted(sel)[:want]
    print(f"[subset] {len(sel)} samples of {n}; {len(uniq)} leads x ~{per} each")

    thr = [35.0, 80.0]
    acc = {g: {"kl": [], "flip": [], "amp": [], "sup": [], "tp": np.zeros(2),
               "fp": np.zeros(2), "fn": np.zeros(2)} for g in GROUPS}
    ref = {"amp": [], "sup": [], "tp": np.zeros(2), "fp": np.zeros(2), "fn": np.zeros(2)}

    def act_mass(pi, want):
        """summed usage of the AMPLIFY (2,5) or SUPPRESS (1,4) grades; K=4 -> no strong."""
        K = pi.shape[1]
        ii = ([2, 5] if K == 6 else [2]) if want == "amp" else ([1, 4] if K == 6 else [1])
        return pi[:, [i for i in ii if i < K]].sum(1)

    def score(pred, obs, mask, d):
        for p in range(2):
            fire = (pred[:, p] > thr[p]) & mask[:, p]
            ev = (obs[:, p] > thr[p]) & mask[:, p]
            d["tp"][p] += float((fire & ev).sum())
            d["fp"][p] += float((fire & ~ev).sum())
            d["fn"][p] += float((~fire & ev).sum())

    with torch.no_grad():
        for bi in range(0, len(sel), a.batch_size):
            ids = sel[bi: bi + a.batch_size]
            b = [ds[i] for i in ids]
            x = torch.stack([s["x"] for s in b]).to(dev)
            pm0 = torch.stack([s["pm0_log"] for s in b]).to(dev)
            ls = torch.tensor([int(s["lead_step"]) for s in b], device=dev)
            obs = torch.stack([s["target_ugm3"] for s in b]).numpy()
            mk = torch.stack([s["target_mask"] for s in b]).numpy() > 0.5
            em = np.broadcast_to(ds.ea_mask, mk.shape[-2:])
            mk = mk & em

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                o0 = model(x, pm0, ls)
            if "action_probs" not in o0:
                raise SystemExit("checkpoint has no action head -- nothing to attribute")
            pi0 = o0["action_probs"].float()
            p0 = np.clip(np.expm1(np.clip(o0["pred_log"].float().cpu().numpy(),
                                          -20, _LC)), 0, None)
            ref["amp"].append(float(act_mass(pi0, "amp").mean()))
            ref["sup"].append(float(act_mass(pi0, "sup").mean()))
            score(p0, obs, mk, ref)

            perm = torch.randperm(x.shape[0], device=dev)   # shuffle across the batch
            for g, ii in idx.items():
                if not ii:                       # "none" control: report the reference itself
                    acc[g]["kl"].append(0.0); acc[g]["flip"].append(0.0)
                    acc[g]["amp"].append(float(act_mass(pi0, "amp").mean()))
                    acc[g]["sup"].append(float(act_mass(pi0, "sup").mean()))
                    score(p0, obs, mk, acc[g])
                    continue
                xa = x.clone()
                t = torch.tensor(ii, device=dev)
                xa[:, t] = x[perm][:, t]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    oa = model(xa, pm0, ls)
                pia = oa["action_probs"].float()
                kl = (pi0.clamp_min(1e-6) *
                      (pi0.clamp_min(1e-6).log() - pia.clamp_min(1e-6).log())).sum(1)
                acc[g]["kl"].append(float(kl.mean()))
                acc[g]["flip"].append(float((pi0.argmax(1) != pia.argmax(1)).float().mean()) * 100)
                acc[g]["amp"].append(float(act_mass(pia, "amp").mean()))
                acc[g]["sup"].append(float(act_mass(pia, "sup").mean()))
                pa = np.clip(np.expm1(np.clip(oa["pred_log"].float().cpu().numpy(),
                                              -20, _LC)), 0, None)
                score(pa, obs, mk, acc[g])
            if bi % (10 * a.batch_size) == 0:
                print(f"  [{bi//a.batch_size}/{len(sel)//a.batch_size}]", flush=True)

    def f1(d):
        out = []
        for p in range(2):
            tp, fp, fn = d["tp"][p], d["fp"][p], d["fn"][p]
            out.append(200 * tp / max(2 * tp + fp + fn, 1))
        return out

    f_ref = f1(ref)
    amp_ref, sup_ref = float(np.mean(ref["amp"])), float(np.mean(ref["sup"]))
    print(f"\nreference: AMP mass {amp_ref:.3f}  SUPP mass {sup_ref:.3f}  "
          f"F1 pm2p5 {f_ref[0]:.2f} pm10 {f_ref[1]:.2f}\n")
    print(f"{'group':14s} {'nch':>3s} {'KL':>7s} {'flip%':>7s} {'dAMP':>7s} "
          f"{'dSUPP':>7s} {'dF1_25':>7s} {'dF1_10':>7s}")
    rows = []
    for g in GROUPS:
        d = acc[g]
        fg = f1(d)
        r = dict(group=g, nch=len(idx[g]), kl=float(np.mean(d["kl"])),
                 flip=float(np.mean(d["flip"])),
                 d_amp=float(np.mean(d["amp"])) - amp_ref,
                 d_sup=float(np.mean(d["sup"])) - sup_ref,
                 d_f1_pm2p5=fg[0] - f_ref[0], d_f1_pm10=fg[1] - f_ref[1])
        rows.append(r)
        print(f"{g:14s} {r['nch']:3d} {r['kl']:7.4f} {r['flip']:7.2f} {r['d_amp']:+7.4f} "
              f"{r['d_sup']:+7.4f} {r['d_f1_pm2p5']:+7.2f} {r['d_f1_pm10']:+7.2f}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "action_evidence.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n-> {out/'action_evidence.csv'}")


if __name__ == "__main__":
    main()
