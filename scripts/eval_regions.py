#!/usr/bin/env python
"""One-shot full-year evaluation of a checkpoint with the DSC-inclusive evaluator.

Usage: python tools/eval/eval_ckpt_regions.py --ckpt <path.pth> --out <json>
Writes {"eastasia"|"korea"|"dsc"}{pm2p5,pm10}{15 metrics} + persistence baseline.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from plume.loader import build_dataset as _make_ds, build_model_from_ckpt as _build  # noqa: E402
from evaluate import evaluate, load_region_vocab  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-start", default="2023010100")
    ap.add_argument("--val-end", default="2023123123")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--lesion", default="none",
                    choices=["none", "P", "U", "PU", "Pshuf", "Ushuf", "noadv",
                             "warp_m1", "warp_h", "warp_15", "Umean",
                             "Pcontent", "noadvP", "noadvU",
                             "Ugain05", "Ugain15", "Ugain20",
                             "Pswap", "Pact05", "Pact15", "Pact20",
                             "Pgain15", "Pgain20",
                             "noise025", "noise05", "noise10"],
                    help="inference-time reliance probe on the trained weights: "
                         "zero (P/U/PU) or spatially shuffle (Pshuf/Ushuf) the "
                         "transferred decision state, or perturb only its motion "
                         "alignment (noadv=0x, warp_m1=-1x, warp_h=0.5x, "
                         "warp_15=1.5x displacement); identical two-pass compute")
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--dump-counts", default="",
                    help="npz path for per-(init,lead,var,region) sufficient "
                         "statistics (initialization-block bootstrap input)")
    ap.add_argument("--dump-scores", default="",
                    help="npz path for per-(init,lead,var,region) label-split "
                         "margin histograms (operating-point frontier input)")
    ap.add_argument("--unc-mean", default="",
                    help="per-lead U mean maps npz (required for --lesion Umean)")
    args = ap.parse_args()
    dev = torch.device("cuda")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ds = _make_ds(ck, ck["config"], args.val_start, args.val_end)
    model = _build(ck, ck["config"], ds, dev)
    if args.lesion != "none":
        assert hasattr(model, "unc_control"), \
            "--lesion requires an ActionFeedbackWrapper checkpoint"
        if args.lesion in ("P", "PU"):
            model.force_zero_feedback = True
        if args.lesion in ("U", "PU"):
            model.unc_control = "zero"
        if args.lesion == "Pshuf":
            model.mode = "shufact"
        if args.lesion == "Ushuf":
            model.unc_control = "shuffle"
        if args.lesion == "noadv":
            model.flow_scale = 0.0
        if args.lesion == "warp_m1":
            model.flow_scale = -1.0 * model.flow_scale
        if args.lesion == "warp_h":
            model.flow_scale = 0.5 * model.flow_scale
        if args.lesion == "warp_15":
            model.flow_scale = 1.5 * model.flow_scale
        if args.lesion == "Pcontent":
            model.force_zero_content = True
        if args.lesion.startswith("noise"):
            model.fb_noise_scale = {"noise025": 0.25, "noise05": 0.5,
                                    "noise10": 1.0}[args.lesion]
            torch.manual_seed(20260821)     # reproducible corruption draw
        if args.lesion == "Pswap":
            model.p_act_swap = True
        if args.lesion.startswith("Pact"):
            model.p_act_mult = {"Pact05": 0.5, "Pact15": 1.5,
                                "Pact20": 2.0}[args.lesion]
        if args.lesion.startswith("Pgain"):
            model.p_content_mult = {"Pgain15": 1.5, "Pgain20": 2.0}[args.lesion]
        if args.lesion.startswith("Ugain"):
            model.u_content_mult = {"Ugain05": 0.5, "Ugain15": 1.5,
                                    "Ugain20": 2.0}[args.lesion]
        if args.lesion == "noadvP":
            model.p_flow_mult = 0.0
        if args.lesion == "noadvU":
            model.u_flow_mult = 0.0
        if args.lesion == "Umean":
            import numpy as np
            assert args.unc_mean, "--lesion Umean requires --unc-mean <npz>"
            mm = np.load(args.unc_mean)["mean"]        # [L,C,H,W]
            model.unc_control = "mean"
            model.unc_mean_map = torch.from_numpy(mm).float().to(dev)
        print(f"[lesion] {args.lesion}: mode={model.mode} "
              f"force_zero_feedback={getattr(model, 'force_zero_feedback', False)} "
              f"unc_control={model.unc_control} flow_scale={model.flow_scale}")
    rv = load_region_vocab("data/obs_asia_1h_0p25",
                           ds.unique_inits[0] if ds.unique_inits else None)
    s = evaluate(model, ds, dev, step_hours=int(ck["config"].get("step_hours", 6)),
                 region_vocab=rv, write=False, batch_size=args.batch_size,
                 num_workers=args.num_workers, max_batches=args.max_batches,
                 dump_counts=args.dump_counts or None,
                 dump_scores=args.dump_scores or None)
    out = {"ckpt": args.ckpt, "epoch": ck.get("epoch"), "lesion": args.lesion,
           "model": s["model"], "persistence": s.get("persistence", {})}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    for reg in ("eastasia", "korea", "dsc"):
        for v in ("pm2p5", "pm10"):
            m = s["model"][reg][v]
            print(f"{reg:9s} {v:6s} F1={m['f1']:.2f} POD={m['recall']:.2f} "
                  f"FAR={m['far_ratio']:.2f} ETS={m.get('ets', float('nan')):.2f} "
                  f"RMSE={m['rmse']:.2f}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
