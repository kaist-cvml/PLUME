"""Load a trained PLUME checkpoint and rebuild its dataset.

A checkpoint stores the full training ``config`` plus the normalisation
statistics and channel names, so a run is reproducible from the ``.pth`` alone::

    from plume.loader import load_checkpoint, build_dataset, build_model_from_ckpt

    ckpt = load_checkpoint("checkpoints/plume_fcV1_s20260702/best_composite.pth")
    ds   = build_dataset(ckpt, "2023010100", "2023123123")
    model = build_model_from_ckpt(ckpt, ds, device="cuda")
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data.dataset import DirectLeadDataset, KOREA_REGION_IDS  # noqa: E402
from models.model import build_model  # noqa: E402
from plume.metrics import PM_THRESHOLDS  # noqa: E402


def load_checkpoint(path: str | Path) -> Dict:
    """Read a PLUME checkpoint (weights + config + norm stats + channel names)."""
    return torch.load(str(path), map_location="cpu", weights_only=False)


def _make_ds(ck, cfg, val_start, val_end,
             obs_root: str = "data/obs_asia_1h_0p25",
             cmaq_root: str = "data/cmaq_asia_1h_0p25"):
    """Rebuild the evaluation dataset a checkpoint was trained against.

    ``obs_root`` / ``cmaq_root`` default to the layout ``download_data.py``
    produces; pass them explicitly if the archive lives elsewhere.
    """
    return DirectLeadDataset(
        obs_root=obs_root, cmaq_root=cmaq_root,
        start=val_start, end=val_end, norm_stats=ck["norm_stats"],
        step_hours=6, max_lead_steps=cfg["max_lead_steps"],
        target_vars=tuple(cfg["target_vars"]),
        causal_student=cfg.get("causal_student", False), fused_init=cfg.get("fused_init", False),
        init_species=cfg.get("init_species", False),
        init_species_subset=cfg.get("init_species_subset", "all"),
        init_gas=cfg.get("init_gas", False), init_met=cfg.get("init_met", False),
        obs_gas=cfg.get("obs_gas", False), chem_prompt=cfg.get("chem_prompt", False),
        fuse_gas=cfg.get("fuse_gas", False), fuse_history=cfg.get("fuse_history", False),
        unc_input=cfg.get("unc_input", False),
        unc_station_hist=cfg.get("unc_station_hist", False),
        uncertainty_feedback=cfg.get("transfer_uncertainty", False),
        uncertainty_feedback_mode=cfg.get("uncertainty_feedback_mode", "mdn5"),
        flow_prompt=cfg.get("flow_prompt", False), flow_lead_cap=cfg.get("flow_lead_cap", 0),
        flow_adv_gate=cfg.get("flow_adv_gate", False), flow_adv_gate_floor=cfg.get("flow_adv_gate_floor", 0.0),
        trend_features=cfg.get("trend_features", False),
        action_feedback_ch=(10 if cfg.get("action_feedback_mode") == "world"
                            else (10 if cfg.get("action_statefix") else 8) if cfg.get("action_feedback_mode") == "rand"
                            else 8 if cfg.get("action_feedback_mode") in ("mid", "gap")
                            else (14 if cfg.get("action_statefix") else 12) if cfg.get("action_feedback_mode") == "randunc2"
                            else (13 if cfg.get("action_statefix") else 11) if cfg.get("action_feedback_mode") == "randunc"
                            else 0 if cfg.get("action_feedback_mode") == "uncnone"
                            else 4 if cfg.get("action_feedback_mode") == "unconly" else 8 if cfg.get("action_feedback_mode") in ("certgate", "zerofb", "shufact", "noisefb") else 2 if cfg.get("action_feedback_mode") == "fieldfb"
                            else 6 if cfg.get("action_feedback_mode") in ("flow", "decision", "chain", "randpure")
                            else (6 if cfg.get("action_levels") == "v2" else 4)
                            + len(cfg["target_vars"]))
        if cfg.get("action_feedback") else 0,
        history_offsets=cfg.get("history_offsets"), train=False, augment=False)


def _build(ck, cfg, ds, device):
    m = build_model(cfg["model"], cfg["cin"], num_pollutants=len(cfg["target_vars"]),
                    feedback_inject=cfg.get("feedback_inject", "input"),
                    fbinj_idx=cfg.get("fbinj_idx"),
                    width=cfg["width"], max_lead_steps=cfg["max_lead_steps"],
                    n_blocks=cfg["n_blocks"], event_head=cfg.get("event_head", True),
                    bounded_residual=cfg.get("bounded_residual", False),
                    residual_scale_init=cfg.get("residual_scale_init", 0.07),
                    temporal_encoder=cfg.get("temporal_encoder", "none"),
                    hist_layout=ds.hist_layout,
                    action_head=cfg.get("action_head", False),
                    action_scale_init=cfg.get("action_scale_init", 0.12),
                    action_gated=cfg.get("action_gated", False),
                    action_pollutant_specific=cfg.get("action_pollutant_specific", False),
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
                    dust_thr=cfg.get("dust_thr", 0.35),
                    chem_gate=cfg.get("chem_gate", False),
                    chem_idx=(_CHEM_IDX(ds, cfg) if cfg.get("chem_gate") else None),
                    chem_route=cfg.get("chem_route", False),
                    chem_gate_width=cfg.get("chem_gate_width", 32),
                    world_state=(cfg.get("action_feedback_mode") == "world"
                                 and cfg.get("action_feedback", False)),
                        action_moe=cfg.get("action_moe", 0),
                        film_extra_dim=(6 if cfg.get("film_decision") else 0),
                    coarse_additive=cfg.get("coarse_additive", False),
                        margin_station_gate=cfg.get("margin_station_gate", False),
                        margin_station_kappa=cfg.get("margin_station_kappa", False),
                        station_idx=(_STATION_IDX(ds, cfg)
                                     if (cfg.get("margin_station_gate") or cfg.get("margin_station_kappa"))
                                     else None),
                        unc_mdn=cfg.get("unc_mdn", False),
                        det_two_state=cfg.get("det_two_state", False),
                        mdn_pi_init=cfg.get("mdn_pi_init", 0.10),
                        mdn_delta_init=cfg.get("mdn_delta_init", 0.50),
                        mdn_kappa_init=cfg.get("mdn_kappa_init", 0.4),
                        mdn_margin_free=cfg.get("mdn_margin_free", False),
                        mdn_faithful=cfg.get("mdn_faithful", False),
                        mdn_mean_preserving=cfg.get("mdn_mean_preserving", False),
                        mdn_decision=cfg.get("mdn_decision", "margin"),
                        thresholds=[PM_THRESHOLDS[v] for v in cfg["target_vars"]])
    if cfg.get("action_feedback"):
        from models.model import ActionFeedbackWrapper
        names = ds.channel_names()
        fb = [i for i, n in enumerate(names) if n.startswith("actfb_")]
        tv = list(cfg["target_vars"])
        fuv = ([names.index(f"flow_{c}_{v}") for v in tv for c in ("u", "v")]
               if cfg.get("flow_prompt") else None)
        m = ActionFeedbackWrapper(m, fb, mode=cfg.get("action_feedback_mode", "raw"),
                                  statefix=bool(cfg.get("action_statefix")),
                                  trust_gate=bool(cfg.get("trust_gate")),
                                  trust_gate_uncertainty=bool(cfg.get("trust_gate_uncertainty", True)),
                                  # threaded post-build below: p_flow_mult / u_flow_mult
                                  feedback_dropout=0.0,
                                  unc_err_idx=([names.index(f"unc_err_{v}") for v in tv]
                                               if (cfg.get("unc_adv") and cfg.get("unc_input")) else None),
                                  film_stats=bool(cfg.get("film_decision")),
                                  flow_uv_idx=fuv,
                                  unc_fb_idx=[i for i, n in enumerate(names) if n.startswith("uncfb_")],
                                  unc_mode=cfg.get("uncertainty_feedback_mode", "mdn5"),
                                  feedback_content=cfg.get("feedback_content", "hand"),
                                  msg_width=cfg.get("width", 192),
                                  unc_control=cfg.get("uncertainty_control", "none"))
        # NB: `cfg.get(k, 1.0) or 1.0` silently turned a TRAINED 0.0 into 1.0
        # (0.0 is falsy) — DHR0's first decomp evals ran with the warp ON and
        # off-distribution state (EA ETS -3.5). Guard None explicitly instead.
        _pfm = cfg.get("p_flow_mult", 1.0)
        _ufm = cfg.get("u_flow_mult", 1.0)
        m.p_flow_mult = float(1.0 if _pfm is None else _pfm)
        m.u_flow_mult = float(1.0 if _ufm is None else _ufm)
    missing, unexpected = m.load_state_dict(ck["model"], strict=False)
    missing = [k for k in missing if not k.endswith("_ema")]
    if missing or unexpected:
        # a hand-picked kwarg list silently builds the WRONG architecture when a new flag
        # is added (this bit the ported fc-line: step_wm/koop/uq heads went missing and the
        # model just scored worse). Fail loudly instead.
        raise RuntimeError(f"state_dict mismatch: missing={missing[:8]} unexpected={unexpected[:8]}")
    return m.to(device).eval()


# Public aliases -- the research tree used the leading-underscore names.
build_dataset = _make_ds
build_model_from_ckpt = _build
