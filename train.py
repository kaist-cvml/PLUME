"""Train a direct lead-conditioned residual CNN for East-Asia PM forecasting.

Key properties (vs the autoregressive Aurora line):
  * DIRECT prediction per lead (no rollout) conditioned on a lead map/scalar;
  * inputs = OBS history at -24/-18/-12/-6/0h (leak-safe) + statics + lead/time;
  * residual in log1p(ug/m3) space on a persistence base: pred = pm0_log + dCNN;
  * full-year 2023 validation EVERY epoch with the repo's canonical event metrics
    (F1 / recall / FAR / accuracy, identical to the Aurora eaval120 baseline);
  * monthly 2-3 random-date spatial maps every epoch (reusing the test viz code).

Run via shell/run_*.sh. All comments / names in English.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler

REPO = Path(__file__).resolve().parent
# Local `tools/` is shadowed by an installed `tools` stub package, so the eval /
# viz modules are imported by plain module name (matching the repo idiom for
# sibling imports under tools/eval, e.g. `import _component_eval_common`).
for _p in (str(REPO), str(REPO / "tools" / "eval"), str(REPO / "tools" / "vis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plume.metrics import PM_THRESHOLDS  # noqa: E402
from data.dataset import (  # noqa: E402
    DirectLeadDataset, PM_VARS, load_or_compute_norm_stats,
)
from models.model import (build_model, count_parameters,  # noqa: E402
                                    dust_gate_from_coarse_frac, DUST_COARSE_FRAC_THR)
from evaluate import (  # noqa: E402
    evaluate, rollout_evaluate, rollout_predict_init, joint_predict_init, load_region_vocab,
)
from plume.viz import visualize_epoch  # noqa: E402

_LOG_CLAMP = float(np.log1p(5000.0))


class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model.state_dict())

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(d).add_(v.detach(), alpha=1 - d)
            else:
                s.copy_(v)


def compute_loss(out, batch, cfg, device, repa_scale: float = 1.0, epoch: int = 0):
    # LATE EVENT RAMP. huber keeps pulling the prediction toward the conditional mean all
    # through training: measured on this line RMSE/R2 stay flat (59.85->60.27, .269->.259)
    # while bias drifts +0.74->-3.20 and EA10 recall falls 71.6->61.9 -- the distribution
    # contracts and fewer cells clear the fixed threshold. Ramping the event/soft-F1 weights
    # in the late epochs pushes back on that contraction where it happens.
    _er = int(cfg.get("event_ramp_epoch", -1))
    ev_ramp = 1.0
    if _er >= 0 and epoch >= _er:
        _last = max(1, int(cfg.get("epochs", 6)) - 1)
        _t = 1.0 if _last <= _er else min(1.0, (epoch - _er) / float(_last - _er))
        ev_ramp = 1.0 + (float(cfg.get("event_ramp_factor", 2.0)) - 1.0) * _t
    pred_log = out["pred_log"].float()
    # With --unc-mdn, pred_log = mixture_mean + kappa*sigma_between is the DECISION
    # field and is shaped only by the F1-side losses (event/soft-F1/FAR, which read
    # pred_ug below). The regression losses (huber/NLL) must train the mixture MEAN,
    # or the margin would be fitted as a bias and stop being an operating point.
    reg_log = out["mu_log"].float() if out.get("mu_log") is not None else pred_log
    target_ug = batch["target_ugm3"].to(device)
    tmask = (batch["target_mask"].to(device) > 0.5).float()
    target_log = torch.log1p(torch.clamp(target_ug, min=0.0))

    comp = {"huber": 0.0, "event": 0.0, "cons": 0.0, "grad": 0.0, "far": 0.0, "rmag": 0.0, "rsm": 0.0,
            "a_keep": 0.0, "a_supp": 0.0, "a_amp": 0.0, "a_fine": 0.0, "a_ent": 0.0, "a_prior": 0.0,
            "a_supp_s": 0.0, "a_amp_s": 0.0,
            "regime": 0.0, "softf1": 0.0, "teacher": 0.0, "actdist": 0.0,
            "morph": 0.0, "chem": 0.0, "anat": 0.0, "coarse": 0.0}
    huber_total = 0.0
    nll_total = 0.0
    # optional Korea + MAM up-weighting of high-PM events (dust-recovery focus)
    kr_w = cfg.get("korea_event_weight", 1.0)
    # LATE KR-TARGETED RAMP. fcV1 showed the GLOBAL event ramp reallocates event skill
    # toward the dense source regions (DSC ETS up) while KR keeps eroding. Ramp only the
    # Korea cell multiplier late so the extra event pressure lands where skill decays.
    _kr_er = int(cfg.get("kr_ramp_epoch", -1))
    if _kr_er >= 0 and epoch >= _kr_er:
        _last = max(1, int(cfg.get("epochs", 6)) - 1)
        _t = 1.0 if _last <= _kr_er else min(1.0, (epoch - _kr_er) / float(_last - _kr_er))
        kr_w = kr_w + (float(cfg.get("kr_ramp_factor", 2.5)) - kr_w) * _t
    mam_w = cfg.get("mam_event_weight", 1.0)
    event_extra = None
    if kr_w != 1.0 or mam_w != 1.0:
        rid = batch["region_id"].to(device)                       # [B,H,W]
        kr = ((rid >= 1) & (rid <= 19)).float()
        month = ((batch["target_time"].to(device) // 10000) % 100)
        mam = ((month >= 3) & (month <= 5)).float().view(-1, 1, 1)
        event_extra = 1.0 + (kr_w - 1.0) * kr + (mam_w - 1.0) * mam  # [B,H,W]
    denom = reg_log.new_ones(())   # always-bound guard (overwritten per-iteration at the huber line)
    for pi, v in enumerate(cfg["target_vars"]):
        thr = PM_THRESHOLDS[v]
        m = tmask[:, pi]
        ev = ((target_ug[:, pi] > thr).float()) * m
        if event_extra is not None:
            ev = ev * event_extra                                  # up-weight KR/MAM exceedances
        w = 1.0 + cfg["event_weight"] * ev
        # FOCAL event weighting (frontier-pusher, region-AGNOSTIC): the flat event_weight boosts
        # EVERY event cell equally, so it over-fires on easy (well-predicted) EA events and costs
        # EA precision. Scale the event boost by per-cell difficulty (huber error) so only HARD,
        # under-predicted event cells (KR/CNC dust) get the extra weight; easy EA events keep w~1.
        # gamma=0 => difficulty^0=1 => identical to the flat weighting (bit-identical default).
        _fg = cfg.get("event_focal_gamma", 0.0)
        if _fg > 0:
            with torch.no_grad():
                diff = ((reg_log[:, pi] - target_log[:, pi]).abs() / cfg["huber_delta"]).clamp(0.0, 3.0)
                focal = diff.pow(_fg)
            w = 1.0 + cfg["event_weight"] * ev * focal
        h = F.huber_loss(reg_log[:, pi], target_log[:, pi], reduction="none", delta=cfg["huber_delta"])
        denom = (w * m).sum().clamp(min=1.0)   # also used by the NLL term below; always defined
        cvar_q = cfg.get("cvar_q", 1.0)
        if cvar_q < 1.0:
            # region-AGNOSTIC hard-sample emphasis (CVaR): each batch element is one
            # (issue-date, lead) sample; keep only the worst q-fraction by per-sample loss so
            # gradient concentrates on the hardest issue/lead cases WITHOUT any geographic label.
            # Per-sample (issue x lead), NOT per-cell, so a plume's cells are not over-counted.
            num_s = (h * w * m).sum(dim=(1, 2))                    # [B]
            den_s = (w * m).sum(dim=(1, 2)).clamp(min=1.0)         # [B]
            l_s = num_s / den_s                                    # [B] per-sample weighted mean
            k = max(1, int(round(cvar_q * l_s.shape[0])))
            thr_s = torch.topk(l_s.detach(), k).values.min()       # k-th largest sample loss
            cw = (l_s.detach() >= thr_s).float()                   # worst-q mask
            wl = (l_s * cw).sum() / cw.sum().clamp(min=1.0)        # CVaR_q of the huber
        else:
            wl = (h * w * m).sum() / denom
        pw = cfg["pm25_weight"] if v == "pm2p5" else cfg["pm10_weight"]
        huber_total = huber_total + pw * wl
        if out.get("mdn_pi") is not None and cfg.get("lambda_nll", 0.0) > 0:
            # 2-component mixture NLL: log[(1-pi)*N(y;mu1,s1) + pi*N(y;mu2,s2)] via
            # logsumexp. This is what anchors pi/delta/sigmas -- without it the margin
            # sqrt(pi(1-pi))*delta is an unconstrained free bias, not a between-mode std.
            # Same event weights + valid mask as the huber (the source line's contract).
            mpi = out["mdn_pi"].float()[:, pi].clamp(1e-4, 1.0 - 1e-4)
            s1 = out["mdn_sigma1"].float()[:, pi].clamp_min(1e-4)
            s2 = out["mdn_sigma2"].float()[:, pi].clamp_min(1e-4)
            mu1, mu2 = out["mdn_mu1"].float()[:, pi], out["mdn_mu2"].float()[:, pi]
            lp1 = torch.log(1.0 - mpi) - 0.5 * ((target_log[:, pi] - mu1)
                                                / s1).pow(2) - torch.log(s1)
            lp2 = torch.log(mpi) - 0.5 * ((target_log[:, pi] - mu2)
                                          / s2).pow(2) - torch.log(s2)
            nl = -torch.logsumexp(torch.stack([lp1, lp2], dim=0), dim=0)
            # proper_nll: uniform weight (a strict likelihood) so the distribution claim is
            # not confounded by event reweighting; event skill stays with huber/event/soft-F1.
            nw = m if cfg.get("proper_nll", False) else (w * m)
            nll_pi = (nl * nw).sum() / (m.sum().clamp(min=1.0) if cfg.get("proper_nll", False) else denom)
            comp["nll"] = comp.get("nll", 0.0) + float(nll_pi.detach())
            nll_total = nll_total + pw * nll_pi
    comp["huber"] = float(huber_total.detach())
    total = huber_total
    if out.get("mdn_pi") is not None and cfg.get("lambda_nll", 0.0) > 0:
        total = total + cfg["lambda_nll"] * nll_total

    # DENSE UNCERTAINTY SUPERVISION against the CMAQ teacher (--lambda-nll-teacher).
    #
    # Why this exists. The mixture is otherwise trained ONLY where a station reports:
    # the NLL above masks on target_mask and the Brier below does too. That is ~600 of
    # 25,974 cells per sample, 2.3% of the grid. On the other 97.7% the predictive
    # distribution is unconstrained extrapolation -- and it is precisely that field
    # which gets advected forward as the uncertainty state. Measured consequence:
    # spatially SHUFFLING the transferred uncertainty costs nothing (fc75_g3 vs
    # fc77_g4, mean +0.01 CSI over six epochs, East Asia identical to 0.1), because
    # "where is the model unsure" carries almost no trained signal off-station.
    #
    # The fix reuses the teacher the prediction already has. log1p(CMAQ_future) is a
    # dense field, training-only and never a model input, so scoring the SAME mixture
    # against it on the cells the observations do not cover trains the spread
    # everywhere without touching the observed cells, where the real target still
    # dominates. Weight it low: this is a shape prior for the unobserved 97.7%, not a
    # second regression target, and CMAQ is biased where it matters most.
    if (out.get("mdn_pi") is not None and cfg.get("lambda_nll_teacher", 0.0) > 0
            and batch.get("teacher_pm_log") is not None):
        tl = batch["teacher_pm_log"].to(device).float()
        un = (1.0 - tmask)                       # unobserved cells only
        nll_t = 0.0
        for pi, v in enumerate(cfg["target_vars"]):
            mpi = out["mdn_pi"].float()[:, pi].clamp(1e-4, 1.0 - 1e-4)
            s1 = out["mdn_sigma1"].float()[:, pi].clamp_min(1e-4)
            s2 = out["mdn_sigma2"].float()[:, pi].clamp_min(1e-4)
            mu1, mu2 = out["mdn_mu1"].float()[:, pi], out["mdn_mu2"].float()[:, pi]
            lp1 = torch.log(1.0 - mpi) - 0.5 * ((tl[:, pi] - mu1) / s1).pow(2) - torch.log(s1)
            lp2 = torch.log(mpi) - 0.5 * ((tl[:, pi] - mu2) / s2).pow(2) - torch.log(s2)
            nl = -torch.logsumexp(torch.stack([lp1, lp2], dim=0), dim=0)
            u = un[:, pi]
            nll_t = nll_t + (nl * u).sum() / u.sum().clamp(min=1.0)
        comp["nllT"] = float(nll_t.detach())
        total = total + cfg["lambda_nll_teacher"] * nll_t

    # Brier on the exact mixture exceedance probability. Deliberately UNWEIGHTED
    # (valid mask only, no event_weight): Brier is a proper scoring rule and the
    # event up-weighting that the huber needs would destroy its calibration, which
    # is the only thing this term exists to buy. Upstream the Brier aux is the one
    # uq_cdf arm that won (fc57_cdf_aux 65.64 vs fc57 65.54, brier 0.153).
    if out.get("p_exc") is not None and cfg.get("lambda_brier", 0.0) > 0:
        p_exc = out["p_exc"].float()
        brier_total = 0.0
        for pi, v in enumerate(cfg["target_vars"]):
            m = tmask[:, pi]
            tgt = (target_ug[:, pi] > PM_THRESHOLDS[v]).float()
            brier_total = brier_total + ((p_exc[:, pi] - tgt).square() * m).sum() \
                / m.sum().clamp(min=1.0)
        comp["brier"] = float(brier_total.detach())
        total = total + cfg["lambda_brier"] * brier_total

    # auxiliary event BCE (optional). --event-bce-region-weight: apply the KR/MAM
    # event_extra weights so the head's PROBABILITIES are calibrated hardest exactly
    # where the decision frontier underfires (KR dust).
    if cfg["lambda_event"] > 0 and out.get("event_logits") is not None:
        logits = out["event_logits"].float()
        bw = event_extra if (cfg.get("event_bce_region_weight", False) and event_extra is not None) else None
        bce_total = 0.0
        for pi, v in enumerate(cfg["target_vars"]):
            thr = PM_THRESHOLDS[v]
            m = tmask[:, pi]
            tgt = (target_ug[:, pi] > thr).float()
            b = F.binary_cross_entropy_with_logits(logits[:, pi], tgt, reduction="none")
            if bw is not None:
                bce_total = bce_total + (b * m * bw).sum() / (m * bw).sum().clamp(min=1.0)
            else:
                bce_total = bce_total + (b * m).sum() / m.sum().clamp(min=1.0)
        comp["event"] = float(bce_total.detach())
        total = total + cfg["lambda_event"] * ev_ramp * bce_total

    # action transport-CONSISTENCY: the refine pass's decision polarity should match
    # where the previous lead's decision LANDS after advection (a physics prior on the
    # DECISIONS, not the fields — the world-action claim without feeding spatial maps).
    if (cfg.get("lambda_action_consist", 0.0) > 0 and out.get("draft_adv_polarity") is not None
            and out.get("action_probs") is not None):
        ap_r = out["action_probs"].float()
        pol = (ap_r[:, 2] - ap_r[:, 1]
               + ((ap_r[:, 5] - ap_r[:, 4]) if ap_r.shape[1] > 5 else 0.0))
        w = out["draft_conf"].float()
        l_ac = (((pol - out["draft_adv_polarity"].float().squeeze(1)) ** 2) * w).sum() \
               / w.sum().clamp(min=1.0)
        comp["act_consist"] = float(l_ac.detach())
        total = total + cfg["lambda_action_consist"] * l_ac

    # UNCERTAINTY transport-CONSISTENCY -- the missing half of the loss above.
    #
    # The correction state is transported AND a loss pulls the refine pass toward where the
    # draft's decision lands after advection. The uncertainty state is transported and NOTHING
    # consumes it: the wrapper exposes out["transported_uncertainty"] for "analysis/calibration
    # probes" only. The measured asymmetry follows that code asymmetry exactly -- shuffling the
    # transported CORRECTION costs -1.66 KR PM10 CSI at the judgment epoch, while shuffling the
    # transported UNCERTAINTY costs +0.16 +- 0.42, i.e. nothing.
    #
    # THE HYPOTHESIS THIS TESTS. The uncertainty state is inert not because uncertainty cannot
    # travel, but because no term ever asked it to travel consistently. Nothing in the objective
    # refers to the advected uncertainty, so the refine pass is free to ignore it and the field
    # is unconstrained wherever it is not directly supervised. If that is the cause, adding this
    # term should make the U shuffle control START costing skill -- which is a falsifiable
    # prediction, not a hope, and the same control already exists to test it.
    #
    # Written to MIRROR the correction loss: same squared form, same draft-confidence weight
    # (only where the block match is trustworthy), same detached target, same default weight.
    # The state is rebuilt from mdn_stats in exactly the mdnstate6 ordering
    # [pi x2, tanh(clamp_min(mu2-mu1, 0)) x2, p_exceed x2] so the two sides are commensurate.
    if (cfg.get("lambda_unc_consist", 0.0) > 0
            and out.get("transported_uncertainty") is not None
            and out.get("draft_conf") is not None):
        st = out.get("mdn_stats") or {}
        _pi = st.get("pi", out.get("mdn_pi"))
        _m1, _m2 = st.get("mu1", out.get("mdn_mu1")), st.get("mu2", out.get("mdn_mu2"))
        _px = st.get("p_exceed", out.get("p_exc"))
        if all(v is not None for v in (_pi, _m1, _m2, _px)):
            cur = torch.cat([_pi.float().clamp(0.0, 1.0),
                             torch.tanh((_m2.float() - _m1.float()).clamp_min(0.0)),
                             _px.float().clamp(0.0, 1.0)], dim=1)
            tu = out["transported_uncertainty"].float().detach()
            if cur.shape == tu.shape:
                w = out["draft_conf"].float()
                l_uc = (((cur - tu) ** 2).mean(dim=1) * w).sum() / w.sum().clamp(min=1.0)
                comp["unc_consist"] = float(l_uc.detach())
                total = total + cfg["lambda_unc_consist"] * l_uc

    # world-state aux: latent must decode into the event field (gradient path for the
    # state head — the feedback consumer is the no-grad draft pass; see model comment).
    if out.get("ws_dec_logits") is not None:
        wl = out["ws_dec_logits"].float()
        ws_total = 0.0
        for pi, v in enumerate(cfg["target_vars"]):
            m = tmask[:, pi]
            tgt = (target_ug[:, pi] > PM_THRESHOLDS[v]).float()
            b = F.binary_cross_entropy_with_logits(wl[:, pi], tgt, reduction="none")
            ws_total = ws_total + (b * m).sum() / m.sum().clamp(min=1.0)
        comp["ws_dec"] = float(ws_total.detach())
        total = total + 0.1 * ws_total

    # EVENT-DECISION separation: FAR pressure on the event PROBABILITY, not the PM field.
    # The uniform field-side FAR penalty suppresses concentrations to kill FPs (-> the
    # negative-bias drift); here the PM field stays physical and the decision boundary is
    # carried by the event head, which absorbs the FAR pressure instead.
    if cfg.get("lambda_far_prob", 0.0) > 0 and out.get("event_logits") is not None:
        probs = torch.sigmoid(out["event_logits"].float())
        # --far-prob-kr-relax R: reduce the FP pressure on p_event by R on KR-or-MAM cells
        # (the e30 frontier underfires KR dust because uniform FP pressure suppresses
        # p_event there; relaxing it region-wise lets the frontier fire where it matters).
        relax = cfg.get("far_prob_kr_relax", 0.0)
        wr = None
        if relax > 0:
            rid = batch["region_id"].to(device)
            kr = ((rid >= 1) & (rid <= 19)).float()
            month = ((batch["target_time"].to(device) // 10000) % 100)
            mam = ((month >= 3) & (month <= 5)).float().view(-1, 1, 1)
            wr = 1.0 - relax * torch.clamp(kr + mam, max=1.0)
        fp_total = 0.0
        for pi, v in enumerate(cfg["target_vars"]):
            thr = PM_THRESHOLDS[v]
            m = tmask[:, pi]
            non_event = (target_ug[:, pi] <= thr).float() * m
            pw = probs[:, pi] * non_event if wr is None else probs[:, pi] * non_event * wr
            dw = non_event if wr is None else non_event * wr
            fp_total = fp_total + pw.sum() / dw.sum().clamp(min=1.0)
        comp["farp"] = float(fp_total.detach())
        total = total + cfg["lambda_far_prob"] * fp_total

    pred_ug = torch.expm1(torch.clamp(pred_log, -20.0, _LOG_CLAMP))

    # CMAQr TEACHER distillation (causal student): pull the dense prediction toward
    # the future CMAQ field (a training-only teacher; never a model input). Gives
    # dense physical-chemical structure the sparse OBS cannot supervise.
    if cfg.get("lambda_teacher", 0.0) > 0 and batch.get("teacher_pm_log") is not None:
        tlog = batch["teacher_pm_log"].to(device).float()   # [B,2,H,W] log1p(CMAQ_future)
        th = F.huber_loss(pred_log, tlog, reduction="mean", delta=cfg["huber_delta"])
        comp["teacher"] = float(th.detach())
        total = total + cfg["lambda_teacher"] * th

    # Fine-Coarse: directly supervise the COARSE fraction from OBS pairs (leak-safe, a NEW
    # signal the flat 2-channel head never used). coarse_obs = relu(PM10_obs - PM2.5_obs) on
    # cells where BOTH pollutants are observed; log-space Huber on the predicted coarse.
    if cfg.get("lambda_coarse_obs", 0.0) > 0 and out.get("coarse_pred") is not None and len(cfg["target_vars"]) == 2:
        cm = (tmask[:, 0] * tmask[:, 1])                                   # both-valid mask
        coarse_obs = torch.clamp(target_ug[:, 1] - target_ug[:, 0], min=0.0)
        cobs_log = torch.log1p(coarse_obs)
        cpred_log = torch.log1p(out["coarse_pred"].float().clamp(min=0.0))
        cl = F.huber_loss(cpred_log, cobs_log, reduction="none", delta=cfg["huber_delta"])
        # up-weight KR/MAM coarse events too (dust recovery) if that weighting is on
        w = event_extra if event_extra is not None else 1.0
        l_coarse = (cl * cm * w).sum() / (cm * (w if event_extra is not None else 1.0)).sum().clamp(min=1.0)
        comp["coarse"] = float(l_coarse.detach())
        total = total + cfg["lambda_coarse_obs"] * l_coarse

    # Fine-Coarse v2 BIAS ANCHOR: the flat cell-wise coarse-Huber does NOT stop the coarse
    # branch drifting to a GLOBAL under-prediction (observed PM10 bias -> -4 late). Three
    # leak-safe anchors on OBS-valid cells: (1) signed weighted-mean coarse bias (direct),
    # (2) coarse-FRACTION match (scale-free; separates fine-haze from dust), (3) an
    # ASYMMETRIC PM10 under-bias guard active only when mean bias falls below -margin.
    lcb = cfg.get("lambda_coarse_bias", 0.0)
    lcf = cfg.get("lambda_coarse_frac", 0.0)
    lub = cfg.get("lambda_pm10_underbias", 0.0)
    if (lcb > 0 or lcf > 0) and out.get("coarse_pred") is not None and len(cfg["target_vars"]) == 2:
        cm = (tmask[:, 0] * tmask[:, 1])                                   # both-valid mask
        coarse_obs = torch.clamp(target_ug[:, 1] - target_ug[:, 0], min=0.0)
        cpred = out["coarse_pred"].float()
        w = event_extra if event_extra is not None else torch.ones_like(cm)
        wm = cm * w
        wdenom = wm.sum().clamp(min=1.0)
        if lcb > 0:                                                        # signed mean coarse bias
            l_cbias = ((cpred - coarse_obs) * wm).sum().abs() / wdenom
            comp["cbias"] = float(l_cbias.detach())
            total = total + lcb * l_cbias
        if lcf > 0:                                                        # coarse-fraction match
            cfp = cpred / (pred_ug[:, 1] + 1.0)
            cfo = coarse_obs / (target_ug[:, 1] + 1.0)
            l_cfrac = (F.huber_loss(cfp, cfo, reduction="none", delta=0.2) * wm).sum() / wdenom
            comp["cfrac"] = float(l_cfrac.detach())
            total = total + lcf * l_cfrac
    if lub > 0 and len(cfg["target_vars"]) == 2:                          # asymmetric under-bias guard
        m10 = tmask[:, 1]
        bias10 = ((pred_ug[:, 1] - target_ug[:, 1]) * m10).sum() / m10.sum().clamp(min=1.0)
        margin = cfg.get("pm10_underbias_margin", 1.5)
        l_ub = F.relu(-bias10 - margin).pow(2)
        comp["ubias"] = float(l_ub.detach())
        total = total + lub * l_ub

    # PM10 >= PM2.5 soft consistency (dense)
    if cfg["lambda_cons"] > 0 and len(cfg["target_vars"]) == 2:
        cons = F.relu(pred_ug[:, 0] - pred_ug[:, 1]).pow(2).mean()
        comp["cons"] = float(cons.detach())
        total = total + cfg["lambda_cons"] * cons

    # differentiable Soft-F1 / Focal-Tversky event loss (align objective with the
    # F1 metric; alpha weights FP, beta weights FN -> beta>alpha favors recall/dust).
    # Optional PRECISION PHASE: from --tversky-switch-epoch, swap to (alpha2, beta2)
    # with alpha2>beta2 so the late (low-LR) epochs shave FP at held recall.
    if cfg.get("lambda_soft_f1", 0.0) > 0:
        a, b = cfg.get("tversky_alpha", 0.5), cfg.get("tversky_beta", 0.5)
        sw = cfg.get("tversky_switch_epoch", -1)
        if sw is not None and sw >= 0 and epoch >= sw and cfg.get("tversky_alpha2", -1.0) >= 0:
            a, b = cfg["tversky_alpha2"], cfg["tversky_beta2"]
        temp = cfg.get("softf1_temp", 3.0)
        tv_total = 0.0
        for pi, v in enumerate(cfg["target_vars"]):
            thr = PM_THRESHOLDS[v]
            m = tmask[:, pi]
            p = torch.sigmoid((pred_ug[:, pi] - thr) / temp)
            y = (target_ug[:, pi] > thr).float()
            tp = (p * y * m).sum()
            fp = (p * (1.0 - y) * m).sum()
            fn = ((1.0 - p) * y * m).sum()
            tversky = tp / (tp + a * fp + b * fn + 1.0)
            tv_total = tv_total + (1.0 - tversky)
        comp["softf1"] = float(tv_total.detach())
        total = total + cfg["lambda_soft_f1"] * ev_ramp * tv_total

    # FAR-aware penalty: predicting an exceedance where OBS is a non-event.
    # Optional HALO weighting (--far-halo-weight): FPs concentrate in halos AROUND real
    # events (SGCER diagnosis); up-weight non-event cells within a dilated ring of the
    # observed events instead of pushing a global suppression (which collapses recall).
    if cfg.get("lambda_far", 0.0) > 0:
        halo_w = cfg.get("far_halo_weight", 0.0)
        hk = int(cfg.get("far_halo_kernel", 7))
        # EVIDENCE-WEIGHTED FAR: a uniform FAR penalty suppresses PM10 everywhere -> the
        # coarse/dust branch under-fires (the observed negative-bias drift). RELAX the PM10
        # FAR penalty (up to -50%) where there is leak-safe dust EVIDENCE at init (high
        # init coarse-fraction) AND it is a KR/MAM dust context, so recall is kept where
        # dust is plausible; the penalty is undiminished elsewhere (clean regimes).
        ew = cfg.get("evidence_weighted_far", False)
        ev_w10 = None
        if ew:
            pm0 = batch["pm0_log"].to(device).float()
            cm25 = torch.expm1(torch.clamp(pm0[:, 0], -20.0, _LOG_CLAMP))
            cm10 = torch.expm1(torch.clamp(pm0[:, 1], -20.0, _LOG_CLAMP))
            cf_init = torch.clamp(cm10 - cm25, min=0.0) / (cm10 + 1.0)
            dust_gate = dust_gate_from_coarse_frac(
                cf_init, cfg.get("dust_thr", DUST_COARSE_FRAC_THR))           # [B,H,W]
            rid = batch["region_id"].to(device)
            kr = ((rid >= 1) & (rid <= 19)).float()
            month = ((batch["target_time"].to(device) // 10000) % 100)
            mam = ((month >= 3) & (month <= 5)).float().view(-1, 1, 1)
            kr_mam = torch.clamp(kr + mam, max=1.0)                       # KR-or-MAM dust context
            ev_w10 = 1.0 - 0.5 * dust_gate * kr_mam                       # in [0.5, 1.0]
        far_total = 0.0
        for pi, v in enumerate(cfg["target_vars"]):
            thr = PM_THRESHOLDS[v]
            m = tmask[:, pi]
            non_event = (target_ug[:, pi] <= thr).float() * m
            wcell = 1.0
            if halo_w > 0:
                ev_obs = ((target_ug[:, pi] > thr).float() * m).unsqueeze(1)
                halo = F.max_pool2d(ev_obs, hk, stride=1, padding=hk // 2).squeeze(1)
                wcell = 1.0 + halo_w * halo          # ring cells only (events excluded by non_event)
            if ev_w10 is not None and v == "pm10":
                wcell = wcell * ev_w10               # relax FP penalty where dust is plausible
            soft_exc = torch.sigmoid((pred_ug[:, pi] - thr) / cfg["far_temp"])
            far_total = far_total + ((soft_exc * non_event * wcell).sum()
                                     / (non_event * wcell).sum().clamp(min=1.0))
        comp["far"] = float(far_total.detach())
        total = total + cfg["lambda_far"] * far_total

    # Multi-quantile pinball loss (log space, masked). Lower quantiles give a
    # precision-heavy decision frontier (fire only when q25 crosses the threshold),
    # upper quantiles a recall-heavy dust-warning frontier. Unweighted on purpose:
    # the event-weighted huber already shapes q50; quantiles calibrate around it.
    pq = out.get("pred_log_q")
    if pq is not None and cfg.get("lambda_pinball", 0.0) > 0:
        pq = pq.float()
        pin_total = 0.0
        for qi, tau in enumerate(cfg.get("quantile_levels", [])):
            l_q = 0.0
            for pi, v in enumerate(cfg["target_vars"]):
                m = tmask[:, pi]
                diff = target_log[:, pi] - pq[:, qi, pi]
                pl = torch.maximum(tau * diff, (tau - 1.0) * diff)
                l_q = l_q + (pl * m).sum() / m.sum().clamp(min=1.0)
            comp[f"pinb{int(round(tau * 100)):02d}"] = float(l_q.detach())
            pin_total = pin_total + l_q
        comp["qspread"] = float((pq[:, -1] - pq[:, 0]).mean().detach())
        total = total + cfg["lambda_pinball"] * pin_total

    # additive-coarse magnitude (diagnostic only; supervised via coarse-obs/huber)
    if out.get("coarse_add_ug") is not None:
        comp["cadd"] = float(out["coarse_add_ug"].float().mean().detach())

    # keep the correction small + speckle-free (preserve dense base structure)
    r = out["residual_log"].float()
    if cfg.get("lambda_resid_mag", 0.0) > 0:
        rmag = r.abs().mean()
        comp["rmag"] = float(rmag.detach())
        total = total + cfg["lambda_resid_mag"] * rmag
    if cfg.get("lambda_resid_smooth", 0.0) > 0 or cfg["lambda_grad"] > 0:
        tv = (r[:, :, 1:, :] - r[:, :, :-1, :]).abs().mean() + \
             (r[:, :, :, 1:] - r[:, :, :, :-1]).abs().mean()
        lam_sm = cfg.get("lambda_resid_smooth", 0.0) + cfg["lambda_grad"]
        comp["rsm"] = float(tv.detach())
        total = total + lam_sm * tv

    # action-model regularization (only when an action head is present)
    ap = out.get("action_probs")
    if ap is not None:
        q = ap.mean(dim=(0, 2, 3))           # [K] mean usage keep/suppress/amplify/fine (grad-enabled)
        comp["a_keep"], comp["a_supp"] = float(q[0].detach()), float(q[1].detach())
        comp["a_amp"], comp["a_fine"] = float(q[2].detach()), float(q[3].detach())
        # v2 STRONG grades were never logged, so their usage was invisible: the printed
        # four summing to ~1.00 was the only hint that idx 4/5 sit near zero. The dust-gate
        # experiments turn on exactly these, so log them.
        comp["a_supp_s"] = float(q[4].detach()) if q.shape[0] > 4 else 0.0
        comp["a_amp_s"] = float(q[5].detach()) if q.shape[0] > 5 else 0.0
        ent = -(ap.clamp_min(1e-6).log() * ap).sum(dim=1).mean()
        comp["a_ent"] = float(ent.detach())
        if cfg.get("lambda_action_entropy", 0.0) > 0:    # (v1) entropy bonus -> tends to uniform; off in v2
            total = total - cfg["lambda_action_entropy"] * ent
        # (v2) usage prior: KL(mean_usage || KEEP-favored prior) — anti-collapse WITHOUT forcing uniform
        if cfg.get("lambda_action_prior", 0.0) > 0:
            K = q.shape[0]
            p = torch.full((K,), 0.60 / max(1, K - 1), device=q.device)
            p[0] = 0.40                                        # KEEP-favored, any K
            kl = (q.clamp_min(1e-6) * (q.clamp_min(1e-6).log() - p.log())).sum()
            comp["a_prior"] = float(kl.detach())
            total = total + cfg["lambda_action_prior"] * kl
        # physical-knowledge regime guard: do not AMPLIFY outside the dust regime
        if cfg.get("lambda_regime", 0.0) > 0 and len(cfg["target_vars"]) == 2:
            pm0 = batch["pm0_log"].to(device).float()
            cm25 = torch.expm1(torch.clamp(pm0[:, 0], -20.0, _LOG_CLAMP))
            cm10 = torch.expm1(torch.clamp(pm0[:, 1], -20.0, _LOG_CLAMP))
            coarse_frac = torch.clamp(cm10 - cm25, min=0.0) / (cm10 + 1.0)
            dust_soft = dust_gate_from_coarse_frac(
                coarse_frac, cfg.get("dust_thr", DUST_COARSE_FRAC_THR))   # (was 0.4: drift)
            amp_p = ap[:, 2] + (ap[:, 5] if ap.shape[1] > 5 else 0.0)   # all AMPLIFY grades
            l_regime = (amp_p * (1.0 - dust_soft)).mean()
            comp["regime"] = float(l_regime.detach())
            total = total + cfg["lambda_regime"] * l_regime
        # REANALYSIS-SUPERVISED ACTION distillation: the CMAQr teacher's IMPLIED
        # correction (does the reanalysis grow/shrink PM from init to the future?)
        # supervises the student's action choice. Teacher label from log(CMAQ_fut)-log(CMAQ_init):
        #   AMPLIFY where it grows, SUPPRESS where it falls, KEEP if ~unchanged, else FINE.
        if cfg.get("lambda_action_distill", 0.0) > 0 and batch.get("teacher_pm_log") is not None:
            tlog = batch["teacher_pm_log"].to(device).float()
            pm0 = batch["pm0_log"].to(device).float()
            delta = (tlog - pm0[:, :tlog.shape[1]]).mean(dim=1)     # [B,H,W] mean log-delta fut-init
            lab = torch.full(delta.shape, 3, dtype=torch.long, device=device)   # FINE default
            lab = torch.where(delta.abs() < 0.05, torch.zeros_like(lab), lab)     # KEEP
            lab = torch.where(delta > 0.15, torch.full_like(lab, 2), lab)         # AMPLIFY
            lab = torch.where(delta < -0.15, torch.full_like(lab, 1), lab)        # SUPPRESS
            l_actd = F.nll_loss(ap.clamp_min(1e-6).log(), lab)
            comp["actdist"] = float(l_actd.detach())
            total = total + cfg["lambda_action_distill"] * l_actd
        # ACTION-NATURALNESS (leak-safe): the dominant action's sign must match the net
        # correction it produces over the causal prior. SUPPRESS must not raise, AMPLIFY
        # must not lower, KEEP must stay near the prior. Grounds the action in the prior.
        if cfg.get("lambda_action_natural", 0.0) > 0:
            r_mean = out["residual_log"].float().mean(dim=1)              # [B,H,W] pred_log - pm0_log
            sup_p = ap[:, 1] + (ap[:, 4] if ap.shape[1] > 4 else 0.0)
            amp_p2 = ap[:, 2] + (ap[:, 5] if ap.shape[1] > 5 else 0.0)
            l_supp = (sup_p * F.relu(r_mean)).mean()                     # SUPPRESS shouldn't go up
            l_amp = (amp_p2 * F.relu(-r_mean)).mean()                    # AMPLIFY shouldn't go down
            l_keep = (ap[:, 0] * r_mean.abs()).mean()                    # KEEP ~ prior
            l_anat = l_supp + l_amp + l_keep
            comp["anat"] = float(l_anat.detach())
            total = total + cfg["lambda_action_natural"] * l_anat

    # PhysChem-REPA: align the hidden feature (via cheap 1x1 projections) to physical
    # (morphology) and chemical-regime teacher representations derived — leak-safe — from
    # the training-only CMAQr-future teacher and the causal init. NOT an output copy of
    # CMAQr: the teacher shapes the REPRESENTATION, and the target is stop-gradient.
    if (out.get("z_morph") is not None and batch.get("teacher_pm_log") is not None
            and (cfg.get("lambda_morph_repa", 0.0) > 0 or cfg.get("lambda_chem_repa", 0.0) > 0)):
        tlog = batch["teacher_pm_log"].to(device).float()                # [B,2,H,W] log1p(CMAQ_future)
        pm0 = batch["pm0_log"].to(device).float()[:, :tlog.shape[1]]     # causal init (leak-safe)
        tug = torch.expm1(torch.clamp(tlog, -20.0, _LOG_CLAMP))
        # morphology teacher: future soft-events + local core-surround contrast
        e25 = torch.sigmoid((tug[:, 0] - PM_THRESHOLDS["pm2p5"]) / 10.0)
        e10 = torch.sigmoid((tug[:, 1] - PM_THRESHOLDS["pm10"]) / 20.0)
        c25 = tlog[:, 0] - F.avg_pool2d(tlog[:, 0:1], 3, 1, 1).squeeze(1)
        c10 = tlog[:, 1] - F.avg_pool2d(tlog[:, 1:2], 3, 1, 1).squeeze(1)
        t_morph = torch.stack([e25, e10, c25, c10], dim=1).detach()      # [B,4,H,W]
        # chemistry teacher: future dust coarse-fraction gate + growth tendency
        coarse_frac = torch.clamp(tug[:, 1] - tug[:, 0], min=0.0) / (tug[:, 1] + 1.0)
        dust = dust_gate_from_coarse_frac(
            coarse_frac, cfg.get("dust_thr", DUST_COARSE_FRAC_THR))
        d25 = torch.tanh(tlog[:, 0] - pm0[:, 0])
        d10 = torch.tanh(tlog[:, 1] - pm0[:, 1])
        t_chem = torch.stack([dust, d25, d10], dim=1).detach()           # [B,3,H,W]
        if cfg.get("lambda_morph_repa", 0.0) > 0:
            l_morph = (1.0 - F.cosine_similarity(out["z_morph"].float(), t_morph, dim=1, eps=1e-6)).mean()
            comp["morph"] = float(l_morph.detach())
            total = total + repa_scale * cfg["lambda_morph_repa"] * l_morph
        if cfg.get("lambda_chem_repa", 0.0) > 0:
            l_chem = (1.0 - F.cosine_similarity(out["z_chem"].float(), t_chem, dim=1, eps=1e-6)).mean()
            comp["chem"] = float(l_chem.detach())
            total = total + repa_scale * cfg["lambda_chem_repa"] * l_chem

    return total, comp


def compute_joint_loss(out, batch, cfg, device, epoch: int = 0):
    """Joint-lead loss: flatten [B,T,...] -> [B*T,...] and reuse compute_loss for every
    per-lead term, then add (a) a lead-VALIDITY-masked teacher (a missing CMAQ day must
    not pull the prediction toward log1p(0)) and (b) the cross-lead event-flicker
    curvature penalty |p(t+1)-2p(t)+p(t-1)| that per-lead training cannot express."""
    pj = out["pred_log_joint"].float()                 # [B,T,P,H,W]
    Bx, Tj = pj.shape[0], pj.shape[1]
    flat_out = {"pred_log": pj.reshape(Bx * Tj, *pj.shape[2:]),
                "residual_log": out["residual_log_joint"].float().reshape(Bx * Tj, *pj.shape[2:]),
                "event_logits": None, "action_probs": None}
    if out.get("coarse_pred_joint") is not None:      # joint fine-coarse: flatten [B,T,H,W]
        cj = out["coarse_pred_joint"].float()
        flat_out["coarse_pred"] = cj.reshape(Bx * Tj, *cj.shape[2:])
    pm0 = batch["pm0_log"].to(device)
    flat_batch = {
        "target_ugm3": batch["target_ugm3"].to(device).reshape(Bx * Tj, *pj.shape[2:]),
        "target_mask": batch["target_mask"].to(device).reshape(Bx * Tj, *pj.shape[2:]),
        "region_id": batch["region_id"].to(device).repeat_interleave(Tj, dim=0),
        "target_time": batch["target_times"].to(device).reshape(-1),
        "pm0_log": pm0.repeat_interleave(Tj, dim=0),
    }
    cfg_flat = dict(cfg)
    cfg_flat["lambda_teacher"] = 0.0                   # handled below with validity mask
    total, comp = compute_loss(flat_out, flat_batch, cfg_flat, device, epoch=epoch)

    if cfg.get("lambda_teacher", 0.0) > 0 and batch.get("teacher_pm_log") is not None:
        tlog = batch["teacher_pm_log"].to(device).float()          # [B,T,2,H,W]
        tval = batch["teacher_valid"].to(device).float().view(Bx, Tj, 1, 1, 1)
        th = F.huber_loss(pj[:, :, :2], tlog, reduction="none", delta=cfg["huber_delta"])
        th = (th * tval).sum() / (tval.expand_as(th)).sum().clamp(min=1.0)
        comp["teacher"] = float(th.detach())
        total = total + cfg["lambda_teacher"] * th

    if cfg.get("lambda_lead_curv", 0.0) > 0 and Tj >= 3:
        pug = torch.expm1(torch.clamp(pj, -20.0, _LOG_CLAMP))      # [B,T,P,H,W]
        temp = cfg.get("softf1_temp", 3.0)
        cur = 0.0
        for pi, v in enumerate(cfg["target_vars"]):
            pe = torch.sigmoid((pug[:, :, pi] - PM_THRESHOLDS[v]) / temp)   # [B,T,H,W]
            cur = cur + (pe[:, 2:] - 2.0 * pe[:, 1:-1] + pe[:, :-2]).abs().mean()
        comp["leadcurv"] = float(cur.detach())
        total = total + cfg["lambda_lead_curv"] * cur

    # PHYSICAL TEMPORAL-CONSISTENCY injection (joint-leads). Per-lead direct prediction has
    # no notion of its own adjacent-lead outputs; these terms constrain the EVOLUTION of the
    # predicted field across leads with physical knowledge, without an autoregressive path:
    # (1) TEACHER TENDENCY: match dlog(pred)/dlead to the CMAQr reanalysis tendency
    #     (transport/chemistry evolution RATES). Level-offset invariant — unlike plain
    #     teacher distill it cannot fight the OBS level calibration; pairs masked by
    #     teacher validity at BOTH leads.
    if cfg.get("lambda_teacher_tend", 0.0) > 0 and batch.get("teacher_pm_log") is not None and Tj >= 2:
        tlog = batch["teacher_pm_log"].to(device).float()          # [B,T,2,H,W]
        tval = batch["teacher_valid"].to(device).float()           # [B,T]
        dp = pj[:, 1:, :2] - pj[:, :-1, :2]
        dt = tlog[:, 1:] - tlog[:, :-1]
        pv = (tval[:, 1:] * tval[:, :-1]).view(Bx, Tj - 1, 1, 1, 1)
        tt = F.huber_loss(dp, dt, reduction="none", delta=cfg["huber_delta"])
        l_tt = (tt * pv).sum() / pv.expand_as(tt).sum().clamp(min=1.0)
        comp["ttend"] = float(l_tt.detach())
        total = total + cfg["lambda_teacher_tend"] * l_tt
    # (2) OBS TENDENCY: match the predicted change between adjacent leads to the OBSERVED
    #     change at stations valid at both leads (real-world dynamics; sparse, unbiased).
    if cfg.get("lambda_obs_tend", 0.0) > 0 and Tj >= 2:
        tgt = batch["target_ugm3"].to(device)                      # [B,T,P,H,W]
        msk = (batch["target_mask"].to(device) > 0.5).float()
        tl = torch.log1p(torch.clamp(tgt, min=0.0))
        dp = pj[:, 1:] - pj[:, :-1]
        do = tl[:, 1:] - tl[:, :-1]
        mp = msk[:, 1:] * msk[:, :-1]
        ot = F.huber_loss(dp, do, reduction="none", delta=cfg["huber_delta"])
        l_ot = (ot * mp).sum() / mp.sum().clamp(min=1.0)
        comp["otend"] = float(l_ot.detach())
        total = total + cfg["lambda_obs_tend"] * l_ot
    # (3) FIELD SMOOTHNESS: second difference of the log-field across leads (dense prior:
    #     PM evolves smoothly at the 6h scale; the event-flicker term above only sees
    #     cells near the threshold, this one regularizes the whole field).
    if cfg.get("lambda_lead_curv_log", 0.0) > 0 and Tj >= 3:
        c = (pj[:, 2:] - 2.0 * pj[:, 1:-1] + pj[:, :-2]).abs().mean()
        comp["curvlog"] = float(c.detach())
        total = total + cfg["lambda_lead_curv_log"] * c
    # (4) TRANSPORT CONE: PM cannot teleport — the field at lead l+1 must be explainable by
    #     transport from a NEIGHBORHOOD of lead l (bounded wind speed: kernel/2 cells per
    #     6h step) plus bounded local production (margin, log space). One-sided: decay/washout
    #     can be arbitrarily fast, creation beyond the cone+margin is penalized.
    if cfg.get("lambda_transport_cone", 0.0) > 0 and Tj >= 2:
        k = int(cfg.get("cone_kernel", 21))
        marg = float(cfg.get("cone_margin", 0.4))
        Hh, Ww = pj.shape[-2], pj.shape[-1]
        prev = pj[:, :-1].reshape(-1, 1, Hh, Ww)
        nbmax = F.max_pool2d(prev, k, stride=1, padding=k // 2).reshape(pj[:, 1:].shape)
        l_cone = F.relu(pj[:, 1:] - nbmax - marg).mean()
        comp["cone"] = float(l_cone.detach())
        total = total + cfg["lambda_transport_cone"] * l_cone
    # (5) MASS-BUDGET TENDENCY: the domain-mean mass change between adjacent leads must
    #     match the reanalysis mass tendency (sources/sinks integrate to the same budget).
    #     Scalar per (pair, pollutant) — very robust, cannot be gamed spatially.
    if cfg.get("lambda_mass_tend", 0.0) > 0 and batch.get("teacher_pm_log") is not None and Tj >= 2:
        tlog = batch["teacher_pm_log"].to(device).float()
        tval = batch["teacher_valid"].to(device).float()
        pug = torch.expm1(torch.clamp(pj[:, :, :2], -20.0, _LOG_CLAMP)).mean(dim=(-2, -1))  # [B,T,2]
        tug = torch.expm1(torch.clamp(tlog, -20.0, _LOG_CLAMP)).mean(dim=(-2, -1))          # [B,T,2]
        pv = (tval[:, 1:] * tval[:, :-1]).unsqueeze(-1)                                     # [B,T-1,1]
        mt = F.huber_loss(pug[:, 1:] - pug[:, :-1], tug[:, 1:] - tug[:, :-1],
                          reduction="none", delta=1.0)
        l_mt = (mt * pv).sum() / pv.expand_as(mt).sum().clamp(min=1.0)
        comp["masst"] = float(l_mt.detach())
        total = total + cfg["lambda_mass_tend"] * l_mt
    # (6) SPREAD MATCHING: per-lead SPATIAL std of the log-field must match the teacher's —
    #     the anti-blur term. Long-lead failure is conditional-spread collapse (regression
    #     to the mean); pointwise losses reward blur, this term directly forbids it.
    if cfg.get("lambda_spread_tend", 0.0) > 0 and batch.get("teacher_pm_log") is not None:
        tlog = batch["teacher_pm_log"].to(device).float()
        tval = batch["teacher_valid"].to(device).float()
        sp_p = pj[:, :, :2].std(dim=(-2, -1))                    # [B,T,2]
        sp_t = tlog.std(dim=(-2, -1))
        pv = tval.unsqueeze(-1)
        sd = F.huber_loss(sp_p, sp_t, reduction="none", delta=0.2)
        l_sp = (sd * pv).sum() / pv.expand_as(sd).sum().clamp(min=1.0)
        comp["spread"] = float(l_sp.detach())
        total = total + cfg["lambda_spread_tend"] * l_sp
    # (7) CROSS-INIT (issue-time) CONSISTENCY: the forecast issued at init for valid time V
    #     must agree with the forecast issued 6h LATER for the same V. The later issue has
    #     fresher observations -> stop-gradient on it; the earlier forecast learns to
    #     anticipate its own better-informed future revision (anti-jumpiness).
    if (cfg.get("lambda_init_consistency", 0.0) > 0 and out.get("pred_log_joint2") is not None
            and Tj >= 2):
        pj2 = out["pred_log_joint2"].float().detach()            # later-issued (init+6h)
        pv = batch["pair_valid"].to(device).float().view(Bx, 1, 1, 1, 1)
        ic = F.huber_loss(pj[:, 1:], pj2[:, :-1], reduction="none", delta=cfg["huber_delta"])
        l_ic = (ic * pv).sum() / (pv.expand_as(ic)).sum().clamp(min=1.0)
        comp["initc"] = float(l_ic.detach())
        total = total + cfg["lambda_init_consistency"] * l_ic
    return total, comp


class ARChainDataset(torch.utils.data.Dataset):
    """Chains of J consecutive (init, k=1) samples for AR training.

    Item: x_sk [J,C,H,W] skeleton inputs (step j's x has CORRECT time encodings
    for target t0+j*sh and REAL obs frames <= its init; frames > t0 and the
    exogenous channels are replaced in-graph by ar_train_step), plus per-step
    targets/masks/teacher and the shared region grid.
    """

    def __init__(self, base, steps: int):
        import numpy as _np
        self.base, self.J = base, int(steps)
        S = _np.asarray(base.samples)
        self.sidx = {(int(a), int(b)): i for i, (a, b) in enumerate(S[:, :2])}
        sh = base.step_hours
        ios = sorted({int(a) for a, b in S[:, :2] if int(b) == 1})
        self.chains = [io for io in ios
                       if all((io + sh * j, 1) in self.sidx for j in range(self.J))]

    def __len__(self):
        return len(self.chains)

    def __getitem__(self, i):
        io = self.chains[i]
        sh = self.base.step_hours
        its = [self.base[self.sidx[(io + sh * j, 1)]] for j in range(self.J)]
        out = {
            "x_sk": torch.stack([it["x"] for it in its]),               # [J,C,H,W]
            "pm0_log": its[0]["pm0_log"],
            "tgt": torch.stack([it["target_ugm3"] for it in its]),      # [J,P,H,W]
            "tmask": torch.stack([it["target_mask"] for it in its]),
            "region_id": its[0]["region_id"],
            "target_time": torch.tensor([it["target_time"] for it in its],
                                        dtype=torch.long),              # [J]
        }
        if "teacher_pm_log" in its[0]:
            out["teacher"] = torch.stack([it["teacher_pm_log"] for it in its])
        return out


def build_ar_ctx(ds, norm_stats, cfg):
    """Channel bookkeeping for in-graph AR state substitution."""
    names = ds.channel_names()
    vars_ = list(cfg["target_vars"])
    HO = list(ds.history_offsets)
    dyn = tuple([f"{v}_log_h" for v in vars_] + ["lead_", "hod_", "doy_", "mon_",
                "lat_n", "lon_n", "source_mask", "distance_n", "actfb_", "obs0h_"]
                + [f"{v}_valid_frac" for v in vars_] + [f"fused_{v}" for v in vars_])
    return {
        "vars": vars_, "HO": HO, "sh": int(ds.step_hours),
        "hist": {v: [names.index(f"{v}_log_h{o}") for o in HO] for v in vars_},
        "vfrac": {v: names.index(f"{v}_valid_frac") for v in vars_},
        "fused": {v: names.index(f"fused_{v}_init_log") for v in vars_
                  if f"fused_{v}_init_log" in names},
        "masks": [i for i, n in enumerate(names) if n.startswith("obs0h_")],
        "frozen": [i for i, n in enumerate(names) if not n.startswith(dyn)],
        "mean": {v: float(norm_stats[f"{v}_log_mean"]) for v in vars_},
        "std": {v: float(norm_stats[f"{v}_log_std"]) for v in vars_},
    }


def ar_train_step(model, batch, cfg, device, epoch, ctx, autocast, J):
    """One AR-training step: roll J steps, per-step compute_loss, mean loss."""
    _LC = float(np.log1p(5000.0))
    xsk = batch["x_sk"].to(device, non_blocking=True)          # [B,J,C,H,W]
    pm0 = batch["pm0_log"].to(device, non_blocking=True)
    rid = batch["region_id"].to(device, non_blocking=True)
    B = xsk.shape[0]
    ones = torch.ones(B, dtype=torch.long, device=device)
    frozen = xsk[:, 0][:, ctx["frozen"]].clone()
    x = xsk[:, 0].clone()
    preds = {}
    total = 0.0
    comp: Dict[str, float] = {}
    for j in range(1, J + 1):
        with autocast():
            out = model(x, pm0, ones)
        pseudo = {"target_ugm3": batch["tgt"][:, j - 1].to(device, non_blocking=True),
                  "target_mask": batch["tmask"][:, j - 1].to(device, non_blocking=True),
                  "region_id": rid, "pm0_log": pm0,
                  "target_time": batch["target_time"][:, j - 1]}
        if "teacher" in batch:
            pseudo["teacher_pm_log"] = batch["teacher"][:, j - 1].to(device,
                                                                     non_blocking=True)
        lj, cj = compute_loss(out, pseudo, cfg, device, epoch=epoch)
        total = total + lj
        for k, cv in cj.items():
            comp[k] = comp.get(k, 0.0) + cv / J
        if j < J:
            pred_log = torch.clamp(out["pred_log"].float(), -20.0, _LC)
            preds[j * ctx["sh"]] = pred_log
            x = xsk[:, j].clone()
            x[:, ctx["frozen"]] = frozen
            for pi, v in enumerate(ctx["vars"]):
                for fi, off in enumerate(ctx["HO"]):
                    rel = j * ctx["sh"] + off
                    if rel > 0:
                        x[:, ctx["hist"][v][fi]] = ((preds[rel][:, pi] - ctx["mean"][v])
                                                    / ctx["std"][v])
                x[:, ctx["vfrac"][v]] = 1.0
                if v in ctx["fused"]:
                    x[:, ctx["fused"][v]] = ((pred_log[:, pi] - ctx["mean"][v])
                                             / ctx["std"][v])
            for mi in ctx["masks"]:
                x[:, mi] = 1.0
            pm0 = pred_log
    return total / J, comp


def build_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", required=True)
    ap.add_argument("--obs-root", default="data/obs_asia_1h_0p25")
    ap.add_argument("--cmaq-root", default="data/cmaq_asia_1h_0p25")
    ap.add_argument("--train-start", default="2016010100")
    ap.add_argument("--train-end", default="2021123123")
    ap.add_argument("--val-start", default="2022010100")
    ap.add_argument("--val-end", default="2022123123")
    ap.add_argument("--step-hours", type=int, default=6)
    ap.add_argument("--max-lead-steps", type=int, default=20)
    ap.add_argument("--pollutants", default="pm2p5,pm10")
    ap.add_argument("--model", default="lead_film_dilated")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--blocks", type=int, default=9)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--no-event-head", action="store_true")
    ap.add_argument("--use-cmaq", action="store_true")
    ap.add_argument("--residual-base", default="persistence", choices=["persistence", "cmaq"],
                    help="persistence=OBS LOCF (sparse->climatology); cmaq=CMAQ forecast field (dense)")
    ap.add_argument("--viz-style", default="scatter", choices=["scatter", "continuous"],
                    help="scatter=existing test panels; continuous=dense forecast-style fields")
    # bounded residual head (protect the dense CMAQ base)
    ap.add_argument("--bounded-residual", action="store_true",
                    help="pred_log = base + scale*tanh(residual), per-pollutant learnable scale")
    ap.add_argument("--residual-scale-init", type=float, default=0.07)
    # richer inputs
    ap.add_argument("--history-hours", default=None,
                    help="comma list, e.g. -54,-48,-42,-36,-30,-24,-18,-12,-6,0 (default -24,-18,-12,-6,0)")
    ap.add_argument("--temporal-encoder", default="none", choices=["none", "tconv"])
    ap.add_argument("--trend-features", action="store_true",
                    help="append h0-h6 / h0-h24 / mean / max trend channels per pollutant")
    ap.add_argument("--use-cmaq-components", action="store_true",
                    help="add CMAQ coarse/MISC_10/fractions/init-PM channels (PM10 dust signal)")
    ap.add_argument("--cmaq-perturb", type=float, default=0.0,
                    help="train-only multiplicative CMAQ input jitter sigma (robustness)")
    # action-model head (typed bounded corrective actions over the CMAQ prior)
    ap.add_argument("--action-head", action="store_true",
                    help="KEEP/SUPPRESS/AMPLIFY/FINE typed bounded actions instead of one residual")
    ap.add_argument("--action-scale-init", type=float, default=0.12)
    ap.add_argument("--trust-gate", action="store_true",
                    help="input-state trust gate (guideline B1): a scalar spatial gate "
                         "multiplies the transported action content before the refine trunk. "
                         "g=1 full transfer, g=0 no-transfer. Zero-init -> starts at ~0.95.")
    ap.add_argument("--no-gate-uncertainty", action="store_true",
                    help="with --trust-gate: do NOT feed uncertainty into the gate (action-only "
                         "gate, for the G1 vs G3 ablation)")
    ap.add_argument("--feedback-content", choices=("hand", "learned"), default="hand",
                    help="what rides the transfer channels: hand-crafted decision/state maps "
                         "or a LEARNED message head on the draft's trunk features (zero-init)")
    ap.add_argument("--feedback-inject", choices=("input", "deep"), default="input",
                    help="where the refine pass consumes the transferred channels: input "
                         "channels only, or additionally stem+mid-depth zero-init 1x1 convs")
    ap.add_argument("--feedback-dropout", type=float, default=0.0,
                    help="prob of zeroing the action content during training (keeps the g->0 "
                         "no-transfer regime on-manifold for the gate)")
    ap.add_argument("--p-flow-mult", type=float, default=1.0,
                    help="multiplier on the P-state advection displacement (0 = relay the "
                         "correction state at its draft location; the R0 decomposition arm)")
    ap.add_argument("--u-flow-mult", type=float, default=1.0,
                    help="multiplier on the U-state advection displacement (0 = relay the "
                         "uncertainty state at its draft location)")
    ap.add_argument("--action-statefix", action="store_true",
                    help="Round-1 transport-correctness fixes for rand/randunc: advect the "
                         "activity channel, add an advected confidence channel (activity != "
                         "confidence) + a warp-valid channel, cap gap at gap_cap (not 8), and "
                         "make the consistency target gap-aware + weighted by activity*conf. "
                         "Adds 2 feedback channels. Requires mode in (rand, randunc, randunc2).")
    ap.add_argument("--action-levels", choices=["v1", "v2", "v3"], default="v1",
                    help="v2 = graded ladder {-1,-1/2,0,+1/2,+1,fine} + continuous amplitude field")
    ap.add_argument("--action-feedback-mode",
                    choices=["raw", "flow", "world", "decision", "chain", "mid", "gap", "rand", "randpure", "randunc", "randunc2", "certgate", "unconly", "uncnone", "zerofb", "shufact", "noisefb", "fieldfb"],
                    default="raw",
                    help="raw = action probs + residual | flow = KNOWLEDGE form: decisions "
                         "ADVECTED along the flow + polarity + confidence (requires --flow-prompt)")
    ap.add_argument("--unc-adv", action="store_true",
                    help="advect the unc_err input channels to the VALID time along the flow")
    ap.add_argument("--unc-station-hist", action="store_true",
                    help="E2: per-station CMAQ reliability over the history window "
                         "(mean |log CMAQ - log OBS| and its std, obs cells only)")
    ap.add_argument("--margin-station-gate", action="store_true",
                    help="E1: apply the MDN decision margin only on observed cells "
                         "(where the mixture sigma is actually supervised)")
    ap.add_argument("--margin-station-kappa", action="store_true",
                    help="E3: condition the margin scale kappa on local station evidence "
                         "as well as lead")
    ap.add_argument("--unc-input", action="store_true",
                    help="INPUT-side uncertainty channels: |CMAQ-OBS|@init + OBS volatility (4ch)")
    ap.add_argument("--cond-branch", choices=["none", "ctrl"], default="none",
                    help="flow ControlNet side-branch: split flow channels out of the trunk "
                         "and re-inject via zero-init convs (fc37/fc44 line)")
    ap.add_argument("--cond-inject", choices=["std", "deep"], default="std",
                    help="std = stem+mid; deep adds late-block + pre-head injection")
    ap.add_argument("--cond-lead-gate", action="store_true",
                    help="per-lead scalar gate on each injection (motion trust vs lead)")
    ap.add_argument("--cond-head-split", action="store_true",
                    help="separate pre-head injection per pollutant (PM10 accepts motion, "
                         "PM2.5 can decline)")
    ap.add_argument("--cond-xattn", action="store_true",
                    help="coarse cross-attention: fine queries fetch upwind evidence")
    ap.add_argument("--chem-gate", action="store_true",
                    help="CHEMISTRY AS ROUTER: chem channels feed a dedicated encoder whose "
                         "only output is a per-action logit offset (which action fires, never "
                         "how large). Measured motivation: as a concatenated input chemistry is "
                         "redundant given PM init (KL 0.003, 1.4 pct flips, -0.2 F1 when shuffled)")
    ap.add_argument("--chem-route", action="store_true",
                    help="with --chem-gate: also BLANK the chem channels in the trunk, so the "
                         "router is chemistry's only path (makes the attribution test decisive)")
    ap.add_argument("--chem-gate-width", type=int, default=32,
                    help="width of the chemistry router encoder")
    ap.add_argument("--dust-thr", type=float, default=None,
                    help="coarse-fraction threshold of the dust-regime gate (default 0.35). "
                         "Measured: 0.35 passes 68 pct of cells and does not separate PM10 "
                         "events (lift 1.01), i.e. it barely gates. Tighter values worth "
                         "testing: 0.60 (~22 pct of cells), 0.75 (~5 pct). Applies to BOTH "
                         "the head's AMPLIFY gate and the loss-side regime guard")
    ap.add_argument("--action-moe", type=int, default=0,
                    help=">=2: regime-routed mixture of typed-action experts")
    ap.add_argument("--film-decision", action="store_true",
                    help="decision-conditioned FiLM: pooled draft-decision stats join the lead embedding")
    ap.add_argument("--lambda-action-consist", type=float, default=0.0,
                    help="pull the refine action polarity toward the ADVECTED draft "
                         "polarity (decisions follow the flow), confidence-weighted")
    ap.add_argument("--action-feedback", action="store_true",
                    help="feed the previous lead's action probabilities + residual back as input "
                         "(2-pass ActionFeedbackWrapper; requires --action-head)")
    ap.add_argument("--gated-action", action="store_true",
                    help="chemistry-gate AMPLIFY -> AMPLIFY_DUST: fires only where init coarse-fraction "
                         "indicates the dust regime (structural, leak-safe from init PM totals)")
    ap.add_argument("--action-pollutant-specific", action="store_true",
                    help="give each pollutant its OWN action distribution (softmax over K per "
                         "pollutant) instead of one shared pi broadcast to both -- P0 showed PM2.5 "
                         "wants suppress/margin and PM10 wants amplify/recall, so a shared choice "
                         "forces negative transfer. OFF = bit-identical to the shared-pi model.")
    # PhysChem-REPA: feature-level alignment to physical/chemical teacher representations
    ap.add_argument("--physchem-repa", action="store_true",
                    help="add REPA-style hidden-feature alignment to morphology + chemistry teacher reps "
                         "(leak-safe: teacher shapes representation only, never input/output-copied)")
    ap.add_argument("--lambda-morph-repa", type=float, default=0.05,
                    help="weight on morphology-representation alignment (future event/contrast)")
    ap.add_argument("--lambda-chem-repa", type=float, default=0.03,
                    help="weight on chemistry-regime representation alignment (dust/tendency)")
    ap.add_argument("--lambda-action-natural", type=float, default=0.05,
                    help="action-naturalness: dominant action sign must match its net correction")
    ap.add_argument("--repa-decay-epoch", type=int, default=6,
                    help="epoch by which REPA weight decays to 0.1x (decay) / pretrain length (twostage)")
    ap.add_argument("--repa-schedule", choices=["decay", "constant", "twostage"], default="decay",
                    help="REPA weight schedule. decay=v1 (1->0.1); constant=v2 sustained alignment; "
                         "twostage=v2 representation pretrain then 0.1 floor")
    ap.add_argument("--train-init-stride", type=int, default=0,
                    help="TRAIN init stride in hours (0=step_hours). 3 doubles / 1 sextuples the "
                         "unique-init pool from the hourly archive; val keeps the 6h grid")
    ap.add_argument("--composite-kr-weight", type=float, default=0.3,
                    help="KR10 weight in the best_composite checkpoint selection")
    ap.add_argument("--init-phase-jitter-p", type=float, default=0.5,
                    help="probability a train sample's init leaves the 00/06/12/18 grid "
                         "(uniform 1..step-1 h offset); (1-p) stays exactly on-grid")
    ap.add_argument("--init-phase-jitter", action="store_true",
                    help="train-only: per-sample random init offset in [0,step_hours) so the model "
                         "sees all diurnal phases, not just the 00/06/12/18 grid (val stays on-grid)")
    ap.add_argument("--object-action", action="store_true",
                    help="object-level physchem action head (soft object masks -> object tokens -> "
                         "Transformer -> per-object bounded residual scattered by mask) instead of the "
                         "per-cell action head; localized amplification/suppression, less speckle")
    ap.add_argument("--fine-coarse-head", action="store_true",
                    help="Fine-Coarse factorized head: predict PM2.5 (fine) + coarse branches, "
                         "recompose PM10 = PM2.5 + coarse (structural PM10>=PM2.5, coarse>=0)")
    ap.add_argument("--fine-coarse-interact", action="store_true",
                    help="pollutant coupling: pooled fine<->coarse feature cross-attention before the "
                         "fine/coarse heads (identity at init, learnable per-branch alpha); PM2.5 and "
                         "coarse/dust branches exchange context without full-grid attention")
    ap.add_argument("--coarse-additive", action="store_true",
                    help="fine-coarse extension: ADDITIVE coarse term (softplus, upstream-dust-gated) "
                         "so dust can be created where coarse_init~0 (Korea before arrival); the "
                         "multiplicative branch alone can only scale existing coarse x0.6..1.65")
    ap.add_argument("--coarse-gate-kernel", type=int, default=63,
                    help="neighborhood max-pool kernel (cells) for the upstream dust gate (~8 deg)")
    ap.add_argument("--proper-nll", action="store_true",
                    help="use UNIFORM-weight mixture NLL (strict likelihood) instead of the "
                         "event-weighted NLL, to separate the distributional-training gain "
                         "from event reweighting (event skill stays with huber/event/soft-F1)")
    ap.add_argument("--det-two-state", action="store_true",
                    help="deterministic matched control (guideline Section 9): pred_log = "
                         "mu_base + sigmoid(a)*softplus(d), the MDN's mean parameterization "
                         "WITHOUT the distribution/NLL/UQ. Mutually exclusive with --unc-mdn. "
                         "Isolates whether the mode-aware gated mean correction alone explains "
                         "the point-forecast gain vs the probabilistic training.")
    ap.add_argument("--unc-mdn", action="store_true",
                    help="2-component mixture head + between-mode decision margin (fc57 port): "
                         "pred = mixture_mean + kappa(lead)*sqrt(pi(1-pi))*delta. Needs --lambda-nll "
                         "to anchor the mixture (see --lambda-nll). Default off = bit-identical.")
    ap.add_argument("--lambda-nll", type=float, default=0.0,
                    help="weight of the 2-component mixture NLL (source line used 0.3). WITHOUT this "
                         "the margin is an unconstrained free bias, not a between-mode std.")
    ap.add_argument("--mdn-pi-init", type=float, default=0.10,
                    help="initial event-mode weight pi (sigmoid bias)")
    ap.add_argument("--mdn-delta-init", type=float, default=0.50,
                    help="initial mode gap delta (softplus bias)")
    ap.add_argument("--mdn-kappa-init", type=float, default=0.4,
                    help="initial margin kappa (softplus bias; buy-only). Source line's ignition "
                         "level -- the margin fires from step 0 so pi/delta get gradient immediately")
    ap.add_argument("--mdn-margin-free", action="store_true",
                    help="let the F1-side losses shape sigma_between too (default: detached, so "
                         "soft-F1 tunes ONLY kappa and cannot distort the distribution)")
    ap.add_argument("--mdn-decision", choices=("margin", "none"), default="margin",
                    help="margin = fc57 decision axis (pred = mean + kappa*sigma_between); "
                         "none = calibration branch only, pred_log untouched")
    ap.add_argument("--mdn-faithful", action="store_true",
                    help="detach trunk features AND the point mean before the MDN branch, so "
                         "NLL/Brier train only the distribution head (use with --mdn-decision none)")
    ap.add_argument("--mdn-mean-preserving", action="store_true",
                    help="(1-pi)mu1 + pi*mu2 == pred_log exactly, so the mixture cannot shift "
                         "the deterministic field (use with --mdn-decision none)")
    ap.add_argument("--lambda-brier", type=float, default=0.0,
                    help="weight of the unweighted masked Brier loss on the exact mixture "
                         "exceedance probability (calibration; source line's winning aux)")
    ap.add_argument("--lambda-nll-teacher", type=float, default=0.0,
                    help="dense mixture NLL against log1p(CMAQ_future) on the cells the "
                         "observations do NOT cover. The mixture is otherwise supervised on "
                         "2.3%% of the grid, so the uncertainty field that gets advected "
                         "forward is untrained almost everywhere -- which is why shuffling "
                         "it spatially costs nothing. Try 0.1; this is a shape prior for the "
                         "unobserved cells, not a second regression target.")
    ap.add_argument("--transfer-uncertainty", action="store_true",
                    help="transport the draft's predictive uncertainty into reserved uncfb_* "
                         "channels, alongside the action-decision feedback")
    ap.add_argument("--uncertainty-feedback-mode", choices=("proxy3", "mdn5", "mdn7", "mdnstate6", "mdnstate4"),
                    default="mdn5",
                    help="proxy3 = action entropy + event-prob variance x2 (no MDN needed); "
                         "mdn5 = + mixture entropy x2 and between-mode sigma x2; mdn7 = + p_exc var")
    ap.add_argument("--uncertainty-control", choices=("none", "shuffle", "zero"), default="none",
                    help="ablation controls at IDENTICAL 2-pass compute: shuffle = real "
                         "uncertainty with spatial alignment destroyed; zero = no information")
    ap.add_argument("--quantile-head", action="store_true",
                    help="multi-quantile head: monotone q25/q75/q90 offsets around the main pred; "
                         "q25 = precision/FAR-control frontier, q90 = recall/dust-warning frontier")
    ap.add_argument("--quantile-levels", default="0.25,0.75,0.9",
                    help="comma list of quantile levels (exclude 0.5 = the main pred)")
    ap.add_argument("--lambda-pinball", type=float, default=0.2,
                    help="pinball (quantile) loss weight, applied when --quantile-head is on")
    ap.add_argument("--far-halo-weight", type=float, default=0.0,
                    help="extra FAR-loss weight on non-event cells in a dilated ring around observed "
                         "events (targets FP halos instead of global suppression); 0 = plain FAR loss")
    ap.add_argument("--far-halo-kernel", type=int, default=7,
                    help="dilation kernel (cells) for the FAR halo ring (~0.9 deg at 0.25 res)")
    ap.add_argument("--tversky-alpha2", type=float, default=-1.0,
                    help="PRECISION-phase Tversky FP weight, active from --tversky-switch-epoch")
    ap.add_argument("--tversky-beta2", type=float, default=-1.0,
                    help="PRECISION-phase Tversky FN weight")
    ap.add_argument("--tversky-switch-epoch", type=int, default=-1,
                    help="epoch at which the Tversky (alpha,beta) switch to (alpha2,beta2); -1 = never")
    ap.add_argument("--flow-prompt", action="store_true",
                    help="visual motion prompt: block-matching flow of high-PM structures from "
                         "CMAQ(init-step)->CMAQ(init) as (u,v) arrow channels + the init PM field "
                         "ADVECTED to each sample's lead (persistence-of-motion prior; leak-safe)")
    ap.add_argument("--lambda-unc-consist", type=float, default=0.0,
                    help="transport-consistency on the ORDERED UNCERTAINTY state, the mirror of "
                         "--lambda-action-consist. The correction state is transported AND pulled "
                         "toward its advected draft; the uncertainty state is transported and "
                         "consumed by nothing, and measures inert (shuffling it costs +0.16 +- 0.42 "
                         "against -1.66 for the correction). This asks the uncertainty to travel "
                         "consistently too, so the U shuffle control becomes a real test")
    ap.add_argument("--flow-adv-gate", action="store_true",
                    help="scale the flow_adv displacement per cell by the block-match "
                         "confidence, so the anchor travels as far as the match justifies "
                         "instead of a uniform k_eff everywhere")
    ap.add_argument("--flow-adv-gate-floor", type=float, default=0.0,
                    help="guaranteed fraction of the displacement kept where confidence "
                         "is 0 (0 = pure gate)")
    ap.add_argument("--self-prompt-mode", choices=["v2", "v3", "v3m", "v3u"], default="v2",
                    help="v2 = raw draft field/tendency/advected; v3 = KNOWLEDGE form: "
                         "predicted-motion arrows + event-probability + tendency; "
                         "v3m = the motion arrows ONLY (the attributable arm: the other two "
                         "v3 groups duplicate what mdnstate6/actfb already transfer); v3u = motion arrows + their MATCH CONFIDENCE (uncertainty on the motion "
                         "itself, same 1-best/mean definition as flow_conf_*)")
    ap.add_argument("--self-prompt", action="store_true",
                    help="v2 draft-and-refine SELF prompt: fill self_* channels with the model's "
                         "own lead-1 draft (field/evolution/one-step-advected) via a 2-pass "
                         "wrapper at train AND eval (requires --flow-prompt; not autoregressive)")
    ap.add_argument("--init-species-subset", default="all",
                    choices=["all", "misc_sia", "misc_only", "no_misc", "sia_only", "shuffle"],
                    help="species ablation: which init species channels (shuffle = spatial-roll control)")
    ap.add_argument("--init-gas", action="store_true",
                    help="init-time gas/oxidant channels (pm1 + tc CO/NO/NO2/O3/SO2 SPATIAL "
                         "fields from aurora_surf; secondary-aerosol formation regime)")
    ap.add_argument("--init-met", action="store_true",
                    help="init-time met scalars 2t/10u/10v/msl (NOTE spatially constant "
                         "domain proxies, synoptic context only)")
    ap.add_argument("--chem-prompt", action="store_true",
                    help="chemistry KNOWLEDGE prompt: SIA formation-potential / dust-regime / "
                         "combustion maps + lead-advected SIA & dust (requires flow+species)")
    ap.add_argument("--obs-gas", action="store_true",
                    help="OBS gas history channels (so2/no2/o3/co LOCF at init + valid frac; ppm)")
    ap.add_argument("--pevent-dual", action="store_true",
                    help="dual event head: position-gated specialist head (KR decision boundary)")
    ap.add_argument("--init-species", action="store_true",
                    help="append the 12 CMAQ aerosol species at INIT time as input channels "
                         "(leak-safe, deployable; requires --causal-student)")
    ap.add_argument("--cmaq-history", action="store_true",
                    help="append CMAQ PM2.5/PM10 at the older history offsets (-24…-6 h) as "
                         "input channels — CMAQ trajectory, not just the t0 snapshot "
                         "(leak-safe; requires --causal-student)")
    ap.add_argument("--joint-leads", action="store_true",
                    help="JOINT multi-lead decoding: one sample = one init; the trunk runs once "
                         "and a light per-lead FiLM decoder emits ALL leads (~T x cheaper), "
                         "enabling the cross-lead flicker consistency loss")
    ap.add_argument("--lambda-lead-curv", type=float, default=0.05,
                    help="cross-lead event-flicker curvature penalty |p(t+1)-2p(t)+p(t-1)| on "
                         "soft-exceedance probs (joint-leads only); targets flickering FPs")
    ap.add_argument("--lambda-teacher-tend", type=float, default=0.0,
                    help="physical TENDENCY distillation (joint-leads): match dpred/dlead to the "
                         "CMAQr teacher tendency (level-offset-invariant dynamics injection)")
    ap.add_argument("--lambda-obs-tend", type=float, default=0.0,
                    help="OBS tendency (joint-leads): match predicted adjacent-lead change to the "
                         "observed change at stations valid at both leads")
    ap.add_argument("--lambda-lead-curv-log", type=float, default=0.0,
                    help="dense cross-lead smoothness |2nd diff| on the log field (joint-leads)")
    ap.add_argument("--flow-lead-cap", type=int, default=0,
                    help="zero the flow-prompt channels beyond this lead step (trust horizon; 0=off)")
    ap.add_argument("--pevent-bias", action="store_true",
                    help="learned position-map + per-lead bias on event logits (differentiable "
                         "region/lead calibration inside training)")
    ap.add_argument("--event-bce-region-weight", action="store_true",
                    help="weight the event-head BCE by the KR/MAM event_extra (calibrate the "
                         "decision head hardest where the frontier underfires)")
    ap.add_argument("--far-prob-kr-relax", type=float, default=0.0,
                    help="reduce far-prob FP pressure by this fraction on KR-or-MAM cells")
    ap.add_argument("--lambda-far-prob", type=float, default=0.0,
                    help="event-DECISION separation: FAR penalty on sigmoid(event_logits) at "
                         "non-event cells (PM field stays physical; the head absorbs FAR pressure)")
    # physical-consistency menu v2 (joint-leads)
    ap.add_argument("--lambda-transport-cone", type=float, default=0.0,
                    help="one-sided transport-cone guard: pred(l+1) must not exceed the neighborhood "
                         "max of pred(l) + margin (bounded wind speed + bounded production)")
    ap.add_argument("--cone-kernel", type=int, default=21,
                    help="cone neighborhood (cells) per 6h step; 21 ~ 2.6deg ~ 500km/6h")
    ap.add_argument("--cone-margin", type=float, default=0.4,
                    help="allowed local log-space production per step inside the cone guard")
    ap.add_argument("--lambda-mass-tend", type=float, default=0.0,
                    help="domain-mean mass tendency must match the CMAQr teacher (budget closure)")
    ap.add_argument("--lambda-spread-tend", type=float, default=0.0,
                    help="per-lead spatial std of log-field must match the teacher (anti-blur / "
                         "anti spread-collapse)")
    ap.add_argument("--lambda-init-consistency", type=float, default=0.0,
                    help="cross-ISSUE consistency: forecast from init must match the stop-grad "
                         "forecast from init+6h at the same valid times (anti-jumpiness; "
                         "requires --paired-inits)")
    ap.add_argument("--paired-inits", action="store_true",
                    help="joint dataset also returns inputs for init+step (x2/pm0_log2/pair_valid) "
                         "to train cross-issue consistency")
    ap.add_argument("--lambda-coarse-obs", type=float, default=0.0,
                    help="weight on OBS-supervised coarse fraction loss (coarse_obs = PM10_obs-PM2.5_obs)")
    # Fine-Coarse v2 bias-anchor / evidence-FAR (target the observed negative PM10-bias drift)
    ap.add_argument("--lambda-coarse-bias", type=float, default=0.0,
                    help="|signed weighted-mean(coarse_pred - coarse_obs)| anchor (stops coarse under-fire)")
    ap.add_argument("--lambda-coarse-frac", type=float, default=0.0,
                    help="coarse-FRACTION Huber match coarse/(PM10+1) vs OBS (scale-free dust vs fine-haze)")
    ap.add_argument("--lambda-pm10-underbias", type=float, default=0.0,
                    help="asymmetric guard: penalize mean PM10 bias below -margin (ReLU(-bias-margin)^2)")
    ap.add_argument("--pm10-underbias-margin", type=float, default=1.5,
                    help="allowed PM10 mean under-bias (ug/m3) before the underbias guard activates")
    ap.add_argument("--evidence-weighted-far", action="store_true",
                    help="relax the PM10 FAR penalty (up to -50 pct) where init coarse-fraction indicates "
                         "dust AND it is a KR/MAM context (keeps dust recall; full penalty in clean regimes)")
    ap.add_argument("--global-mixer", choices=["none", "attn", "afno", "station"], default="none",
                    help="add a global mixer after the dilated stack: 'attn' = low-res Transformer "
                         "bottleneck (CNN+Transformer), 'afno' = Fourier operator, 'station' = grid "
                         "cross-attention to OBS-informed init tokens (learned assimilation). "
                         "Zero-init identity; adds context local convs lack")
    ap.add_argument("--lambda-action-entropy", type=float, default=0.0,
                    help="entropy bonus on action mixture (anti-collapse; tends to uniform)")
    ap.add_argument("--lambda-action-prior", type=float, default=0.0,
                    help="KL(mean action usage || KEEP-favored prior) — anti-collapse without uniformity")
    ap.add_argument("--lambda-regime", type=float, default=0.0,
                    help="physical regime guard: penalize AMPLIFY outside the CMAQ dust regime")
    ap.add_argument("--use-afno", action="store_true",
                    help="add a Fourier (AFNO-lite) long-range transport mixer (ConvNeXt-FPN only)")
    ap.add_argument("--speciated", action="store_true",
                    help="speciated recomposition: predict 12 CMAQ-species residuals, sum to total PM")
    ap.add_argument("--causal-student", action="store_true",
                    help="CAUSAL: base+input = CMAQ at INIT (leak-safe); NO future CMAQ input. "
                         "Deployable operational model (future CMAQ used only as teacher, see --lambda-teacher).")
    ap.add_argument("--lambda-teacher", type=float, default=0.0,
                    help="CMAQr teacher distillation weight: pull dense pred toward future-CMAQ (training only)")
    ap.add_argument("--fused-init", action="store_true",
                    help="causal base = OBS-over-CMAQ fused init state (OBS at t0 where available, else CMAQ at t0)")
    ap.add_argument("--lambda-action-distill", type=float, default=0.0,
                    help="reanalysis-supervised action loss: CE(student action || CMAQr-implied action)")
    ap.add_argument("--rollout", action="store_true",
                    help="ABLATION: train single-step (+6h) and evaluate by autoregressive rollout "
                         "(vs direct lead-conditioned). Forces basic persistence config.")
    ap.add_argument("--ar-train-steps", type=int, default=0,
                    help="AR-TRAINING ablation (FAKER-Air SFT style): roll the model this many "
                         "+step_hours steps feeding its own prediction back as the state, loss at "
                         "every step (uniform weights), full backprop through the chain. Exogenous "
                         "channels (CMAQ init/species/gas/flow) stay frozen at t0; obs-history "
                         "frames newer than t0 are replaced by predictions. 0=off. "
                         "Do NOT combine with --init-phase-jitter (chains must align).")
    ap.add_argument("--init-from", default="",
                    help="checkpoint to initialize weights from (fine-tune), e.g. the direct best")
    # ensemble->single distillation fine-tune (ceiling lever): frozen teacher ensemble
    # provides a dense mean_std pred_log field; student matches it with a huber term.
    ap.add_argument("--ens-distill-ckpts", default="",
                    help="comma list of teacher ckpts; enables ensemble distillation")
    ap.add_argument("--ens-distill-alpha", default="0.25,0.75",
                    help="per-pollutant std coefficient of the teacher mean_std field")
    ap.add_argument("--lambda-ens-distill", type=float, default=1.0)
    ap.add_argument("--distill-orig-weight", type=float, default=0.5,
                    help="scale on the original loss during distillation")
    # optimization
    ap.add_argument("--epochs", type=int, default=6,
                    help="default 6: measured on this line, val composite peaks at epoch 2-3 and "
                         "then decays monotonically while huber keeps falling -- the prediction "
                         "distribution contracts toward the conditional mean, recall collapses "
                         "(EA10 POD 71.6->61.9) and AP drops too (KR10 36.6->30.2), so the late "
                         "epochs are unrecoverable, not merely mis-thresholded")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--early-stop-patience", type=int, default=2,
                    help="stop when the composite has not improved for N consecutive epochs "
                         "(0=off). best_composite.pth is already the shipped ckpt, so this only "
                         "saves the wasted tail")
    ap.add_argument("--early-stop-min-delta", type=float, default=0.0,
                    help="improvement smaller than this does not reset the patience counter")
    ap.add_argument("--event-ramp-epoch", type=int, default=-1,
                    help="-1=off. From this epoch on, scale --lambda-event and --lambda-soft-f1 "
                         "by --event-ramp-factor (linearly over the remaining epochs). Counters "
                         "the huber-driven contraction toward the conditional mean that kills "
                         "recall in the late epochs")
    ap.add_argument("--event-ramp-factor", type=float, default=2.0,
                    help="final multiplier on lambda_event / lambda_soft_f1 at the last epoch")
    ap.add_argument("--lr-schedule", choices=["cosine", "constant"], default="cosine",
                    help="what happens AFTER warmup. cosine (default) anneals to 2%% of peak. "
                         "constant holds the peak LR for the rest of training. Motivation: the "
                         "val composite peaks at exactly the epoch the warmup ends (LR max) and "
                         "decays monotonically as cosine pulls LR down, while RMSE/R2 stay flat "
                         "and only recall collapses -- consistent with the model settling into "
                         "the huber optimum (the conditional mean), which is F1-poor. Holding LR "
                         "keeps the optimiser off that optimum. NB this is a hypothesis from a "
                         "correlation, not an established cause")
    ap.add_argument("--warmup-epochs", type=int, default=0,
                    help="0=plain cosine (current). >0 = linear warmup for N epochs then cosine anneal")
    ap.add_argument("--warmup-start-factor", type=float, default=0.1,
                    help="LR at step 0 as a fraction of peak --lr during warmup")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--max-train-samples", type=int, default=0, help="0=all; else random subset/epoch")
    # loss
    ap.add_argument("--huber-delta", type=float, default=1.0)
    ap.add_argument("--pm25-weight", type=float, default=1.0)
    ap.add_argument("--pm10-weight", type=float, default=1.0)
    ap.add_argument("--event-weight", type=float, default=4.0)
    ap.add_argument("--event-focal-gamma", type=float, default=0.0,
                    help="FOCAL event weighting: scale the event boost by per-cell difficulty "
                         "(huber error)^gamma so only HARD under-predicted event cells (KR/CNC dust) "
                         "get extra weight, protecting EA precision on easy events. 0=off (flat). "
                         "Pushes the KR/CNC-vs-EA frontier OUT instead of trading along it.")
    ap.add_argument("--cvar-q", type=float, default=1.0,
                    help="region-AGNOSTIC hard-sample emphasis: keep only the worst q-fraction of "
                         "per-(issue,lead) samples in the huber loss (CVaR). 1.0=off (bit-identical). "
                         "e.g. 0.5 focuses gradient on the hardest half of samples, NO geographic label.")
    ap.add_argument("--korea-event-weight", type=float, default=1.0,
                    help="extra multiplier on event weight for Korea cells (dust-recovery focus)")
    ap.add_argument("--mam-event-weight", type=float, default=1.0,
                    help="extra multiplier on event weight for MAM (Mar-May dust season)")
    ap.add_argument("--fuse-gas", action="store_true",
                    help="replace the CMAQ CO/NO2/O3/SO2 input channels by the station "
                         "observation where one exists at t0 (+4 mask channels). Same idea "
                         "as --fused-init, which does this for PM. Requires --init-gas.")
    ap.add_argument("--fuse-history", action="store_true",
                    help="fill the OBS history gaps with CMAQ at the SAME hour instead of "
                         "the climatological mean. 97.7%% of cells carry no station, so every "
                         "history frame is otherwise a flat constant almost everywhere.")
    ap.add_argument("--kr-ramp-epoch", type=int, default=-1,
                    help="if >=0, ramp the Korea cell multiplier from korea-event-weight at this "
                         "epoch to --kr-ramp-factor (linearly over the remaining epochs). "
                         "KR-targeted counterpart of --event-ramp-epoch (which is global).")
    ap.add_argument("--kr-ramp-factor", type=float, default=2.5,
                    help="final Korea cell multiplier reached at the last epoch")
    ap.add_argument("--lambda-event", type=float, default=0.10)
    ap.add_argument("--lambda-cons", type=float, default=0.01)
    ap.add_argument("--lambda-grad", type=float, default=0.0)
    ap.add_argument("--lambda-far", type=float, default=0.0,
                    help="FAR-aware penalty: predicting >threshold where OBS is non-event")
    ap.add_argument("--far-temp", type=float, default=5.0)
    ap.add_argument("--lambda-soft-f1", type=float, default=0.0,
                    help="differentiable Soft-F1/Tversky event loss (align objective with F1 metric)")
    ap.add_argument("--tversky-alpha", type=float, default=0.5, help="Tversky FP weight (0.5=Dice/F1)")
    ap.add_argument("--tversky-beta", type=float, default=0.5, help="Tversky FN weight (>alpha favors recall)")
    ap.add_argument("--softf1-temp", type=float, default=3.0, help="soft-exceedance temperature (ug/m3)")
    ap.add_argument("--lambda-resid-mag", type=float, default=0.0,
                    help="L1 on the correction residual (keep it small)")
    ap.add_argument("--lambda-resid-smooth", type=float, default=0.0,
                    help="TV on the residual only (no speckle; preserves CMAQ structure)")
    # augmentation
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--noise-sigma", type=float, default=0.02)
    ap.add_argument("--hist-drop-p", type=float, default=0.05)
    ap.add_argument("--chan-drop-p", type=float, default=0.05)
    # viz / val
    ap.add_argument("--vis-dates-per-month", type=int, default=2)
    ap.add_argument("--val-batch-size", type=int, default=48)
    ap.add_argument("--val-max-batches", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20260702)
    return ap.parse_args()


def main():
    args = build_args()
    # Fail loud BEFORE the slow dataset build.
    if args.unc_mdn and args.mdn_decision == "margin" and args.lambda_nll <= 0:
        # fc54 forensics: an NLL-free distribution is exactly the measured failure mode
        # (calibrated-flat sigma, margin useless).
        raise SystemExit("--unc-mdn --mdn-decision margin requires --lambda-nll > 0 (source "
                         "line used 0.3): without the mixture NLL, sqrt(pi(1-pi))*delta is a "
                         "free bias, not a between-mode std.")
    if args.unc_mdn and args.lambda_nll <= 0 and args.lambda_brier <= 0:
        raise SystemExit("--unc-mdn trains nothing: set --lambda-nll and/or --lambda-brier.")
    if args.lambda_brier > 0 and not args.unc_mdn:
        raise SystemExit("--lambda-brier needs --unc-mdn (Brier scores the mixture p_exceed).")
    if args.transfer_uncertainty:
        if not args.action_feedback:
            raise SystemExit("--transfer-uncertainty needs --action-feedback (the wrapper that "
                             "produces the no-grad draft and fills the uncfb_* channels).")
        if not args.flow_prompt:
            raise SystemExit("--transfer-uncertainty needs --flow-prompt (uncertainty is "
                             "transported by the pollutant-specific flow channels).")
        if args.uncertainty_feedback_mode != "proxy3" and not args.unc_mdn:
            raise SystemExit(f"--uncertainty-feedback-mode {args.uncertainty_feedback_mode} "
                             "needs --unc-mdn (it reads mdn_stats). Use proxy3 for the "
                             "MDN-free variant.")
    if args.uncertainty_control != "none" and not args.transfer_uncertainty:
        raise SystemExit("--uncertainty-control is an ablation of --transfer-uncertainty.")
    # ---- optional DDP (launch with `torchrun --standalone --nproc_per_node=N ...`) ----
    # --batch-size / --max-train-samples keep their GLOBAL meaning: they are divided
    # across ranks here, so `torchrun -nproc 4` with --batch-size 12 optimizes the SAME
    # global batch (12) and the SAME steps/epoch as the single-GPU run — the bs12 recipe
    # (small-batch gradient noise, LR held) is preserved; DDP only shards the compute.
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    ddp_rank = int(os.environ.get("RANK", "0"))
    ddp_world = int(os.environ.get("WORLD_SIZE", "1"))
    ddp_local = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = ddp_rank == 0
    ddp_cpu_pg = None
    if ddp:
        import torch.distributed as dist
        from datetime import timedelta as _td
        torch.cuda.set_device(ddp_local)             # BEFORE init: binds the NCCL comm to
        dist.init_process_group(                     # the right GPU (a barrier issued on a
            "nccl", device_id=torch.device(f"cuda:{ddp_local}"))  # guessed device can hang)
        # Epoch-boundary sync runs on a GLOO (CPU) side group: rank0's full-year
        # validation takes far longer than the NCCL watchdog's 10-min budget, and a
        # barrier idling on the NCCL PG gets the whole job killed (seen at e0->e1).
        # gloo has no watchdog; training collectives keep NCCL's fast failure.
        ddp_cpu_pg = dist.new_group(backend="gloo", timeout=_td(hours=12))
        args.device = f"cuda:{ddp_local}"
        if args.batch_size % ddp_world or (args.max_train_samples or 0) % ddp_world:
            raise SystemExit(f"--batch-size {args.batch_size} and --max-train-samples "
                             f"{args.max_train_samples} must be divisible by WORLD_SIZE={ddp_world}")
        args.batch_size //= ddp_world
        if args.max_train_samples:
            args.max_train_samples //= ddp_world
        if args.ar_train_steps > 0:
            raise SystemExit("DDP is not supported with --ar-train-steps")
        if not is_main:
            import builtins
            builtins.print = lambda *a, **k: None          # rank0 owns all logging
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    target_vars = tuple(args.pollutants.split(","))
    if args.speciated:
        args.model = "cmaq_speciated"   # speciated recomposition uses the speciated backbone
    ckpt_dir = REPO / "runs" / "checkpoints" / args.exp_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # --- normalization stats (train-only, log1p space) --------------------
    if ddp:
        import torch.distributed as dist
        if is_main:                                        # rank0 computes + caches ...
            load_or_compute_norm_stats(
                str(ckpt_dir / "norm_stats.json"), args.obs_root, args.train_start, args.train_end)
        dist.barrier(group=ddp_cpu_pg)                     # ... everyone else loads the cache
    norm_stats = load_or_compute_norm_stats(
        str(ckpt_dir / "norm_stats.json"), args.obs_root, args.train_start, args.train_end)
    print(f"[norm] {json.dumps({k: round(v, 4) for k, v in norm_stats.items() if isinstance(v, float)})}")

    # --- datasets ---------------------------------------------------------
    history_offsets = ([int(x) for x in args.history_hours.split(",")]
                       if args.history_hours else None)
    common = dict(obs_root=args.obs_root, cmaq_root=args.cmaq_root, norm_stats=norm_stats,
                  step_hours=args.step_hours, max_lead_steps=args.max_lead_steps,
                  target_vars=target_vars, use_cmaq=args.use_cmaq, residual_base=args.residual_base,
                  use_cmaq_components=args.use_cmaq_components, speciated=args.speciated,
                  causal_student=args.causal_student, fused_init=args.fused_init,
                  init_species=args.init_species, init_species_subset=args.init_species_subset,
                  cmaq_history=args.cmaq_history,
                  init_gas=args.init_gas, init_met=args.init_met,
                  obs_gas=args.obs_gas,
                  fuse_gas=args.fuse_gas, fuse_history=args.fuse_history,
                  chem_prompt=args.chem_prompt, unc_input=args.unc_input,
                  unc_station_hist=args.unc_station_hist,
                  flow_prompt=args.flow_prompt, flow_lead_cap=args.flow_lead_cap,
                  flow_adv_gate=args.flow_adv_gate,
                  flow_adv_gate_floor=args.flow_adv_gate_floor,
                  self_prompt=args.self_prompt, self_prompt_mode=args.self_prompt_mode,
                  action_feedback_ch=(10 if args.action_feedback_mode == "world"
                                      else (14 if args.action_statefix else 12) if args.action_feedback_mode == "randunc2"
                                      else (13 if args.action_statefix else 11) if args.action_feedback_mode == "randunc"
                                      else 0 if args.action_feedback_mode == "uncnone"
                                      else 4 if args.action_feedback_mode == "unconly"
                                      else 8 if args.action_feedback_mode in ("certgate", "zerofb", "shufact", "noisefb")
                                      else 2 if args.action_feedback_mode == "fieldfb"
                                      else (10 if args.action_statefix else 8) if args.action_feedback_mode == "rand"
                                      else 8 if args.action_feedback_mode in ("mid", "gap")
                                      else 6 if args.action_feedback_mode == "randpure"
                                      else 6 if args.action_feedback_mode in ("flow", "decision", "chain")
                                      else (6 if args.action_levels in ("v2", "v3") else 4)
                                      + len(args.pollutants.split(",")))
                  if args.action_feedback else 0,
                  uncertainty_feedback=args.transfer_uncertainty,
                  uncertainty_feedback_mode=args.uncertainty_feedback_mode,
                  joint_leads=args.joint_leads,
                  paired_inits=args.paired_inits,
                  history_offsets=history_offsets, trend_features=args.trend_features,
                  init_phase_jitter=args.init_phase_jitter,
                  init_phase_jitter_p=args.init_phase_jitter_p)
    base_label = "cmaq" if args.residual_base == "cmaq" else "persist"
    if args.causal_student:
        base_label = "fusedinit" if args.fused_init else "cmaqinit"   # causal deployable base
    if args.rollout:   # paradigm ablation -> force basic persistence config; train single-step
        common.update(use_cmaq=False, residual_base="persistence",
                      use_cmaq_components=False, trend_features=False)
        args.temporal_encoder = "none"
        base_label = "persist"
    t0 = time.time()
    train_common = dict(common)
    if args.train_init_stride:
        train_common["init_stride_hours"] = args.train_init_stride   # train pool only; val stays 6h
    if args.rollout:
        train_common["max_lead_steps"] = 1
    train_ds = DirectLeadDataset(start=args.train_start, end=args.train_end, train=True,
                                 augment=args.augment, noise_sigma=args.noise_sigma,
                                 hist_drop_p=args.hist_drop_p, chan_drop_p=args.chan_drop_p,
                                 cmaq_perturb=args.cmaq_perturb, **train_common)
    val_ds = DirectLeadDataset(start=args.val_start, end=args.val_end, train=False, augment=False, **common)
    # joint mode: visualization iterates per-(init,lead) samples -> use a per-lead shadow
    # dataset for viz (predictions still come from the joint model via predict_fn).
    viz_ds = val_ds
    if args.joint_leads:
        viz_common = dict(common); viz_common["joint_leads"] = False
        viz_ds = DirectLeadDataset(start=args.val_start, end=args.val_end,
                                   train=False, augment=False, **viz_common)
    print(f"[data] train={len(train_ds)} val={len(val_ds)} samples | channels={train_ds.num_channels} "
          f"| hist={train_ds.history_offsets} | built in {time.time()-t0:.1f}s")
    print(f"[data] channels: {train_ds.channel_names()}")

    quantile_levels = tuple(sorted(float(q) for q in args.quantile_levels.split(","))) \
        if args.quantile_head else ()
    cin = train_ds.num_channels
    # flow ControlNet: resolve the side-branch channel indices by NAME (u/v per pollutant)
    _cond_idx = None
    if args.cond_branch != "none":
        _cn = train_ds.channel_names()
        _cond_idx = [_cn.index(f"flow_{c}_{v}") for v in target_vars for c in ("u", "v")]
        print(f"[model] cond ctrl idx={_cond_idx} "
              f"({[_cn[i] for i in _cond_idx]}) inject={args.cond_inject} "
              f"lead_gate={args.cond_lead_gate} head_split={args.cond_head_split} "
              f"xattn={args.cond_xattn}")

    # E1/E3 station-evidence channels: obs presence at t0 (gate ch MUST be first),
    # then density/reliability context for the kappa conditioning.
    _station_idx = None
    if args.margin_station_gate or args.margin_station_kappa:
        _cn = train_ds.channel_names()
        _want = [f"obs0h_{v}_mask" for v in target_vars] + ["source_mask", "distance_n"] \
                + [f"{v}_valid_frac" for v in target_vars]
        if args.unc_station_hist:
            _want += [f"stunc_bias_{v}" for v in target_vars] + [f"stunc_std_{v}" for v in target_vars]
        _station_idx = [_cn.index(c) for c in _want if c in _cn]
        print(f"[model] station-evidence idx={_station_idx} ({[_cn[i] for i in _station_idx]}) "
              f"gate={args.margin_station_gate} kappa={args.margin_station_kappa}")

    _chem_idx = None
    if args.chem_gate:
        _cn = train_ds.channel_names()
        # CMAQ speciation (SO4/NH4/NO3/ORG/EC/MISC x PM2.5,PM10) + gas/aerosol totals.
        _chem_idx = [i for i, c in enumerate(_cn)
                     if (c.startswith("cmaq_") and c.endswith("_init_log")
                         and not c.startswith(("cmaq_pm2p5", "cmaq_pm10")))
                     or c in ("init_tcco", "init_tcno", "init_tcno2",
                              "init_gtco3", "init_tcso2", "init_pm1")]
        if not _chem_idx:
            raise SystemExit("--chem-gate needs chemistry channels: pass --init-gas "
                             "(and/or a speciated init); none found in the input stack")
        print(f"[model] chem router idx={_chem_idx} ({[_cn[i] for i in _chem_idx]}) "
              f"route_only={args.chem_route} width={args.chem_gate_width}")

    _dust_thr = (float(args.dust_thr) if args.dust_thr is not None
                 else DUST_COARSE_FRAC_THR)
    if args.dust_thr is not None:
        print(f"[model] dust gate threshold={_dust_thr} (default {DUST_COARSE_FRAC_THR}); "
              f"applies to the AMPLIFY gate AND the regime loss")

    _fbinj = None
    if args.feedback_inject == "deep" and args.action_feedback:
        _cnn = train_ds.channel_names()
        _fbinj = [i for i, n in enumerate(_cnn) if n.startswith(("actfb_", "uncfb_"))]
        print(f"[model] deep feedback injection: {len(_fbinj)} ch at stem+mid")
    model = build_model(args.model, cin, num_pollutants=len(target_vars), width=args.width,
                        feedback_inject=args.feedback_inject, fbinj_idx=_fbinj,
                        drop=args.dropout, max_lead_steps=args.max_lead_steps, n_blocks=args.blocks,
                        event_head=not args.no_event_head, bounded_residual=args.bounded_residual,
                        residual_scale_init=args.residual_scale_init,
                        temporal_encoder=args.temporal_encoder, hist_layout=train_ds.hist_layout,
                        action_head=args.action_head, action_scale_init=args.action_scale_init,
                        action_gated=args.gated_action,
                        action_pollutant_specific=args.action_pollutant_specific,
                        physchem_repa=args.physchem_repa,
                        global_mixer=args.global_mixer, object_action=args.object_action,
                        fine_coarse_head=args.fine_coarse_head,
                        fine_coarse_interact=args.fine_coarse_interact,
                        event_bias=args.pevent_bias,
                        event_dual=args.pevent_dual,
                        action_levels=args.action_levels,
                        world_state=(args.action_feedback_mode == "world"),
                        action_moe=args.action_moe,
                        film_extra_dim=(6 if args.film_decision else 0),
                        cond_branch=args.cond_branch,
                        cond_idx=(_cond_idx if args.cond_branch != "none" else None),
                        cond_inject=args.cond_inject,
                        cond_lead_gate=args.cond_lead_gate,
                        cond_head_split=args.cond_head_split,
                        cond_xattn=args.cond_xattn,
                        margin_station_gate=args.margin_station_gate,
                        margin_station_kappa=args.margin_station_kappa,
                        station_idx=_station_idx,
                        chem_gate=args.chem_gate, chem_idx=_chem_idx,
                        chem_route=args.chem_route, chem_gate_width=args.chem_gate_width,
                        dust_thr=_dust_thr,
                        use_afno=args.use_afno, quantile_head=args.quantile_head,
                        quantile_levels=quantile_levels,
                        coarse_additive=args.coarse_additive,
                        coarse_gate_kernel=args.coarse_gate_kernel,
                        joint_decode=args.joint_leads,
                        unc_mdn=args.unc_mdn, det_two_state=args.det_two_state, mdn_pi_init=args.mdn_pi_init,
                        mdn_delta_init=args.mdn_delta_init,
                        mdn_kappa_init=args.mdn_kappa_init,
                        mdn_margin_free=args.mdn_margin_free,
                        mdn_faithful=args.mdn_faithful,
                        mdn_mean_preserving=args.mdn_mean_preserving,
                        mdn_decision=args.mdn_decision,
                        thresholds=[PM_THRESHOLDS[v] for v in target_vars]).to(device)
    _fb = _ufb = _fuv = None
    if args.action_feedback:
        from models.model import ActionFeedbackWrapper
        _names = train_ds.channel_names()
        _fb = [i for i, n in enumerate(_names) if n.startswith("actfb_")]
        _fuv = ([_names.index(f"flow_{c}_{v}") for v in target_vars for c in ("u", "v")]
                if args.flow_prompt else None)
        _ufb = [i for i, n in enumerate(_names) if n.startswith("uncfb_")]
        if args.action_statefix and args.action_feedback_mode not in ("rand", "randunc", "randunc2"):
            raise SystemExit(f"--action-statefix requires mode in (rand, randunc, randunc2), "
                             f"got {args.action_feedback_mode}")
        model = ActionFeedbackWrapper(model, _fb, mode=args.action_feedback_mode,
                                      statefix=args.action_statefix,
                                      trust_gate=args.trust_gate,
                                      trust_gate_uncertainty=not args.no_gate_uncertainty,
                                      feedback_dropout=args.feedback_dropout,
                                      feedback_content=args.feedback_content,
                                      msg_width=args.width,
                                      flow_uv_idx=_fuv,
                                      film_stats=args.film_decision,
                                      unc_err_idx=([_names.index(f"unc_err_{v}") for v in target_vars]
                                                   if (args.unc_adv and args.unc_input) else None),
                                      unc_fb_idx=_ufb,
                                      unc_mode=args.uncertainty_feedback_mode,
                                      unc_control=args.uncertainty_control).to(device)
        # R0 decomposition arm: relay the state WITHOUT spatial advection
        # (state stays at its draft location; content and one-hop topology kept)
        model.p_flow_mult = args.p_flow_mult
        model.u_flow_mult = args.u_flow_mult
        print(f"[model] ActionFeedbackWrapper[{args.action_feedback_mode}]: "
              # uncnone reserves no actfb_* channels, so _fb is empty and the
              # legacy _fb[0]..[-1] would IndexError before training starts.
              + (f"fb_idx={_fb[0]}..{_fb[-1]}" if _fb else "fb_idx=none")
              + (f" | uncfb[{args.uncertainty_feedback_mode}"
                 f"{'/' + args.uncertainty_control if args.uncertainty_control != 'none' else ''}]"
                 f"={_ufb[0]}..{_ufb[-1]}" if _ufb else ""))
    if args.self_prompt:
        from models.model import SelfPromptWrapper
        _names = train_ds.channel_names()
        _self_idx = [i for i, n in enumerate(_names) if n.startswith("self_")]
        _fuv = [_names.index(f"flow_{c}_{v}") for v in target_vars for c in ("u", "v")]
        model = SelfPromptWrapper(model, _self_idx, _fuv,
                                  [norm_stats["pm2p5_log_mean"], norm_stats["pm10_log_mean"]],
                                  [norm_stats["pm2p5_log_std"], norm_stats["pm10_log_std"]],
                                  mode=args.self_prompt_mode).to(device)
        print(f"[model] SelfPromptWrapper: self_idx={_self_idx} flow_uv_idx={_fuv} (2-pass draft+refine)")
    model.eval_event_frontier = args.lambda_far_prob > 0   # opt-in e30/e50/e70 frontier eval
    print(f"[model] {args.model} params={count_parameters(model):,} bounded={args.bounded_residual} "
          f"action={args.action_head} gated={args.gated_action} repa={args.physchem_repa} "
          f"gmix={args.global_mixer} finecoarse={args.fine_coarse_head} afno={args.use_afno} "
          f"tenc={args.temporal_encoder} width={args.width} blocks={args.blocks} "
          f"quantiles={quantile_levels or None} coarse_add={args.coarse_additive} "
          f"init_species={args.init_species} joint={args.joint_leads}")

    cfg = {"model": args.model, "cin": cin, "width": args.width, "n_blocks": args.blocks,
           "max_lead_steps": args.max_lead_steps, "target_vars": list(target_vars),
           "use_cmaq": bool(train_ds.use_cmaq), "residual_base": train_ds.residual_base,
           "use_cmaq_components": args.use_cmaq_components, "speciated": args.speciated,
           "causal_student": args.causal_student, "fused_init": args.fused_init, "lambda_teacher": args.lambda_teacher,
           "lambda_action_distill": args.lambda_action_distill,
           "lambda_action_consist": args.lambda_action_consist,
           "action_moe": args.action_moe, "film_decision": args.film_decision,
           "cond_branch": args.cond_branch, "cond_inject": args.cond_inject,
           "cond_lead_gate": args.cond_lead_gate, "cond_head_split": args.cond_head_split,
           "cond_xattn": args.cond_xattn,
           "dust_thr": _dust_thr,
           "chem_gate": args.chem_gate, "chem_idx": _chem_idx,
           "chem_route": args.chem_route, "chem_gate_width": args.chem_gate_width,
           "unc_input": args.unc_input, "unc_station_hist": args.unc_station_hist,
           "margin_station_gate": args.margin_station_gate,
           "margin_station_kappa": args.margin_station_kappa,
           "unc_adv": args.unc_adv,
           "feedback_content": args.feedback_content, "feedback_inject": args.feedback_inject,
           "fbinj_idx": _fbinj,
           "history_offsets": list(train_ds.history_offsets), "trend_features": args.trend_features,
           "bounded_residual": args.bounded_residual, "residual_scale_init": args.residual_scale_init,
           "temporal_encoder": args.temporal_encoder,
           "action_head": args.action_head, "action_scale_init": args.action_scale_init,
           "action_gated": args.gated_action, "action_pollutant_specific": args.action_pollutant_specific,
           "physchem_repa": args.physchem_repa,
           "global_mixer": args.global_mixer, "object_action": args.object_action,
           "fine_coarse_head": args.fine_coarse_head, "fine_coarse_interact": args.fine_coarse_interact,
           "lambda_coarse_obs": args.lambda_coarse_obs,
           "lambda_coarse_bias": args.lambda_coarse_bias, "lambda_coarse_frac": args.lambda_coarse_frac,
           "lambda_pm10_underbias": args.lambda_pm10_underbias,
           "pm10_underbias_margin": args.pm10_underbias_margin,
           "evidence_weighted_far": args.evidence_weighted_far,
           "coarse_additive": args.coarse_additive, "coarse_gate_kernel": args.coarse_gate_kernel,
           "quantile_head": args.quantile_head, "quantile_levels": list(quantile_levels),
           "unc_mdn": args.unc_mdn, "det_two_state": args.det_two_state, "proper_nll": args.proper_nll, "lambda_nll": args.lambda_nll,
           "mdn_pi_init": args.mdn_pi_init, "mdn_delta_init": args.mdn_delta_init,
           "mdn_kappa_init": args.mdn_kappa_init, "mdn_margin_free": args.mdn_margin_free,
           "mdn_faithful": args.mdn_faithful, "mdn_mean_preserving": args.mdn_mean_preserving,
           "mdn_decision": args.mdn_decision, "lambda_brier": args.lambda_brier,
           "lambda_nll_teacher": args.lambda_nll_teacher,
           "transfer_uncertainty": args.transfer_uncertainty,
           "uncertainty_feedback_mode": args.uncertainty_feedback_mode,
           "uncertainty_control": args.uncertainty_control,
           "p_flow_mult": args.p_flow_mult, "u_flow_mult": args.u_flow_mult,
           "action_feedback_idx": _fb, "uncertainty_feedback_idx": _ufb,
           "flow_uv_idx": _fuv,
           "lambda_pinball": args.lambda_pinball,
           "far_halo_weight": args.far_halo_weight, "far_halo_kernel": args.far_halo_kernel,
           "tversky_alpha2": args.tversky_alpha2, "tversky_beta2": args.tversky_beta2,
           "tversky_switch_epoch": args.tversky_switch_epoch,
           "init_species": args.init_species, "init_species_subset": args.init_species_subset,
           "init_gas": args.init_gas, "init_met": args.init_met,
           "obs_gas": args.obs_gas, "pevent_dual": args.pevent_dual,
           "chem_prompt": args.chem_prompt,
           "flow_prompt": args.flow_prompt,
           "self_prompt": args.self_prompt, "self_prompt_mode": args.self_prompt_mode,
           "lambda_unc_consist": args.lambda_unc_consist,
           "flow_adv_gate": args.flow_adv_gate,
           "flow_adv_gate_floor": args.flow_adv_gate_floor,
           "flow_lead_cap": args.flow_lead_cap, "pevent_bias": args.pevent_bias,
           "action_levels": args.action_levels, "action_feedback": args.action_feedback,
           "action_feedback_mode": args.action_feedback_mode,
           "joint_leads": args.joint_leads, "lambda_lead_curv": args.lambda_lead_curv,
           "lambda_teacher_tend": args.lambda_teacher_tend, "lambda_obs_tend": args.lambda_obs_tend,
           "lambda_lead_curv_log": args.lambda_lead_curv_log, "lambda_far_prob": args.lambda_far_prob,
           "event_bce_region_weight": args.event_bce_region_weight,
           "far_prob_kr_relax": args.far_prob_kr_relax,
           "lambda_transport_cone": args.lambda_transport_cone, "cone_kernel": args.cone_kernel,
           "cone_margin": args.cone_margin, "lambda_mass_tend": args.lambda_mass_tend,
           "lambda_spread_tend": args.lambda_spread_tend,
           "lambda_init_consistency": args.lambda_init_consistency, "paired_inits": args.paired_inits,
           "warmup_epochs": args.warmup_epochs, "lr_schedule": args.lr_schedule,
           "action_statefix": args.action_statefix, "trust_gate": args.trust_gate,
           "trust_gate_uncertainty": not args.no_gate_uncertainty,
           "feedback_dropout": args.feedback_dropout, "init_phase_jitter": args.init_phase_jitter,
           "init_phase_jitter_p": args.init_phase_jitter_p,
           "train_init_stride": args.train_init_stride, "composite_kr_weight": args.composite_kr_weight,
           "lambda_morph_repa": args.lambda_morph_repa, "lambda_chem_repa": args.lambda_chem_repa,
           "lambda_action_natural": args.lambda_action_natural, "repa_schedule": args.repa_schedule,
           "use_afno": args.use_afno, "rollout": args.rollout,
           "lambda_action_entropy": args.lambda_action_entropy, "lambda_regime": args.lambda_regime,
           "lambda_action_prior": args.lambda_action_prior,
           "event_head": not args.no_event_head,
           "event_weight": args.event_weight, "cvar_q": args.cvar_q, "event_focal_gamma": args.event_focal_gamma, "huber_delta": args.huber_delta,
           "korea_event_weight": args.korea_event_weight, "mam_event_weight": args.mam_event_weight,
           "pm25_weight": args.pm25_weight, "pm10_weight": args.pm10_weight,
           "epochs": args.epochs, "event_ramp_epoch": args.event_ramp_epoch,
           "event_ramp_factor": args.event_ramp_factor,
           "kr_ramp_epoch": args.kr_ramp_epoch, "kr_ramp_factor": args.kr_ramp_factor,
           "fuse_gas": args.fuse_gas, "fuse_history": args.fuse_history,
           "early_stop_patience": args.early_stop_patience,
           "lambda_event": args.lambda_event, "lambda_cons": args.lambda_cons,
           "lambda_grad": args.lambda_grad, "far_temp": args.far_temp,
           "lambda_far": args.lambda_far, "lambda_resid_mag": args.lambda_resid_mag,
           "lambda_resid_smooth": args.lambda_resid_smooth, "lambda_soft_f1": args.lambda_soft_f1,
           "tversky_alpha": args.tversky_alpha, "tversky_beta": args.tversky_beta,
           "softf1_temp": args.softf1_temp}

    if args.init_from:
        _ick = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(_ick["model"])
        print(f"[init-from] loaded weights: {args.init_from} (epoch {_ick.get('epoch')})")
    ar_ds = ar_ctx = None
    if args.ar_train_steps > 0:
        assert not args.init_phase_jitter, "--ar-train-steps requires jitter OFF (chain alignment)"
        ar_ds = ARChainDataset(train_ds, args.ar_train_steps)
        ar_ctx = build_ar_ctx(train_ds, norm_stats, cfg)
        print(f"[ar-train] J={args.ar_train_steps} chains={len(ar_ds)} "
              f"frozen_ch={len(ar_ctx['frozen'])}")
    # DDP wraps AFTER every wrapper: `net` is the training-forward handle, while `model`
    # stays the raw module for EMA / eval / checkpoints (clean state_dict keys). The
    # feedback wrapper's draft pass runs under no_grad, so only the refine pass
    # contributes gradients; find_unused_parameters covers conditionally-used heads.
    net = model
    if ddp:
        from torch.nn.parallel import DistributedDataParallel as _DDP
        net = _DDP(model, device_ids=[ddp_local], find_unused_parameters=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n_per_epoch = args.max_train_samples or len(train_ds)
    steps_per_epoch = max(1, n_per_epoch // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    if args.warmup_epochs > 0:
        # one-cycle-lite: linear warmup (start_factor*lr -> lr) over warmup_epochs,
        # then cosine anneal (lr -> 2% lr) over the remainder. Set a higher --lr to
        # realize the classic one-cycle (ramp above base, then anneal).
        warmup_steps = max(1, steps_per_epoch * args.warmup_epochs)
        warm = torch.optim.lr_scheduler.LinearLR(
            opt, start_factor=args.warmup_start_factor, end_factor=1.0, total_iters=warmup_steps)
        if args.lr_schedule == "constant":
            post = torch.optim.lr_scheduler.ConstantLR(
                opt, factor=1.0, total_iters=max(1, total_steps - warmup_steps))
            tail = f"then CONSTANT at {args.lr:.2e}"
        else:
            post = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, total_steps - warmup_steps), eta_min=args.lr * 0.02)
            tail = f"then cosine -> {args.lr*0.02:.2e}"
        sched = torch.optim.lr_scheduler.SequentialLR(opt, [warm, post], milestones=[warmup_steps])
        print(f"[lr] warmup {args.warmup_epochs}ep ({args.warmup_start_factor:g}x->1x) + {tail}"
              f"  (peak {args.lr:.2e}, {total_steps} steps)")
    else:
        sched = (torch.optim.lr_scheduler.ConstantLR(opt, factor=1.0, total_iters=total_steps)
                 if args.lr_schedule == "constant"
                 else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps,
                                                                 eta_min=args.lr * 0.02))
    ema = ModelEMA(model, args.ema_decay) if args.ema else None
    region_vocab = load_region_vocab(args.obs_root, val_ds.unique_inits[0] if val_ds.unique_inits else None)

    # experiment card
    (ckpt_dir / "experiment_card.md").write_text(
        f"# {args.exp_name}\n\nDirect lead-conditioned residual CNN.\n\n"
        f"- model: {args.model}  params: {count_parameters(model):,}  width: {args.width}\n"
        f"- channels ({cin}): {train_ds.channel_names()}\n"
        f"- train: {args.train_start}..{args.train_end} ({len(train_ds)} samples)\n"
        f"- val: full-year {args.val_start}..{args.val_end} ({len(val_ds)} samples), {args.max_lead_steps} leads x {args.step_hours}h\n"
        f"- event_weight={args.event_weight} lambda_event={args.lambda_event} lambda_cons={args.lambda_cons}\n"
        f"- use_cmaq={args.use_cmaq} (default OBS-only persistence-residual)\n"
        f"- baseline to beat: persistence + Aurora eaval120 (EA pm2p5 F1=60.64 / pm10 F1=54.66)\n")

    ens_teacher = None
    if args.ens_distill_ckpts:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "tools" / "eval"))
        from compare_vanilla_full import _build as _ens_build   # noqa: E402
        from ensemble_eval import EnsembleModel                 # noqa: E402
        tmodels = []
        for cp in args.ens_distill_ckpts.split(","):
            ckt = torch.load(cp.strip(), map_location="cpu", weights_only=False)
            tmodels.append(_ens_build(ckt, ckt["config"], train_ds, device))
        ens_teacher = EnsembleModel(tmodels, combine="mean_std",
                                    alpha=args.ens_distill_alpha).to(device).eval()
        for p in ens_teacher.parameters():
            p.requires_grad_(False)
        print(f"[distill] {len(tmodels)} teachers loaded (mean_std a={args.ens_distill_alpha})")

    hist_path = ckpt_dir / "val_metrics_history.csv"
    best = {f"{v}": -1.0 for v in target_vars}
    best_composite = -1e9   # operational selection: EA25 + 0.7*EA10 + 0.3*KR10 - bias/FAR guardrails
    best_kr_macro = -1.0    # REGIONAL selection: (KR_pm25_F1 + KR_pm10_F1)/2. The regional event
    #                         skill peaks early (~e1-2) then erodes while composite/EA keep rising,
    #                         so best_composite saves a KR-worse epoch. This saves the KR-macro peak.
    stale_epochs = 0        # epochs since the composite last improved (early stop)
    autocast = (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)) if device.type == "cuda" \
        else (lambda: torch.autocast(device_type="cpu", enabled=False))

    stop_t = torch.zeros(1)                  # CPU tensor: synced over the gloo group
    for epoch in range(args.epochs):
        if ddp:
            import torch.distributed as dist
            dist.barrier(group=ddp_cpu_pg)    # params identical again after rank0's EMA-swap eval
            dist.broadcast(stop_t, src=0, group=ddp_cpu_pg)
            if stop_t.item() > 0:
                break
        model.train()
        if ar_ds is not None:
            loader = DataLoader(ar_ds, batch_size=args.batch_size, shuffle=True,
                                num_workers=args.num_workers, pin_memory=True, drop_last=True)
        elif args.max_train_samples and args.max_train_samples < len(train_ds):
            # DDP: per-rank generator so each rank draws a DISJOINT-in-expectation shard;
            # a shared RNG would make every rank sample the SAME indices (duplicated work).
            _gen = None
            if ddp:
                _gen = torch.Generator()
                _gen.manual_seed(args.seed * 100003 + epoch * 1009 + ddp_rank)
            sampler = RandomSampler(train_ds, replacement=False,
                                    num_samples=args.max_train_samples, generator=_gen)
            loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                                num_workers=args.num_workers, pin_memory=True, drop_last=True)
        else:
            loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                num_workers=args.num_workers, pin_memory=True, drop_last=True)
        comp_sum: Dict[str, float] = {}   # dynamic: aggregates EVERY loss component emitted
        loss_sum, nstep = 0.0, 0
        te = time.time()
        # PhysChem-REPA warmup-decay: strong representation shaping early, then hand off to
        # the OBS event/F1/FAR objective (avoids the known late-training surrogate plateau).
        if args.physchem_repa:
            de = max(3, args.repa_decay_epoch)
            if args.repa_schedule == "constant":       # v2: sustained alignment (no decay)
                repa_scale = 1.0
            elif args.repa_schedule == "twostage":     # v2: representation pretrain -> small floor
                repa_scale = 1.0 if epoch < de else 0.1
            else:                                       # decay (v1): linear 1.0 -> 0.1 over [2, de]
                repa_scale = 1.0 if epoch <= 2 else (0.1 if epoch >= de
                             else 1.0 + (0.1 - 1.0) * (epoch - 2) / (de - 2))
        else:
            repa_scale = 1.0
        for batch in loader:
            if ar_ds is not None:
                loss, comp = ar_train_step(model, batch, cfg, device, epoch, ar_ctx,
                                           autocast, args.ar_train_steps)
            else:
                x = batch["x"].to(device, non_blocking=True)
                pm0 = batch["pm0_log"].to(device, non_blocking=True)
                lead = batch["lead_step"].to(device, non_blocking=True)
                with autocast():
                    out = net(x, pm0, lead)
                    # cross-issue consistency: forward the init+6h inputs too (no grad — the
                    # later, better-informed issue is the stop-grad target for the earlier one)
                    if args.lambda_init_consistency > 0 and batch.get("x2") is not None:
                        with torch.no_grad():
                            out2 = model(batch["x2"].to(device, non_blocking=True),
                                         batch["pm0_log2"].to(device, non_blocking=True), lead)
                        out["pred_log_joint2"] = out2["pred_log_joint"]
                if args.joint_leads:
                    loss, comp = compute_joint_loss(out, batch, cfg, device, epoch=epoch)
                else:
                    loss, comp = compute_loss(out, batch, cfg, device, repa_scale=repa_scale, epoch=epoch)
                if ens_teacher is not None:
                    with torch.no_grad(), autocast():
                        t_log = ens_teacher(x, pm0, lead)["pred_log"].float()
                    d_loss = F.huber_loss(out["pred_log"].float(), t_log, delta=1.0)
                    comp["ensdist"] = float(d_loss.detach())
                    loss = args.distill_orig_weight * loss + args.lambda_ens_distill * d_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            if ema:
                ema.update(model)
            loss_sum += float(loss.detach())
            for k, cv in comp.items():
                comp_sum[k] = comp_sum.get(k, 0.0) + cv
            nstep += 1
            if nstep % 100 == 0:
                # The two TRANSPORT-consistency terms are surfaced because a mis-wired one is
                # silently a no-op: its guard is a chain of `out.get(...) is not None` checks,
                # so a missing key costs nothing at runtime and the arm trains as the control
                # while looking like a live experiment. Printing them makes "the term fired"
                # checkable at step 100 instead of at the first epoch summary.
                _ac = comp_sum.get("act_consist", 0.0) / nstep
                _uc = comp_sum.get("unc_consist", 0.0) / nstep
                print(f"  e{epoch} step {nstep} loss={loss_sum/nstep:.4f} "
                      f"(huber={comp_sum['huber']/nstep:.4f} ev={comp_sum['event']/nstep:.4f} "
                      f"far={comp_sum['far']/nstep:.4f} rmag={comp_sum['rmag']/nstep:.4f} "
                      f"aC={_ac:.4f} uC={_uc:.4f}) "
                      f"lr={sched.get_last_lr()[0]:.2e}", flush=True)
        train_loss = loss_sum / max(1, nstep)
        comp_avg = {k: comp_sum[k] / max(1, nstep) for k in comp_sum}

        if ddp and not is_main:
            continue      # validation / checkpoints / viz / logging are rank0's job;
                          # non-main ranks resync at the top-of-loop barrier.

        # --- full-year 2023 validation (EMA weights if enabled) -----------
        if ema:
            raw_state = copy.deepcopy(model.state_dict())
            model.load_state_dict(ema.shadow)
        eval_fn = rollout_evaluate if args.rollout else evaluate
        summary = eval_fn(model, val_ds, device, step_hours=args.step_hours, region_vocab=region_vocab,
                          out_dir=str(ckpt_dir), write=True, tag=f"_epoch{epoch:03d}",
                          batch_size=args.val_batch_size, num_workers=args.num_workers,
                          max_batches=args.val_max_batches)
        # checkpoint (the evaluated weights)
        save_obj = {"model": model.state_dict(), "config": cfg, "norm_stats": norm_stats,
                    "channel_names": train_ds.channel_names(), "epoch": epoch, "val_summary": summary["model"]}
        torch.save(save_obj, ckpt_dir / "last.pth")
        if args.ar_train_steps > 0:      # AR ablation: keep every epoch for offline AR eval
            torch.save(save_obj, ckpt_dir / f"ar_epoch{epoch:03d}.pth")
        for v in target_vars:
            f1 = summary["model"]["eastasia"][v]["f1"]
            if f1 > best[v]:
                best[v] = f1
                tagn = "pm25" if v == "pm2p5" else ("pm10" if v == "pm10" else v)
                torch.save(save_obj, ckpt_dir / f"best_ea_{tagn}.pth")
        # OPERATIONAL composite selection: every run peaks at ~e4-6 then erodes (val F1 down
        # while train loss keeps falling), and the last epoch drifts negative-bias. Track a
        # composite that rewards EA25/EA10/KR10 but guards PM10 bias and FAR, so the reported
        # checkpoint is the operating point, not the (worse) final epoch.
        if "pm2p5" in target_vars and "pm10" in target_vars:
            ea25 = summary["model"]["eastasia"]["pm2p5"]["f1"]
            ea10 = summary["model"]["eastasia"]["pm10"]["f1"]
            kr10 = summary["model"]["korea"]["pm10"]["f1"]
            bias10 = summary["model"]["eastasia"]["pm10"]["bias"]
            far25 = summary["model"]["eastasia"]["pm2p5"]["far_ratio"]
            composite = (ea25 + 0.7 * ea10 + args.composite_kr_weight * kr10
                         - 0.2 * max(0.0, abs(bias10) - 2.0)
                         - 0.2 * max(0.0, far25 - 41.0))
            if composite > best_composite + args.early_stop_min_delta:
                best_composite = max(best_composite, composite)
                stale_epochs = 0
                torch.save({**save_obj, "composite": composite}, ckpt_dir / "best_composite.pth")
            else:
                best_composite = max(best_composite, composite)
                stale_epochs += 1
            # REGIONAL-best: save the (KR25+KR10)/2 peak (the hard-target metric that peaks early)
            if "korea" in summary["model"]:
                kr25_f1 = summary["model"]["korea"]["pm2p5"]["f1"]
                kr_macro = 0.5 * (kr25_f1 + summary["model"]["korea"]["pm10"]["f1"])
                if kr_macro > best_kr_macro:
                    best_kr_macro = kr_macro
                    torch.save({**save_obj, "kr_macro": kr_macro}, ckpt_dir / "best_kr_macro.pth")
                    print(f"  [kr-macro] {kr_macro:.2f} NEW BEST -> best_kr_macro.pth", flush=True)
            print(f"  [composite] {composite:.2f} (best {best_composite:.2f}"
                  + (f", stale {stale_epochs}/{args.early_stop_patience}"
                     if args.early_stop_patience > 0 else "") + ")", flush=True)
        if ema:
            model.load_state_dict(raw_state)

        # --- monthly spatial maps -----------------------------------------
        try:
            if ema:
                raw_state = copy.deepcopy(model.state_dict()); model.load_state_dict(ema.shadow)
            if args.rollout:
                pfn = (lambda it: rollout_predict_init(model, val_ds, it, device,
                                                       val_ds.max_lead_steps, amp=True))
            elif args.joint_leads:
                pfn = (lambda it: joint_predict_init(model, val_ds, it, device, amp=True))
            else:
                pfn = None
            vinfo = visualize_epoch(model, viz_ds, device, out_root=str(ckpt_dir / "viz"),
                                    epoch=epoch, dates_per_month=args.vis_dates_per_month,
                                    viz_style=args.viz_style, base_label=base_label, predict_fn=pfn)
            if ema:
                model.load_state_dict(raw_state)
        except Exception as e:
            vinfo = {"n_images": 0, "error": str(e)}
            print(f"  [viz] failed: {e}")

        # --- logging + history --------------------------------------------
        # EVERY loss component is written per epoch (dynamic columns; per-run header is
        # stable because the active flag set is constant within a run) -> if training
        # goes wrong, the responsible term is identifiable from this file alone.
        row = {"epoch": epoch, "train_loss": round(train_loss, 5)}
        for k in comp_avg:
            key = k if k.startswith("a_") else f"l_{k}"
            row[key] = round(comp_avg[k], 5)
        row.update({"lr": round(sched.get_last_lr()[0], 8), "viz_images": vinfo.get("n_images", 0)})
        for v in target_vars:
            ea = summary["model"]["eastasia"][v]; kr = summary["model"]["korea"][v]
            pe = summary["persistence"]["eastasia"][v]
            row.update({f"{v}_ea_f1": ea["f1"], f"{v}_ea_recall": ea["recall"],
                        f"{v}_ea_far": ea["far_ratio"], f"{v}_ea_fpr": ea["fpr"],
                        f"{v}_ea_acc": ea["accuracy"], f"{v}_ea_bias": ea["bias"],
                        f"{v}_kr_f1": kr["f1"], f"{v}_persEA_f1": pe["f1"]})
            # KR/DSC full skill columns (region x metric x PM in the CSV too; the
            # complete 15-metric dict is in val_summary_epochXXX.json regardless)
            row.update({f"{v}_kr_recall": kr["recall"], f"{v}_kr_far": kr["far_ratio"],
                        f"{v}_kr_ets": kr.get("ets"), f"{v}_kr_rmse": kr["rmse"]})
            dsc = summary["model"].get("dsc", {}).get(v)
            if dsc:
                row.update({f"{v}_dsc_f1": dsc["f1"], f"{v}_dsc_recall": dsc["recall"],
                            f"{v}_dsc_far": dsc["far_ratio"], f"{v}_dsc_ets": dsc.get("ets"),
                            f"{v}_dsc_rmse": dsc["rmse"]})
        # per-quantile decision frontiers (quantile-head runs): EA F1/FAR/recall + KR F1
        for qlab, entry in summary.get("model_q", {}).items():
            for v in target_vars:
                eq = entry["eastasia"].get(v)
                kq = entry["korea"].get(v)
                if eq:
                    row.update({f"{v}_ea_f1_{qlab}": eq["f1"], f"{v}_ea_far_{qlab}": eq["far_ratio"],
                                f"{v}_ea_recall_{qlab}": eq["recall"], f"{v}_ea_bias_{qlab}": eq["bias"]})
                if kq:
                    row[f"{v}_kr_f1_{qlab}"] = kq["f1"]
        write_header = not hist_path.exists()
        with open(hist_path, "a", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                wr.writeheader()
            wr.writerow(row)
        write_json_summary(ckpt_dir / f"val_summary_epoch{epoch:03d}.json", {"epoch": epoch, "train_loss": train_loss,
                          "loss_components": comp_avg, "metrics": summary["model"], "persistence": summary["persistence"],
                          "quantiles": summary.get("model_q", {})})

        msg = [f"[EPOCH {epoch}] loss={train_loss:.4f} (huber={comp_avg['huber']:.4f} "
               f"ev={comp_avg['event']:.4f} far={comp_avg['far']:.4f} rmag={comp_avg['rmag']:.4f}) "
               f"t={time.time()-te:.0f}s"]
        if args.action_head:
            msg.append(f"  actions: KEEP={comp_avg['a_keep']:.2f} SUPP={comp_avg['a_supp']:.2f} "
                       f"AMP={comp_avg['a_amp']:.2f} FINE={comp_avg['a_fine']:.2f} "
                       f"SUPP_S={comp_avg['a_supp_s']:.3f} AMP_S={comp_avg['a_amp_s']:.3f} "
                       f"ent={comp_avg['a_ent']:.2f} regime={comp_avg['regime']:.4f}")
        if args.physchem_repa:
            msg.append(f"  physchem-repa: morph={comp_avg['morph']:.4f} chem={comp_avg['chem']:.4f} "
                       f"anat={comp_avg['anat']:.4f} repa_scale={repa_scale:.2f}")
        if args.quantile_head:
            pins = " ".join(f"{k}={comp_avg[k]:.4f}" for k in sorted(comp_avg) if k.startswith("pinb"))
            msg.append(f"  quantile: {pins} qspread={comp_avg.get('qspread', 0.0):.4f}")
            for qlab, entry in summary.get("model_q", {}).items():
                parts = []
                for v in target_vars:
                    eq = entry["eastasia"].get(v)
                    if eq:
                        parts.append(f"{v} F1={eq['f1']:.2f} FAR={eq['far_ratio']:.2f} rec={eq['recall']:.2f}")
                msg.append(f"    [{qlab}] " + " | ".join(parts))
        if args.coarse_additive:
            msg.append(f"  coarse_add: mean={comp_avg.get('cadd', 0.0):.4f} ug")
        if args.tversky_switch_epoch >= 0:
            phase = "PRECISION(a2,b2)" if epoch >= args.tversky_switch_epoch else "recall(a,b)"
            msg.append(f"  tversky-phase: {phase} softf1={comp_avg.get('softf1', 0.0):.4f}")
        for v in target_vars:
            ea = summary["model"]["eastasia"][v]; kr = summary["model"]["korea"][v]
            pe = summary["persistence"]["eastasia"][v]
            _d = summary["model"].get("dsc", {}).get(v)
            msg.append(f"  EA {v}: F1={ea['f1']:.2f} rec={ea['recall']:.2f} FAR={ea['far_ratio']:.2f} "
                       f"FPR={ea['fpr']:.2f} Acc={ea['accuracy']:.2f} bias={ea['bias']:+.2f} "
                       f"| KR F1={kr['f1']:.2f}"
                       + (f" | DSC F1={_d['f1']:.2f}" if _d else "")
                       + f" | {base_label}EA F1={pe['f1']:.2f}")
        if args.event_ramp_epoch >= 0:
            _last = max(1, args.epochs - 1)
            _t = 1.0 if _last <= args.event_ramp_epoch else \
                min(1.0, max(0, epoch - args.event_ramp_epoch) / float(_last - args.event_ramp_epoch))
            _r = 1.0 + (args.event_ramp_factor - 1.0) * _t if epoch >= args.event_ramp_epoch else 1.0
            msg.append(f"  event-ramp: x{_r:.2f} (lambda_event={args.lambda_event * _r:.3f} "
                       f"lambda_soft_f1={args.lambda_soft_f1 * _r:.3f})")
        if args.kr_ramp_epoch >= 0:
            _last = max(1, args.epochs - 1)
            _kw = args.korea_event_weight
            if epoch >= args.kr_ramp_epoch:
                _t = 1.0 if _last <= args.kr_ramp_epoch else \
                    min(1.0, max(0, epoch - args.kr_ramp_epoch) / float(_last - args.kr_ramp_epoch))
                _kw = _kw + (args.kr_ramp_factor - _kw) * _t
            msg.append(f"  kr-ramp: korea_event_weight={_kw:.2f} (target {args.kr_ramp_factor:.2f})")
        print("\n".join(msg), flush=True)

        if args.early_stop_patience > 0 and stale_epochs >= args.early_stop_patience:
            print(f"[EARLY-STOP] composite has not improved for {stale_epochs} epochs "
                  f"(best {best_composite:.2f}); stopping at epoch {epoch}. "
                  f"best_composite.pth is unaffected.", flush=True)
            if ddp:
                stop_t.fill_(1.0)   # all ranks (incl. rank0) exit together at the loop-top broadcast
            else:
                break

    if ddp:
        import torch.distributed as dist
        dist.barrier(group=ddp_cpu_pg)
        dist.destroy_process_group()
    print(f"[DONE] best EA F1: " + ", ".join(f"{v}={best[v]:.2f}" for v in target_vars))


def write_json_summary(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
