"""Direct lead-conditioned dataset for the CNN forecasting experiment.

A single training sample is one (init_time, lead_step) pair:

    target_time = init_time + lead_step * step_hours          (e.g. +6..+120h)
    history     = OBS PM at {init-24, init-18, init-12, init-6, init} hours
    persistence = LOCF over the history frames (most recent valid obs per cell)
    target      = observed PM at target_time (masked to OBS-valid cells)

There is NO autoregressive rollout: every lead is predicted directly, conditioned
on a lead map / lead scalar. Inputs use ONLY times <= init (leak-safe). The model
predicts a residual in log1p(ug/m3) space on top of the persistence base.

Reuses the repo's canonical file/time/region helpers from
``aurora.aurora_camsgrid_dataloader_units`` so file layout, hour indexing,
the East-Asia box and the Korea region ids match the existing pipeline exactly.
All comments / variable names in English.
"""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from plume.gridio import (
    DEFAULT_EAST_ASIA_BOX,
    OBS_CHANNEL_INDEX,
    hour_index,
    lon_box_mask,
    obs_daily_paths,
    parse_datetime,
)

GRID_NAME = "NIER_27_01"
H, W = 117, 222
HISTORY_OFFSETS_H = (-24, -18, -12, -6, 0)   # oldest -> newest (0h = init)

# Transported-uncertainty feedback channels. SINGLE SOURCE OF TRUTH for both the
# placeholder count and the names -- channel_names() must mirror the assembly order
# exactly (a past bug), so both read this table. The order here is also the order
# models/action_uncertainty_feedback.py emits and transports.
UNCFB_CHANNELS = {
    "proxy3": ("uncfb_action_entropy", "uncfb_eventvar_pm2p5", "uncfb_eventvar_pm10"),
    "mdn5": ("uncfb_action_entropy", "uncfb_mixent_pm2p5", "uncfb_mixent_pm10",
             "uncfb_between_sigma_pm2p5", "uncfb_between_sigma_pm10"),
    "mdn7": ("uncfb_action_entropy", "uncfb_mixent_pm2p5", "uncfb_mixent_pm10",
             "uncfb_between_sigma_pm2p5", "uncfb_between_sigma_pm10",
             "uncfb_pexcvar_pm2p5", "uncfb_pexcvar_pm10"),
    # PREDICTIVE-STATE transfer (B0 probe): the draft's mixture state pi/delta/p_exc
    # per pollutant -- the selection signal the probes ranked above dispersion --
    # instead of the mdn5 dispersion summaries.
    "mdnstate6": ("uncfb_pi_pm2p5", "uncfb_pi_pm10",
                  "uncfb_delta_pm2p5", "uncfb_delta_pm10",
                  "uncfb_pexc_pm2p5", "uncfb_pexc_pm10"),
    # redundancy-trimmed predictive state: p_exc dropped (the action feedback already
    # carries the event head's p_event, which p_exc largely duplicates).
    "mdnstate4": ("uncfb_pi_pm2p5", "uncfb_pi_pm10",
                  "uncfb_delta_pm2p5", "uncfb_delta_pm10"),
}
PM_VARS = ("pm2p5", "pm10")
KOREA_REGION_IDS = tuple(range(1, 20))       # KR_* global ids 1..19


def _date8(ts: datetime) -> str:
    return f"{ts.year:04d}{ts.month:02d}{ts.day:02d}"


def yyyymmddhh(ts: datetime) -> int:
    return ts.year * 1000000 + ts.month * 10000 + ts.day * 100 + ts.hour


def parse_yyyymmddhh(v: int) -> datetime:
    v = int(v)
    return datetime(v // 1000000, (v // 10000) % 100, (v // 100) % 100, v % 100)


# ---------------------------------------------------------------------------
# Static grid (lat/lon + CMAQ source_mask / distance), loaded once.
# ---------------------------------------------------------------------------
def load_static_grid(obs_root: str, cmaq_root: Optional[str], ref_ts: datetime):
    """Return (lat[117], lon[222], source_mask[H,W], distance_km[H,W])."""
    p = obs_daily_paths(obs_root, ref_ts, GRID_NAME)
    d = np.load(p["npz"], allow_pickle=True)
    lat = np.asarray(d["lat"], dtype=np.float64)
    lon = np.asarray(d["lon"], dtype=np.float64)
    source_mask = np.zeros((H, W), dtype=np.float32)
    distance = np.zeros((H, W), dtype=np.float32)
    if cmaq_root:
        try:
            from plume.gridio import cmaq_daily_paths
            cp = cmaq_daily_paths(cmaq_root, ref_ts, GRID_NAME)
            cz = np.load(cp["npz"], allow_pickle=True)
            if "source_mask" in cz.files:
                source_mask = np.asarray(cz["source_mask"], dtype=np.float32).reshape(H, W)
            if "distance_to_cmaq_km" in cz.files:
                distance = np.asarray(cz["distance_to_cmaq_km"], dtype=np.float32).reshape(H, W)
        except Exception:
            pass
    return lat, lon, source_mask, distance


# ---------------------------------------------------------------------------
# Normalization statistics (train-only, log1p space). No leakage from val/test.
# ---------------------------------------------------------------------------
def compute_norm_stats(obs_root: str, start: str, end: str, *, n_days: int = 120,
                       n_samples: Optional[int] = None, seed: int = 20260702) -> Dict[str, float]:
    """Per-pollutant mean/std of log1p(PM) over the TRAIN range only.

    Samples whole DAYS and uses every valid PM cell across all 25 hourly slots
    of each sampled day (one decompress per file -> cheap and well-mixed).
    """
    if n_samples is not None:   # back-compat: treat as a day budget
        n_days = max(20, int(n_samples) // 25)
    t0 = parse_datetime(start)
    t1 = parse_datetime(end, end_of_day=True)
    total_days = max(1, int((t1 - t0).days) + 1)
    rng = np.random.default_rng(seed)
    acc = {v: [] for v in PM_VARS}
    tries, got = 0, 0
    while tries < n_days * 5 and got < n_days:
        tries += 1
        ts = t0 + timedelta(days=int(rng.integers(0, total_days)))
        pth = obs_daily_paths(obs_root, ts, GRID_NAME)
        if not Path(pth["npz"]).exists():
            continue
        try:
            z = np.load(pth["npz"], allow_pickle=True)
            vals = z["obs_values"]   # [25, 6, H, W]
            msk = z["obs_mask"]      # [25, 6, H, W]
        except Exception:
            continue
        got += 1
        for v in PM_VARS:
            ci = OBS_CHANNEL_INDEX[v]
            m = msk[:, ci] > 0
            x = vals[:, ci][m]
            x = x[np.isfinite(x) & (x >= 0)]
            if x.size:
                acc[v].append(np.log1p(x).astype(np.float64))
    stats: Dict[str, float] = {}
    for v in PM_VARS:
        if acc[v]:
            arr = np.concatenate(acc[v])
            stats[f"{v}_log_mean"] = float(arr.mean())
            stats[f"{v}_log_std"] = float(arr.std() + 1e-6)
        else:  # safe fallback (should not happen for a populated train range)
            stats[f"{v}_log_mean"] = 3.0
            stats[f"{v}_log_std"] = 1.0
    stats["_source"] = {"start": start, "end": end, "n_days": int(got)}
    return stats


def load_or_compute_norm_stats(path: str, obs_root: str, start: str, end: str,
                               **kw) -> Dict[str, float]:
    p = Path(path)
    if p.exists():
        return json.loads(p.read_text())
    stats = compute_norm_stats(obs_root, start, end, **kw)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(stats, indent=2))
    return stats


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def _block_flow(a: np.ndarray, b: np.ndarray, step: int = 8, pr: int = 8, sr: int = 6):
    """Coarse block-matching optical flow a->b (both 2-D log fields).

    Tracks only HIGH-concentration structures (patch max above the a-field's 90th
    percentile) — the 'weather-map arrows' for PM plumes. Returns full-resolution
    (u, v) in CELLS PER STEP (dx, dy), bilinear-upsampled from the block grid and
    lightly smoothed. Pure numpy + scipy.ndimage; ~50-150 ms per field pair.
    """
    from numpy.lib.stride_tricks import sliding_window_view
    from scipy.ndimage import gaussian_filter, zoom
    H_, W_ = a.shape
    ys = list(range(pr + sr, H_ - pr - sr, step))
    xs = list(range(pr + sr, W_ - pr - sr, step))
    uc = np.zeros((len(ys), len(xs)), np.float32)
    vc = np.zeros((len(ys), len(xs)), np.float32)
    cc = np.zeros((len(ys), len(xs)), np.float32)   # match confidence in [0,1)
    mm = np.zeros((len(ys), len(xs)), np.float32)   # valid-patch (trackable) mask
    n_valid = 0
    hi = float(np.quantile(a, 0.90))
    for iy, cy in enumerate(ys):
        for ix, cx in enumerate(xs):
            pa = a[cy - pr:cy + pr + 1, cx - pr:cx + pr + 1]
            if pa.max() < hi:                      # only track high-PM plumes
                continue
            n_valid += 1
            mm[iy, ix] = 1.0
            nb = b[cy - pr - sr:cy + pr + sr + 1, cx - pr - sr:cx + pr + sr + 1]
            wins = sliding_window_view(nb, (2 * pr + 1, 2 * pr + 1))   # [2sr+1,2sr+1,P,P]
            ssd = ((wins - pa[None, None]) ** 2).sum(axis=(2, 3))
            dy, dx = np.unravel_index(int(np.argmin(ssd)), ssd.shape)
            vc[iy, ix] = float(dy - sr)
            uc[iy, ix] = float(dx - sr)
            # confidence = sharpness of the SSD minimum (1 - best/mean); ~0 for flat/
            # ambiguous matches (uniform fields), ->1 for a distinct plume lock-on.
            mssd = float(ssd.mean())
            cc[iy, ix] = max(0.0, 1.0 - float(ssd.min()) / (mssd + 1e-6))
    valid_frac = n_valid / max(1, len(ys) * len(xs))
    uc = gaussian_filter(uc, 1.0)
    vc = gaussian_filter(vc, 1.0)

    def _up(f):
        z = zoom(f, (H_ / f.shape[0], W_ / f.shape[1]), order=1, mode="nearest")[:H_, :W_]
        if z.shape != (H_, W_):                    # zoom rounding safety
            zz = np.zeros((H_, W_), np.float32); zz[:z.shape[0], :z.shape[1]] = z; z = zz
        return np.ascontiguousarray(z, dtype=np.float32)

    return _up(uc), _up(vc), _up(cc), np.clip(_up(mm), 0.0, 1.0), float(valid_frac)


class DirectLeadDataset(Dataset):
    def __init__(self, *, obs_root: str, cmaq_root: Optional[str], start: str, end: str,
                 norm_stats: Dict[str, float], step_hours: int = 6, max_lead_steps: int = 20,
                 target_vars: Sequence[str] = ("pm2p5", "pm10"),
                 eval_box: Sequence[float] = DEFAULT_EAST_ASIA_BOX,
                 use_cmaq: bool = False, residual_base: str = "persistence",
                 use_cmaq_components: bool = False, speciated: bool = False,
                 causal_student: bool = False, fused_init: bool = False,
                 init_species: bool = False, cmaq_history: bool = False,
                 init_gas: bool = False, init_met: bool = False,
                 obs_gas: bool = False,
                 fuse_gas: bool = False, fuse_history: bool = False,
                 chem_prompt: bool = False,
                 init_species_subset: str = "all",
                 flow_prompt: bool = False,
                 flow_lead_cap: int = 0,
                 flow_adv_gate: bool = False,
                 flow_adv_gate_floor: float = 0.0,
                 self_prompt: bool = False,
                 self_prompt_mode: str = "v2",
                 action_feedback_ch: int = 0,
                 uncertainty_feedback: bool = False,
                 uncertainty_feedback_mode: str = "mdn5",
                 unc_input: bool = False,
                 unc_station_hist: bool = False,
                 joint_leads: bool = False,
                 paired_inits: bool = False,
                 history_offsets: Optional[Sequence[int]] = None,
                 trend_features: bool = False,
                 train: bool = False, augment: bool = False,
                 noise_sigma: float = 0.0, hist_drop_p: float = 0.0, chan_drop_p: float = 0.0,
                 cmaq_perturb: float = 0.0,
                 day_cache: int = 24, init_stride_hours: Optional[int] = None,
                 init_phase_jitter: bool = False,
                 init_phase_jitter_p: float = 0.5,
                 require_init_obs: bool = True):
        super().__init__()
        self.obs_root = obs_root
        self.speciated = bool(speciated)
        self.causal_student = bool(causal_student)
        self.fused_init = bool(fused_init) and self.causal_student
        # init-time CMAQ species inputs (leak-safe: valid at t0). Restricted to the
        # causal student so the flag can never be combined with future-CMAQ inputs.
        self.init_species = bool(init_species)
        self.cmaq_history = bool(cmaq_history)   # CMAQ PM at older history offsets (leak-safe)
        if self.init_species and not self.causal_student:
            raise ValueError("init_species requires causal_student (leak-safe init-time inputs)")
        # SPECIES ABLATION: which init species enter as channels, +shuffle control.
        #   all           : the full 12 (default)
        #   misc_sia      : SO4/NH4/NO3 fine+coarse + MISC_25/MISC_10 (drop EC/ORG noise)
        #   misc_only     : MISC_25/MISC_10 (is the KR dust gain from MISC/coarse?)
        #   no_misc       : all except MISC (does the gain VANISH without MISC?)
        #   sia_only      : SO4/NH4/NO3 fine+coarse (is the EA PM2.5 gain secondary aerosol?)
        #   shuffle       : all 12, spatially rolled by a large random offset per sample
        #                   (channel-count control: same channels, destroyed information)
        # INIT GAS/MET channels from the aurora_surf mmap (leak-safe, valid at t0):
        #   init_gas: pm1 + total-column CO/NO/NO2/O3/SO2 — SPATIAL fields; precursor/
        #             oxidant regime for secondary-aerosol formation (untested lever).
        #   init_met: 2t/10u/10v/msl — NOTE these are SPATIALLY CONSTANT proxies (one
        #             scalar per hour), so they act as synoptic scalars, not wind fields.
        self.init_gas = bool(init_gas)
        self.init_met = bool(init_met)
        if (self.init_gas or self.init_met) and not self.causal_student:
            raise ValueError("init_gas/init_met require causal_student (init-time inputs)")
        # OBS GAS history (so2/no2/o3/co station observations, ppm): LOCF over the
        # history offsets at init + per-gas valid fraction. Leak-safe (obs <= init).
        self.obs_gas = bool(obs_gas)
        # OBS-over-CMAQ fusion, the same idea as fused_init extended to two more
        # places. fuse_gas: replace the CMAQ gas channels that have a station
        # counterpart (CO/NO2/O3/SO2) by the observation where one exists at t0.
        # fuse_history: fill the OBS history gaps with CMAQ at the SAME hour
        # instead of the climatological mean -- 97.7% of cells carry no station,
        # so every history frame is currently a flat constant almost everywhere.
        self.fuse_gas = bool(fuse_gas)
        self.fuse_history = bool(fuse_history)
        # CHEMISTRY VISUAL PROMPT: derived REGIME maps (not raw concentrations) + their
        # lead-advected versions — chemical knowledge in the flow-prompt spirit:
        # (1) SIA formation potential (oxidant x precursors), (2) dust regime
        # (coarse_frac x MISC10), (3) combustion (CO x EC), (4,5) SIA/dust maps ADVECTED
        # to the sample's lead along the pollutant flow, (6) photochemical state (O3).
        self.chem_prompt = bool(chem_prompt)
        if self.chem_prompt and not (flow_prompt and init_species):
            raise ValueError("chem_prompt requires flow_prompt and init_species")
        self.init_species_subset = str(init_species_subset)
        _subsets = {
            "all": list(range(12)),
            "misc_sia": [0, 1, 2, 5, 6, 7, 8, 11],
            "misc_only": [5, 11],
            "no_misc": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10],
            "sia_only": [0, 1, 2, 6, 7, 8],
            "shuffle": list(range(12)),
        }
        if self.init_species_subset not in _subsets:
            raise ValueError(f"unknown init_species_subset {init_species_subset}")
        self._species_idx = _subsets[self.init_species_subset]
        # FLOW-PROMPT: 'weather-map arrows' input — block-matching motion of the HIGH-PM
        # structures between CMAQ(init-step) and CMAQ(init), plus the init PM field
        # ADVECTED along that motion to the sample's lead (persistence-of-motion visual
        # prior; k_eff capped at 8 steps). Leak-safe (both fields <= init). Per-lead only.
        self.flow_prompt = bool(flow_prompt)
        # 17B lead gate: past->init motion extrapolation is trustworthy ~12-48h; beyond
        # the cap the flow channels are ZEROED (prompt off) instead of feeding a noisy
        # long-lead prior. 0 = no gate (all leads get the prompt).
        self.flow_lead_cap = int(flow_lead_cap)
        self.flow_adv_gate = bool(flow_adv_gate)
        self.flow_adv_gate_floor = float(flow_adv_gate_floor)
        if self.flow_prompt and not self.causal_student:
            raise ValueError("flow_prompt requires causal_student (reads CMAQ at init/init-step)")
        if self.flow_prompt and joint_leads:
            raise ValueError("flow_prompt v1 is per-lead only (advected channels depend on lead)")
        # SELF-PROMPT v2 (draft-and-refine): 6 PLACEHOLDER channels (zeros here) that the
        # SelfPromptWrapper fills at train/eval time with the model's OWN draft prediction
        # for lead-1: the draft field, the predicted evolution (draft - init), and the
        # draft advected one more step along the v1 flow. Requires flow_prompt (advection
        # uses the flow channels). NOT autoregressive: exactly two passes per sample.
        self.self_prompt = bool(self_prompt)
        self.self_prompt_mode = str(self_prompt_mode)
        if self.self_prompt and not self.flow_prompt:
            raise ValueError("self_prompt requires flow_prompt (draft advection uses the flow)")
        if self.self_prompt_mode not in ("v2", "v3", "v3m", "v3u"):
            raise ValueError(f"unknown self_prompt_mode {self_prompt_mode}")
        # ACTION-FEEDBACK placeholders: K action-probability channels + P residual
        # channels, zero here and filled by ActionFeedbackWrapper at train/eval time.
        self.action_feedback_ch = int(action_feedback_ch)
        # UNCERTAINTY-FEEDBACK placeholders (uncfb_*): zero here, filled by
        # ActionFeedbackWrapper with the draft's transported predictive uncertainty.
        # Named uncfb_* (NOT unc_*) to stay disjoint from the existing unc_err_*/
        # unc_vol_* input channels, which are matched by prefix elsewhere.
        self.uncertainty_feedback = bool(uncertainty_feedback)
        self.uncertainty_feedback_mode = str(uncertainty_feedback_mode)
        if self.uncertainty_feedback and self.uncertainty_feedback_mode not in UNCFB_CHANNELS:
            raise ValueError("unknown uncertainty feedback mode: "
                             f"{self.uncertainty_feedback_mode}")
        self.unc_input = bool(unc_input)
        self.unc_station_hist = bool(unc_station_hist)
        if self.speciated:
            residual_base = "cmaq"   # speciated recomposition sits on the CMAQ species/total prior
        self.residual_base = residual_base  # "persistence" (OBS LOCF) | "cmaq" (CMAQ forecast at lead)
        self.use_cmaq_components = bool(use_cmaq_components)
        # CMAQ is needed if used as an input channel OR residual base OR components OR speciated OR causal.
        need_cmaq = (bool(use_cmaq) or residual_base == "cmaq" or self.use_cmaq_components
                     or self.speciated or self.causal_student)
        self.cmaq_root = cmaq_root if need_cmaq else None
        self.step_hours = int(step_hours)
        self.max_lead_steps = int(max_lead_steps)
        self.target_vars = tuple(target_vars)
        self.P = len(self.target_vars)
        # use_cmaq = add FUTURE-CMAQ input channels; NEVER for the causal student
        # (which may only see CMAQ at init). cmaq_root is still set via need_cmaq.
        self.use_cmaq = need_cmaq and not self.causal_student
        self.history_offsets = tuple(history_offsets) if history_offsets else HISTORY_OFFSETS_H
        self.nf = len(self.history_offsets)
        self.trend_features = bool(trend_features)
        self.train = bool(train)
        self.augment = bool(augment)
        self.noise_sigma = float(noise_sigma)
        self.hist_drop_p = float(hist_drop_p)
        self.chan_drop_p = float(chan_drop_p)
        self.cmaq_perturb = float(cmaq_perturb)
        self.stats = dict(norm_stats)
        self.init_stride = int(init_stride_hours or step_hours)
        # train-only diurnal-phase augmentation: per-sample random init offset in
        # [0, step_hours) so the model sees every hour, not just the 00/06/12/18 grid.
        self.init_phase_jitter = bool(init_phase_jitter)
        # jitter PROBABILITY: with (1-p) the init stays exactly ON-GRID (00/06/12/18);
        # with p it shifts by a uniform 1..step_hours-1 offset (01,07.. / 03,10.. etc).
        # p=0.5 = half the samples anchor the canonical grid, half see all diurnal phases.
        self.init_phase_jitter_p = float(init_phase_jitter_p)
        self.require_init_obs = bool(require_init_obs)
        self._conc_cache: "OrderedDict[str, object]" = OrderedDict()
        self._conc_warned = False

        self.lat, self.lon, self.source_mask, self.distance = load_static_grid(
            obs_root, cmaq_root, parse_datetime(start))
        self.ea_mask = lon_box_mask(self.lat, self.lon, eval_box).astype(bool)  # [H,W]
        self._build_static_channels()

        self._cache: "OrderedDict[str, tuple]" = OrderedDict()
        self._cache_max = int(day_cache)
        self._cmaq_cache: "OrderedDict[str, object]" = OrderedDict()  # mmap handles
        self._flow_cache: "OrderedDict[str, tuple]" = OrderedDict()  # per-init (u,v)

        self._available = self._scan_available_days(start, end)
        # CMAQ availability required when CMAQ is the residual base or the causal teacher.
        self._cmaq_available = (self._scan_available_cmaq(start, end)
                                if (self.residual_base == "cmaq" or self.causal_student) else None)
        self.samples = self._build_samples(start, end)
        # JOINT-LEAD mode: one sample = one INIT, targets for ALL leads at once (the model
        # decodes every lead from a single shared trunk pass). Causal/persistence only:
        # every input channel must be lead-independent (no future-CMAQ, no lead maps;
        # temporal channels are taken at INIT time).
        self.joint_leads = bool(joint_leads)
        # cross-issue pairing (train-only): __getitem__ also returns inputs for init+step.
        # Incompatible with init_phase_jitter: the two samples would jitter independently
        # and the valid-time alignment the consistency loss relies on would break.
        self.paired_inits = bool(paired_inits) and self.joint_leads
        if self.paired_inits and init_phase_jitter:
            raise ValueError("paired_inits is incompatible with init_phase_jitter")
        if self.joint_leads:
            if self.use_cmaq:
                raise ValueError("joint_leads requires lead-independent inputs (causal/persistence)")
            ords = self.samples[:, 0]
            self.joint_inits = np.unique(ords)
            self._leads_by_init = {int(o): self.samples[ords == o, 1].astype(int)
                                   for o in self.joint_inits}

    # -- static input channels (grid-fixed) --------------------------------
    def _build_static_channels(self):
        lat2d = np.broadcast_to(self.lat[:, None], (H, W)).astype(np.float32)
        lon2d = np.broadcast_to(self.lon[None, :], (H, W)).astype(np.float32)
        lat_n = (lat2d - lat2d.mean()) / (0.5 * (lat2d.max() - lat2d.min()) + 1e-6)
        lon_n = (lon2d - lon2d.mean()) / (0.5 * (lon2d.max() - lon2d.min()) + 1e-6)
        dist_n = np.clip(self.distance / 80.0, 0.0, 1.0).astype(np.float32)
        self.static_channels = np.stack(
            [lat_n, lon_n, self.source_mask.astype(np.float32), dist_n], axis=0)  # [4,H,W]

    # -- availability scan --------------------------------------------------
    def _scan_available_days(self, start: str, end: str) -> set:
        t0 = parse_datetime(start)
        t1 = parse_datetime(end, end_of_day=True)
        # extend to cover history (-24h) and the longest lead (+max_lead*step)
        lo = t0 - timedelta(hours=24)
        hi = t1 + timedelta(hours=self.max_lead_steps * self.step_hours)
        avail = set()
        d = datetime(lo.year, lo.month, lo.day)
        while d <= hi:
            if Path(obs_daily_paths(self.obs_root, d, GRID_NAME)["npz"]).exists():
                avail.add(_date8(d))
            d += timedelta(days=1)
        return avail

    def _scan_available_cmaq(self, start: str, end: str) -> set:
        from plume.gridio import cmaq_daily_paths
        t0 = parse_datetime(start)
        t1 = parse_datetime(end, end_of_day=True)
        hi = t1 + timedelta(hours=self.max_lead_steps * self.step_hours)
        avail = set()
        d = datetime(t0.year, t0.month, t0.day)
        while d <= hi:
            if Path(cmaq_daily_paths(self.cmaq_root, d, GRID_NAME)["aurora_surf_npy"]).exists():
                avail.add(_date8(d))
            d += timedelta(days=1)
        return avail

    def _build_samples(self, start: str, end: str) -> np.ndarray:
        t0 = parse_datetime(start)
        t1 = parse_datetime(end, end_of_day=True)
        # init times start late enough that the -24h history frame exists.
        first = t0 + timedelta(hours=24)
        inits: List[datetime] = []
        t = first
        # align to init stride from midnight
        while t.hour % self.init_stride != 0:
            t += timedelta(hours=1)
        while t <= t1:
            inits.append(t)
            t += timedelta(hours=self.init_stride)
        init_ord, lead_arr = [], []
        epoch = datetime(2000, 1, 1)
        for it in inits:
            if self.require_init_obs and _date8(it) not in self._available:
                continue
            io = int((it - epoch).total_seconds() // 3600)
            for k in range(1, self.max_lead_steps + 1):
                tt = it + timedelta(hours=k * self.step_hours)
                if _date8(tt) not in self._available:
                    continue
                if self._cmaq_available is not None and _date8(tt) not in self._cmaq_available:
                    continue  # CMAQ-base run needs the CMAQ field at the target lead
                init_ord.append(io)
                lead_arr.append(k)
        self._epoch0 = epoch
        if not init_ord:
            return np.zeros((0, 2), dtype=np.int64)
        return np.stack([np.asarray(init_ord, np.int64), np.asarray(lead_arr, np.int64)], axis=1)

    @property
    def unique_inits(self) -> List[datetime]:
        if len(self.samples) == 0:
            return []
        ords = np.unique(self.samples[:, 0])
        return [self._epoch0 + timedelta(hours=int(o)) for o in ords]

    # -- OBS reading with a small LRU day cache ----------------------------
    def _read_day(self, ts: datetime):
        key = _date8(ts)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        pth = obs_daily_paths(self.obs_root, ts, GRID_NAME)
        npz = str(pth["npz"])
        stem = npz[:-4] if npz.endswith(".npz") else npz
        vp, mp, rp = stem + "_pmvals.npy", stem + "_pmmask.npy", stem + "_region.npy"
        data = None
        # npy-first: precomputed uncompressed .npy triplet (fast) if present.
        if Path(vp).exists() and Path(mp).exists() and Path(rp).exists():
            try:
                vals = np.asarray(np.load(vp), np.float32)                    # [25,2,H,W]
                msk = np.asarray(np.load(mp), np.uint8)                       # [25,2,H,W]
                reg = np.asarray(np.load(rp), np.int16)                       # [25,H,W]
                data = (vals, msk, reg)
            except Exception:
                data = None
        if data is None and Path(npz).exists():                              # fallback: compressed npz
            try:
                z = np.load(npz, allow_pickle=True)
                ci = [OBS_CHANNEL_INDEX[v] for v in PM_VARS]  # pm2p5, pm10
                vals = np.asarray(z["obs_values"][:, ci], dtype=np.float32)   # [25,2,H,W]
                msk = np.asarray(z["obs_mask"][:, ci], dtype=np.uint8)        # [25,2,H,W]
                reg = np.asarray(z["region_id"], dtype=np.int16)              # [25,H,W]
                data = (vals, msk, reg)
            except Exception:
                data = None
        self._cache[key] = data
        if len(self._cache) > self._cache_max:
            self._cache.popitem(last=False)
        return data

    _OBS_GASES = ("so2", "no2", "o3", "co")
    _OBS_GAS_SCALE = (0.003, 0.01, 0.04, 0.4)      # ppm medians -> O(1) before log1p

    def _obs_gas_at(self, ts: datetime):
        """Return (gas[4,H,W] ppm, mask[4,H,W] bool) from the day npz (own cache)."""
        from plume.gridio import obs_daily_paths, OBS_CHANNEL_INDEX
        key = "gas" + _date8(ts)
        if key in self._cache:
            self._cache.move_to_end(key)
            day = self._cache[key]
        else:
            day = None
            try:
                pth = obs_daily_paths(self.obs_root, ts, GRID_NAME)["npz"]
                if Path(pth).exists():
                    z = np.load(pth, allow_pickle=True)
                    ci = [OBS_CHANNEL_INDEX[g] for g in self._OBS_GASES]
                    day = (np.asarray(z["obs_values"][:, ci], np.float32),
                           np.asarray(z["obs_mask"][:, ci], np.uint8))
            except Exception:
                day = None
            self._cache[key] = day
            if len(self._cache) > self._cache_max:
                self._cache.popitem(last=False)
        if day is None:
            return np.zeros((4, H, W), np.float32), np.zeros((4, H, W), bool)
        vals, msk = day
        sl = hour_index(ts)
        g = vals[sl].copy()
        m = (msk[sl] > 0) & np.isfinite(g) & (g >= 0)
        return g, m

    def _obs_pm_at(self, ts: datetime):
        """Return (pm[2,H,W] ug/m3, mask[2,H,W] bool, region[H,W] int16)."""
        day = self._read_day(ts)
        if day is None:
            return (np.zeros((2, H, W), np.float32), np.zeros((2, H, W), bool),
                    np.zeros((H, W), np.int16))
        vals, msk, reg = day
        sl = hour_index(ts)
        pm = vals[sl].copy()
        m = (msk[sl] > 0) & np.isfinite(pm) & (pm >= 0)
        return pm, m, reg[sl]

    # -- sample construction ------------------------------------------------
    def __len__(self) -> int:
        if getattr(self, "joint_leads", False):
            return int(len(self.joint_inits))
        return int(len(self.samples))

    def _std(self, log_field: np.ndarray, var: str) -> np.ndarray:
        return (log_field - self.stats[f"{var}_log_mean"]) / self.stats[f"{var}_log_std"]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if getattr(self, "joint_leads", False):
            d = self._getitem_joint(idx)
            # cross-issue pairing: also return the INPUTS of init+step (x2/pm0_log2) so the
            # trainer can forward the later issue and enforce same-valid-time consistency.
            # pair_valid=0 marks a missing consecutive init (the loss masks those samples).
            if getattr(self, "paired_inits", False) and self.train:
                io2 = int(self.joint_inits[idx]) + self.step_hours
                pos = int(np.searchsorted(self.joint_inits, io2))
                if pos < len(self.joint_inits) and int(self.joint_inits[pos]) == io2:
                    d2 = self._getitem_joint(pos)
                    d["x2"], d["pm0_log2"] = d2["x"], d2["pm0_log"]
                    d["pair_valid"] = 1.0
                else:
                    d["x2"], d["pm0_log2"] = d["x"], d["pm0_log"]
                    d["pair_valid"] = 0.0
            return d
        io, k = int(self.samples[idx, 0]), int(self.samples[idx, 1])
        init = self._epoch0 + timedelta(hours=io)
        # train-only diurnal-phase jitter: slide the whole (history<=init, target) window
        # by a random sub-stride offset. Still leak-safe (inputs remain <= shifted init).
        if self.train and self.init_phase_jitter and self.step_hours > 1:
            if np.random.rand() < self.init_phase_jitter_p:
                init = init + timedelta(hours=int(np.random.randint(1, self.step_hours)))
        target_time = init + timedelta(hours=k * self.step_hours)

        # --- history frames (oldest..newest), per pollutant ---------------
        nf = self.nf
        hist_log = np.zeros((2, nf, H, W), np.float32)   # standardized log1p, missing->mean(=>0)
        hist_rawlog = np.zeros((2, nf, H, W), np.float32)  # raw log1p (clean, for the base)
        hist_valid = np.zeros((2, nf, H, W), bool)
        for fi, off in enumerate(self.history_offsets):
            pm, m, _ = self._obs_pm_at(init + timedelta(hours=off))
            cmh = (self._cmaq_pm_at(init + timedelta(hours=off))
                   if getattr(self, "fuse_history", False) else None)   # leak-safe: off <= 0
            for pi, v in enumerate(PM_VARS):
                vmask = m[pi]
                rawlog = np.where(vmask, np.log1p(pm[pi]), self.stats[f"{v}_log_mean"]).astype(np.float32)
                hist_rawlog[pi, fi] = rawlog          # clean: the residual base reads this
                if cmh is not None:                   # fused view for the trunk only
                    filled = np.where(vmask, np.log1p(pm[pi]),
                                      np.log1p(np.clip(cmh[pi], 0.0, None))).astype(np.float32)
                    hist_log[pi, fi] = self._std(filled, v)
                else:
                    hist_log[pi, fi] = self._std(rawlog, v)
                hist_valid[pi, fi] = vmask

        # --- persistence base (LOCF over CLEAN history) in log1p space ----
        # Built before augmentation so the residual reference stays uncorrupted.
        pm0_log = np.zeros((self.P, H, W), np.float32)
        for pi, v in enumerate(self.target_vars):
            ci = PM_VARS.index(v)
            base = np.full((H, W), self.stats[f"{v}_log_mean"], np.float32)  # climatology fallback
            for fi in range(nf):                 # oldest..newest; newest valid wins
                vm = hist_valid[ci, fi]
                if vm.any():
                    base = np.where(vm, hist_rawlog[ci, fi], base)
            pm0_log[pi] = base

        # --- read CMAQ once (input channel and/or residual base) ----------
        cm = self._cmaq_pm_at(target_time) if (self.use_cmaq and not self.causal_student) else None  # [2,H,W]

        # CMAQ-anchored base: pred = log1p(CMAQ_at_lead) + residual. Dense field
        # -> continuous, physically-structured forecast, with OBS bias-correction.
        if self.residual_base == "cmaq" and cm is not None:
            # Trust the dense CMAQ field directly (cmaq==0 is a genuine low value,
            # not "missing" — missing target days are already filtered out).
            for pi, v in enumerate(self.target_vars):
                ci = PM_VARS.index(v)
                pm0_log[pi] = np.log1p(np.clip(cm[ci], 0.0, None)).astype(np.float32)

        # --- CAUSAL STUDENT: CMAQ at INIT (leak-safe, known at t0) is base+input;
        # CMAQ at the FUTURE valid-time is a TRAINING-ONLY teacher label, never input.
        cm_init_std = teacher_pm_log = fused_extra = None
        if self.causal_student:
            cm_init = self._cmaq_pm_at(init)                       # [2,H,W] CMAQ valid at t0
            for pi, v in enumerate(self.target_vars):
                ci = PM_VARS.index(v)
                pm0_log[pi] = np.log1p(np.clip(cm_init[ci], 0.0, None)).astype(np.float32)   # base = CMAQ-init
            cm_init_std = np.stack([self._std(np.log1p(np.clip(cm_init[pi], 0, None)), PM_VARS[pi])
                                    for pi in range(2)]).astype(np.float32)                    # input (2ch)
            # OBS-over-CMAQ fused init state (leak-safe: OBS & CMAQ both at t0).
            # base := OBS(t0) where an OBS pixel exists, else CMAQ(t0). + fused/mask input.
            if self.fused_init:
                obs0h_valid = hist_valid[:, -1]                    # [2,H,W] OBS-valid at 0h
                fused = np.stack([np.where(obs0h_valid[pi], np.expm1(hist_rawlog[pi, -1]),
                                           cm_init[pi]) for pi in range(2)]).astype(np.float32)
                for pi, v in enumerate(self.target_vars):
                    ci = PM_VARS.index(v)
                    pm0_log[pi] = np.log1p(np.clip(fused[ci], 0.0, None)).astype(np.float32)  # base = fused
                fused_std = np.stack([self._std(np.log1p(np.clip(fused[pi], 0, None)), PM_VARS[pi])
                                      for pi in range(2)])
                fused_extra = np.concatenate([fused_std, obs0h_valid.astype(np.float32)], axis=0)  # 4ch
            if self.train:                                          # teacher = CMAQ at future (label only)
                cm_fut = self._cmaq_pm_at(target_time)
                teacher_pm_log = np.stack([np.log1p(np.clip(cm_fut[pi], 0, None))
                                           for pi in range(2)]).astype(np.float32)

        # --- trend features (clean standardized log space) ----------------
        # h0-h_prev, h0-h_24, mean, max over history per pollutant. Strong on
        # sparse OBS: tells the model whether PM is rising or falling.
        trend = None
        if self.trend_features:
            hstd = np.stack([self._std(hist_rawlog[pi], PM_VARS[pi]) for pi in range(2)])  # [2,nf,H,W]
            offs = np.asarray(self.history_offsets)
            i24 = int(np.argmin(np.abs(offs - (-24))))
            tlist = []
            for pi in range(2):
                tlist += [hstd[pi, -1] - hstd[pi, -2], hstd[pi, -1] - hstd[pi, i24],
                          hstd[pi].mean(axis=0), hstd[pi].max(axis=0)]
            trend = np.stack(tlist, axis=0).astype(np.float32)  # [8,H,W]

        # optional augmentation (train only) on the standardized input history
        if self.train and self.augment:
            if self.hist_drop_p > 0 and np.random.rand() < self.hist_drop_p:
                df = np.random.randint(nf)
                hist_log[:, df] = 0.0
            if self.chan_drop_p > 0 and np.random.rand() < self.chan_drop_p:
                cp = np.random.randint(2)
                hist_log[cp] = 0.0
            if self.noise_sigma > 0:
                hist_log += np.random.randn(*hist_log.shape).astype(np.float32) * self.noise_sigma

        # CMAQ multiplicative perturbation for the INPUT channel only (robustness).
        # The residual base keeps the CLEAN cmaq so pred=cmaq+residual stays meaningful.
        cm_input = cm
        if cm is not None and self.train and self.augment and self.cmaq_perturb > 0:
            cm_input = cm * np.exp(np.random.randn(*cm.shape).astype(np.float32) * self.cmaq_perturb)

        # --- lead + temporal + static channels ----------------------------
        frac = k / float(self.max_lead_steps)
        ang = 2.0 * math.pi * frac
        lead_maps = np.stack([
            np.full((H, W), frac, np.float32),
            np.full((H, W), math.sin(ang), np.float32),
            np.full((H, W), math.cos(ang), np.float32)], axis=0)

        hh = target_time.hour / 24.0
        doy = (target_time.timetuple().tm_yday - 1) / 366.0
        mo = (target_time.month - 1) / 12.0
        temporal = np.stack([
            np.full((H, W), math.sin(2 * math.pi * hh), np.float32),
            np.full((H, W), math.cos(2 * math.pi * hh), np.float32),
            np.full((H, W), math.sin(2 * math.pi * doy), np.float32),
            np.full((H, W), math.cos(2 * math.pi * doy), np.float32),
            np.full((H, W), math.sin(2 * math.pi * mo), np.float32),
            np.full((H, W), math.cos(2 * math.pi * mo), np.float32)], axis=0)

        valid_frac = hist_valid.mean(axis=1).astype(np.float32)  # [2,H,W]

        chans = [hist_log.reshape(2 * nf, H, W), valid_frac]
        if trend is not None:
            chans.append(trend)
        chans += [lead_maps, temporal, self.static_channels]

        # --- CMAQ forecast at the target lead as an input channel ---------
        if self.use_cmaq:
            cm_log = np.zeros((2, H, W), np.float32)
            for pi, v in enumerate(PM_VARS):
                cm_log[pi] = self._std(np.log1p(np.clip(cm_input[pi], 0, None)), v)
            chans.append(cm_log)

        # --- causal student: CMAQ-at-init input channels (leak-safe) ------
        if cm_init_std is not None:
            chans.append(cm_init_std)
        # --- CMAQ HISTORY (leak-safe): CMAQ PM at the older history offsets, so
        # the model sees CMAQ's recent trajectory, not just the t0 snapshot. The
        # newest frame (t0) is already provided by cm_init_std, so only the past
        # frames (-24…-6 h) are added here (2 pollutants x (nf-1) channels).
        if getattr(self, "cmaq_history", False) and self.causal_student:
            past = [o for o in self.history_offsets if o < 0]      # -24,-18,-12,-6
            cmh_std = np.zeros((2 * len(past), H, W), np.float32)
            for fi, off in enumerate(past):
                cmh = self._cmaq_pm_at(init + timedelta(hours=off))  # [2,H,W]
                for pi in range(2):
                    cmh_std[fi * 2 + pi] = self._std(
                        np.log1p(np.clip(cmh[pi], 0, None)), PM_VARS[pi])
            chans.append(cmh_std)
        if fused_extra is not None:            # OBS-over-CMAQ fused init + OBS-valid mask
            chans.append(fused_extra)

        # --- init-time CMAQ species channels (leak-safe: valid at t0) ------
        if self.init_species:
            sp0 = self._cmaq_species12_at(init)              # [12,H,W] ug/m3 at init
            sidx = getattr(self, "_species_idx", list(range(12)))
            sp0_std = np.zeros((len(sidx), H, W), np.float32)
            for ci, si in enumerate(sidx):
                vv = "pm2p5" if si < 6 else "pm10"
                sp0_std[ci] = self._std(np.log1p(np.clip(sp0[si], 0, None)), vv)
            if getattr(self, "init_species_subset", "all") == "shuffle":
                # information-destruction control: roll each map by a large random offset
                dy = int(np.random.randint(H // 4, 3 * H // 4))
                dx = int(np.random.randint(W // 4, 3 * W // 4))
                sp0_std = np.roll(sp0_std, (dy, dx), axis=(1, 2))
            chans.append(sp0_std)

        if getattr(self, "init_gas", False):
            g = self._cmaq_surf_at(init, self._GAS_IDX)
            gmask = None
            if getattr(self, "fuse_gas", False):
                # _GAS_IDX order: pm1, tcco, tc_no, tcno2, gtco3, tcso2.
                # Four of them have a station counterpart in the same ppm-like
                # units; pm1 (a fixed ratio of PM2.5) and NO do not.
                pair = {1: "co", 3: "no2", 4: "o3", 5: "so2"}
                gv, gm = self._obs_gas_at(init)            # [4,H,W] each, leak-safe at t0
                gmask = np.zeros((len(pair), H, W), np.float32)
                for mi, (gi, name) in enumerate(sorted(pair.items())):
                    oi = self._OBS_GASES.index(name)
                    g[gi] = np.where(gm[oi], gv[oi], g[gi])
                    gmask[mi] = gm[oi].astype(np.float32)
            gch = np.stack([np.log1p(np.clip(g[i], 0, None) / self._GAS_SCALE[i])
                            for i in range(len(self._GAS_IDX))], axis=0).astype(np.float32)
            if gmask is not None:
                gch = np.concatenate([gch, gmask], axis=0).astype(np.float32)
            chans.append(gch)
        if getattr(self, "init_met", False):
            m0 = self._cmaq_surf_at(init, self._MET_IDX)
            met = np.stack([(m0[0] - 288.0) / 15.0, m0[1] / 10.0, m0[2] / 10.0,
                            (m0[3] - 101325.0) / 1000.0], axis=0).astype(np.float32)
            chans.append(met)

        if getattr(self, "chem_prompt", False):
            g = self._cmaq_surf_at(init, self._GAS_IDX)          # pm1,tcco,tc_no,tcno2,gtco3,tcso2
            sp = self._cmaq_species12_at(init)                   # 12 species ug/m3
            t = lambda x, s: np.log1p(np.clip(x, 0, None) / s).astype(np.float32)
            oxid = t(g[4], 0.02)                                  # gtco3
            prec = t(g[3] + g[5], 1.5e-3)                         # tcno2 + tcso2
            sia_pot = np.clip(oxid * prec / 6.0, 0, 3)
            pm25i = np.clip(np.expm1(pm0_log[0]), 0, None)
            pm10i = np.clip(np.expm1(pm0_log[1]), 0, None)
            cfrac = np.clip(pm10i - pm25i, 0, None) / (pm10i + 1.0)
            dust_reg = np.clip(cfrac * t(sp[11], 5.0), 0, 3)      # coarse_frac x MISC_10
            comb = np.clip(t(g[1], 0.1) * t(sp[4] + sp[10], 2.0) / 4.0, 0, 3)  # CO x EC
            fl = self._flow_at(init)
            k_eff = min(k, 8)
            from scipy.ndimage import map_coordinates
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            u25, v25 = fl["pm2p5"][:2]
            u10, v10 = fl["pm10"][:2]
            adv_sia = map_coordinates(sia_pot, [yy - k_eff * v25, xx - k_eff * u25],
                                      order=1, mode="nearest")
            adv_dust = map_coordinates(dust_reg, [yy - k_eff * v10, xx - k_eff * u10],
                                       order=1, mode="nearest")
            chans.append(np.stack([sia_pot, dust_reg, comb, adv_sia, adv_dust, oxid],
                                  axis=0).astype(np.float32))

        if getattr(self, "obs_gas", False):
            gbase = np.zeros((4, H, W), np.float32)
            gseen = np.zeros((4, H, W), bool)
            gfrac = np.zeros((4, H, W), np.float32)
            for off in self.history_offsets:          # oldest..newest; newest valid wins
                gv, gm = self._obs_gas_at(init + timedelta(hours=off))
                for gi in range(4):
                    gbase[gi] = np.where(gm[gi], gv[gi], gbase[gi])
                    gseen[gi] |= gm[gi]
                    gfrac[gi] += gm[gi].astype(np.float32)
            gfrac /= max(1, len(self.history_offsets))
            gch = np.concatenate([
                np.stack([np.log1p(np.clip(gbase[gi], 0, None) / self._OBS_GAS_SCALE[gi])
                          for gi in range(4)]),
                gfrac], axis=0).astype(np.float32)     # [8,H,W]
            chans.append(gch)

        # --- CMAQ component channels (PM10 dust signal) -------------------
        if self.use_cmaq_components and cm is not None:
            pm25c, pm10c = np.clip(cm[0], 0, None), np.clip(cm[1], 0, None)
            coarse = np.clip(pm10c - pm25c, 0, None)
            misc10 = self._cmaq_misc10_at(target_time)            # [H,W] ug/m3 (0 if unavailable)
            cm_init = self._cmaq_pm_at(init)                      # [2,H,W] ug/m3
            comp = np.stack([
                self._std(np.log1p(coarse), "pm10"),
                np.clip(coarse / (pm10c + 1.0), 0.0, 1.0),
                self._std(np.log1p(np.clip(misc10, 0, None)), "pm10"),
                np.clip(misc10 / (pm10c + 1.0), 0.0, 1.0),
                self._std(np.log1p(np.clip(cm_init[0], 0, None)), "pm2p5"),
                self._std(np.log1p(np.clip(cm_init[1], 0, None)), "pm10"),
            ], axis=0).astype(np.float32)
            chans.append(comp)

        # --- speciated recomposition: 12 CMAQ species (input channels + base) ---
        if self.speciated:
            sp = self._cmaq_species12_at(target_time)            # [12,H,W] ug/m3
            sp_std = np.zeros((12, H, W), np.float32)
            for si in range(12):
                vv = "pm2p5" if si < 6 else "pm10"
                sp_std[si] = self._std(np.log1p(np.clip(sp[si], 0, None)), vv)
            chans.append(sp_std)
            sp_base_log = np.log1p(np.clip(sp, 0, None)).astype(np.float32)  # [12,H,W] raw log
            pm0_log = np.concatenate([pm0_log, sp_base_log], axis=0)         # [P+12, H, W]

        # --- flow-prompt channels (10, structured — never an RGB render) -----
        # Per pollutant: (u, v)/SEARCH_RADIUS in [-1,1], match confidence, valid-patch
        # mask, and the INIT base field advected to this sample's lead along ITS OWN
        # flow (auxiliary prompt features; the persistence base pm0_log is untouched).
        if self.flow_prompt:
            fl = self._flow_at(init)
            k_eff = min(k, 8)                    # motion extrapolation saturates past ~48h
            from scipy.ndimage import map_coordinates
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            SR = 6.0                             # _block_flow search radius (normalization)
            uv_ch, qa_ch, adv_ch = [], [], []
            for pi, var in enumerate(self.target_vars):
                u, v, conf, vmask, _vf = fl[var]
                uv_ch += [np.clip(u / SR, -1, 1), np.clip(v / SR, -1, 1)]
                qa_ch += [conf, vmask]
                # CONFIDENCE-GATED ADVECTION. Ungated, the anchor is carried the same
                # k_eff steps everywhere, whether the block match that produced (u,v) was
                # a clean plume lock-on or a guess on a featureless patch -- one hand-set
                # saturation applied to every cell at every lead. Gated, each cell travels
                # as far as its own match justifies. Measured on 2023: conf runs 0.45-0.90
                # over trackable cells (median 0.73), so this MODULATES the displacement
                # rather than suppressing it; where conf ~ 0 the patch is below the field's
                # 90th percentile, i.e. smooth low background whose advection is a near
                # no-op anyway. The floor keeps a guaranteed fraction of the motion.
                kk = k_eff
                if getattr(self, "flow_adv_gate", False):
                    g0 = self.flow_adv_gate_floor
                    kk = k_eff * (g0 + (1.0 - g0) * conf)
                adv = map_coordinates(pm0_log[pi], [yy - kk * v, xx - kk * u],
                                      order=1, mode="nearest")
                adv_ch.append(self._std(adv, var))
            flow_ch = np.stack(uv_ch + qa_ch + adv_ch, axis=0).astype(np.float32)  # [5P,H,W]
            if getattr(self, "flow_lead_cap", 0) and k > self.flow_lead_cap:
                flow_ch[:] = 0.0                     # beyond trust horizon: prompt off
            chans.append(flow_ch)
        if getattr(self, "unc_input", False):
            # INPUT-side UNCERTAINTY (leak-safe): (a) |CMAQ(t0) - OBS(t0)| in log space
            # where OBS exists (OBS is ground truth -> per-cell CMAQ reliability at init),
            # (b) OBS temporal volatility over the history window (data uncertainty).
            unc = np.zeros((4, H, W), np.float32)
            cm0 = cm_init if self.causal_student else self._cmaq_pm_at(init)
            for pi in range(2):
                v0 = hist_valid[pi, -1]
                cl = np.log1p(np.clip(cm0[pi], 0.0, None))
                unc[pi] = np.where(v0, np.abs(cl - hist_rawlog[pi, -1]), 0.0)
                vm = hist_valid[pi]
                cnt = vm.sum(axis=0)
                mu = np.where(cnt > 0, (hist_rawlog[pi] * vm).sum(axis=0) / np.maximum(cnt, 1), 0.0)
                var = np.where(cnt > 1,
                               (((hist_rawlog[pi] - mu) ** 2) * vm).sum(axis=0) / np.maximum(cnt - 1, 1),
                               0.0)
                unc[2 + pi] = np.sqrt(np.clip(var, 0.0, None))
            chans.append(unc)
        if getattr(self, "unc_station_hist", False):
            # E2 STATION RELIABILITY STATE (leak-safe: history window <= t0).
            # unc_input's CMAQ-vs-OBS discrepancy is a SINGLE frame at t0; a station's
            # reliability is better described by how CMAQ has been performing there over
            # the recent window. Per station cell and pollutant:
            #   mean_k |log CMAQ(t_k) - log OBS(t_k)|   (systematic CMAQ error here)
            #   std_k  (log CMAQ - log OBS)             (how erratic that error is)
            # Zero on cells without observations -- the same domain as unc_input.
            sh = np.zeros((4, H, W), np.float32)
            dif = np.full((2, nf, H, W), np.nan, np.float32)
            for fi, off in enumerate(self.history_offsets):
                cmh = self._cmaq_pm_at(init + timedelta(hours=off))
                for pi in range(2):
                    vm = hist_valid[pi, fi]
                    cl = np.log1p(np.clip(cmh[pi], 0.0, None))
                    dif[pi, fi] = np.where(vm, cl - hist_rawlog[pi, fi], np.nan)
            for pi in range(2):
                # Sum/count directly instead of nanmean/nanstd: most cells have NO station,
                # so their history window is all-NaN and nanmean warns "Mean of empty slice"
                # on every sample (np.where evaluates both branches, so the NaN is computed
                # and then discarded). np.errstate does not silence it -- that is a warnings
                # RuntimeWarning, not an FP error. Masking NaN to 0 makes it contribute
                # nothing to either sum, which is the same arithmetic without the noise.
                d = dif[pi]
                ok = ~np.isnan(d)
                cnt = ok.sum(axis=0)
                den = np.maximum(cnt, 1)
                z = np.where(ok, d, 0.0)
                sh[pi] = np.where(cnt > 0, np.abs(z).sum(axis=0) / den, 0.0)
                mu = np.where(cnt > 0, z.sum(axis=0) / den, 0.0)
                var = np.where(ok, (d - mu) ** 2, 0.0).sum(axis=0) / den   # ddof=0 == nanstd
                sh[2 + pi] = np.where(cnt > 1, np.sqrt(np.maximum(var, 0.0)), 0.0)
            chans.append(np.nan_to_num(sh, nan=0.0, posinf=0.0, neginf=0.0))
        if getattr(self, "self_prompt", False):
            # v3m carries the predicted-motion arrows and NOTHING else: 2 per pollutant.
            nch = {"v3": 4 * self.P, "v3m": 2 * self.P, "v3u": 3 * self.P}.get(
                getattr(self, "self_prompt_mode", "v2"), 3 * self.P)
            chans.append(np.zeros((nch, H, W), np.float32))          # filled by SelfPromptWrapper
        if getattr(self, "action_feedback_ch", 0):
            chans.append(np.zeros((self.action_feedback_ch, H, W), np.float32))  # ActionFeedbackWrapper
        if getattr(self, "uncertainty_feedback", False):
            n_unc = len(UNCFB_CHANNELS[self.uncertainty_feedback_mode])
            chans.append(np.zeros((n_unc, H, W), np.float32))        # ActionFeedbackWrapper

        x = np.concatenate(chans, axis=0).astype(np.float32)

        # --- target -------------------------------------------------------
        pm_t, m_t, reg_t = self._obs_pm_at(target_time)
        target = np.zeros((self.P, H, W), np.float32)
        tmask = np.zeros((self.P, H, W), np.float32)
        for pi, v in enumerate(self.target_vars):
            ci = PM_VARS.index(v)
            target[pi] = np.where(m_t[ci], pm_t[ci], 0.0)
            tmask[pi] = m_t[ci].astype(np.float32)

        out = {
            "x": torch.from_numpy(x),
            "pm0_log": torch.from_numpy(pm0_log),
            "target_ugm3": torch.from_numpy(target),
            "target_mask": torch.from_numpy(tmask),
            "region_id": torch.from_numpy(reg_t.astype(np.int64)),
            "lead_step": int(k),
            "init_time": yyyymmddhh(init),
            "target_time": yyyymmddhh(target_time),
        }
        if teacher_pm_log is not None:   # training-only CMAQr teacher label (never an input)
            out["teacher_pm_log"] = torch.from_numpy(teacher_pm_log)
        return out

    # -- JOINT-LEAD sample: one init, all leads --------------------------------
    def _getitem_joint(self, idx: int) -> Dict[str, torch.Tensor]:
        """x is LEAD-INDEPENDENT (no lead maps; temporal channels at INIT time);
        targets/masks/teacher are stacked over ALL leads [T,P,H,W]."""
        io = int(self.joint_inits[idx])
        init = self._epoch0 + timedelta(hours=io)
        if self.train and self.init_phase_jitter and self.step_hours > 1:
            if np.random.rand() < self.init_phase_jitter_p:
                init = init + timedelta(hours=int(np.random.randint(1, self.step_hours)))
        T = self.max_lead_steps

        # --- history + persistence base (same as the per-lead path) -------
        nf = self.nf
        hist_log = np.zeros((2, nf, H, W), np.float32)
        hist_rawlog = np.zeros((2, nf, H, W), np.float32)
        hist_valid = np.zeros((2, nf, H, W), bool)
        for fi, off in enumerate(self.history_offsets):
            pm, m, _ = self._obs_pm_at(init + timedelta(hours=off))
            cmh = (self._cmaq_pm_at(init + timedelta(hours=off))
                   if getattr(self, "fuse_history", False) else None)   # leak-safe: off <= 0
            for pi, v in enumerate(PM_VARS):
                vmask = m[pi]
                rawlog = np.where(vmask, np.log1p(pm[pi]), self.stats[f"{v}_log_mean"]).astype(np.float32)
                hist_rawlog[pi, fi] = rawlog          # clean: the residual base reads this
                if cmh is not None:                   # fused view for the trunk only
                    filled = np.where(vmask, np.log1p(pm[pi]),
                                      np.log1p(np.clip(cmh[pi], 0.0, None))).astype(np.float32)
                    hist_log[pi, fi] = self._std(filled, v)
                else:
                    hist_log[pi, fi] = self._std(rawlog, v)
                hist_valid[pi, fi] = vmask
        pm0_log = np.zeros((self.P, H, W), np.float32)
        for pi, v in enumerate(self.target_vars):
            ci = PM_VARS.index(v)
            base = np.full((H, W), self.stats[f"{v}_log_mean"], np.float32)
            for fi in range(nf):
                vm = hist_valid[ci, fi]
                if vm.any():
                    base = np.where(vm, hist_rawlog[ci, fi], base)
            pm0_log[pi] = base

        # --- causal init state (CMAQ at t0; fused OBS-over-CMAQ) ----------
        cm_init_std = fused_extra = None
        if self.causal_student:
            cm_init = self._cmaq_pm_at(init)
            for pi, v in enumerate(self.target_vars):
                ci = PM_VARS.index(v)
                pm0_log[pi] = np.log1p(np.clip(cm_init[ci], 0.0, None)).astype(np.float32)
            cm_init_std = np.stack([self._std(np.log1p(np.clip(cm_init[pi], 0, None)), PM_VARS[pi])
                                    for pi in range(2)]).astype(np.float32)
            if self.fused_init:
                obs0h_valid = hist_valid[:, -1]
                fused = np.stack([np.where(obs0h_valid[pi], np.expm1(hist_rawlog[pi, -1]),
                                           cm_init[pi]) for pi in range(2)]).astype(np.float32)
                for pi, v in enumerate(self.target_vars):
                    ci = PM_VARS.index(v)
                    pm0_log[pi] = np.log1p(np.clip(fused[ci], 0.0, None)).astype(np.float32)
                fused_std = np.stack([self._std(np.log1p(np.clip(fused[pi], 0, None)), PM_VARS[pi])
                                      for pi in range(2)])
                fused_extra = np.concatenate([fused_std, obs0h_valid.astype(np.float32)], axis=0)

        trend = None
        if self.trend_features:
            hstd = np.stack([self._std(hist_rawlog[pi], PM_VARS[pi]) for pi in range(2)])
            offs = np.asarray(self.history_offsets)
            i24 = int(np.argmin(np.abs(offs - (-24))))
            tlist = []
            for pi in range(2):
                tlist += [hstd[pi, -1] - hstd[pi, -2], hstd[pi, -1] - hstd[pi, i24],
                          hstd[pi].mean(axis=0), hstd[pi].max(axis=0)]
            trend = np.stack(tlist, axis=0).astype(np.float32)

        if self.train and self.augment:
            if self.hist_drop_p > 0 and np.random.rand() < self.hist_drop_p:
                hist_log[:, np.random.randint(nf)] = 0.0
            if self.chan_drop_p > 0 and np.random.rand() < self.chan_drop_p:
                hist_log[np.random.randint(2)] = 0.0
            if self.noise_sigma > 0:
                hist_log += np.random.randn(*hist_log.shape).astype(np.float32) * self.noise_sigma

        # temporal channels at INIT time (lead-independent; the decoder adds the lead)
        hh = init.hour / 24.0
        doy = (init.timetuple().tm_yday - 1) / 366.0
        mo = (init.month - 1) / 12.0
        temporal = np.stack([
            np.full((H, W), math.sin(2 * math.pi * hh), np.float32),
            np.full((H, W), math.cos(2 * math.pi * hh), np.float32),
            np.full((H, W), math.sin(2 * math.pi * doy), np.float32),
            np.full((H, W), math.cos(2 * math.pi * doy), np.float32),
            np.full((H, W), math.sin(2 * math.pi * mo), np.float32),
            np.full((H, W), math.cos(2 * math.pi * mo), np.float32)], axis=0)
        valid_frac = hist_valid.mean(axis=1).astype(np.float32)

        chans = [hist_log.reshape(2 * nf, H, W), valid_frac]
        if trend is not None:
            chans.append(trend)
        chans += [temporal, self.static_channels]
        if cm_init_std is not None:
            chans.append(cm_init_std)
        if fused_extra is not None:
            chans.append(fused_extra)
        if self.init_species:
            sp0 = self._cmaq_species12_at(init)
            sp0_std = np.zeros((12, H, W), np.float32)
            for si in range(12):
                vv = "pm2p5" if si < 6 else "pm10"
                sp0_std[si] = self._std(np.log1p(np.clip(sp0[si], 0, None)), vv)
            chans.append(sp0_std)
        x = np.concatenate(chans, axis=0).astype(np.float32)

        # --- all-lead targets / masks / teacher ---------------------------
        target = np.zeros((T, self.P, H, W), np.float32)
        tmask = np.zeros((T, self.P, H, W), np.float32)
        ttimes = np.zeros((T,), np.int64)
        teacher = np.zeros((T, 2, H, W), np.float32) if self.train and self.causal_student else None
        teacher_valid = np.zeros((T,), np.float32) if teacher is not None else None
        region = None
        for k in range(1, T + 1):
            tt = init + timedelta(hours=k * self.step_hours)
            ttimes[k - 1] = yyyymmddhh(tt)
            pm_t, m_t, reg_t = self._obs_pm_at(tt)
            if region is None and m_t.any():
                region = reg_t
            for pi, v in enumerate(self.target_vars):
                ci = PM_VARS.index(v)
                target[k - 1, pi] = np.where(m_t[ci], pm_t[ci], 0.0)
                tmask[k - 1, pi] = m_t[ci].astype(np.float32)
            if teacher is not None and _date8(tt) in (self._cmaq_available or set()):
                cm_fut = self._cmaq_pm_at(tt)
                teacher[k - 1] = np.stack([np.log1p(np.clip(cm_fut[pi], 0, None))
                                           for pi in range(2)]).astype(np.float32)
                teacher_valid[k - 1] = 1.0
        if region is None:
            region = np.zeros((H, W), np.int16)

        out = {
            "x": torch.from_numpy(x),
            "pm0_log": torch.from_numpy(pm0_log),
            "target_ugm3": torch.from_numpy(target),      # [T,P,H,W]
            "target_mask": torch.from_numpy(tmask),        # [T,P,H,W]
            "region_id": torch.from_numpy(region.astype(np.int64)),
            "lead_step": 0,                                # dummy (decoder makes all leads)
            "init_time": yyyymmddhh(init),
            "target_times": torch.from_numpy(ttimes),      # [T]
        }
        if teacher is not None:
            out["teacher_pm_log"] = torch.from_numpy(teacher)          # [T,2,H,W]
            out["teacher_valid"] = torch.from_numpy(teacher_valid)     # [T]
        return out

    def joint_index_of(self, init) -> int:
        """Index of an init datetime in the joint sample list (viz support)."""
        io = int((init - self._epoch0).total_seconds() // 3600)
        pos = int(np.searchsorted(self.joint_inits, io))
        if pos >= len(self.joint_inits) or int(self.joint_inits[pos]) != io:
            raise KeyError(f"init {init} not in joint dataset")
        return pos

    # -- CMAQ reader: PM2.5/PM10 (ug/m3) from the memory-mapped aurora_surf .npy
    # AURORA_SURF_PROXY_ORDER -> pm2p5 idx 5, pm10 idx 6. mmap slices only the
    # needed hour/channels (no full-array decompress), so it is cheap per call.
    _CMAQ_SURF_PM_IDX = (5, 6)

    def _cmaq_mmap(self, ts: datetime):
        from plume.gridio import cmaq_daily_paths
        key = _date8(ts)
        if key in self._cmaq_cache:
            self._cmaq_cache.move_to_end(key)
            return self._cmaq_cache[key]
        p = cmaq_daily_paths(self.cmaq_root, ts, GRID_NAME)["aurora_surf_npy"]
        mm = np.load(p, mmap_mode="r") if Path(p).exists() else None
        self._cmaq_cache[key] = mm
        if len(self._cmaq_cache) > max(8, self._cache_max):
            self._cmaq_cache.popitem(last=False)
        return mm

    def _flow_at(self, init: datetime):
        """Per-pollutant motion of high-PM structures between CMAQ(init-step) and
        CMAQ(init). Returns {var: (u, v, conf, valid_mask, valid_frac)} for pm2p5 and
        pm10 — the two species can move differently (haze vs dust transport). u/v in
        cells/step; conf [0,1) match sharpness; valid_mask = trackable-patch gate.
        Cached per init (shared by all leads); zeros when the previous CMAQ day is
        missing."""
        key = init.strftime("%Y%m%d%H")
        if key in self._flow_cache:
            self._flow_cache.move_to_end(key)
            return self._flow_cache[key]
        zeros = (np.zeros((H, W), np.float32), np.zeros((H, W), np.float32),
                 np.zeros((H, W), np.float32), np.zeros((H, W), np.float32), 0.0)
        out = {}
        for pi, var in enumerate(PM_VARS):
            try:
                a = np.log1p(np.clip(self._cmaq_pm_at(init - timedelta(hours=self.step_hours))[pi], 0, None))
                b = np.log1p(np.clip(self._cmaq_pm_at(init)[pi], 0, None))
                out[var] = _block_flow(a.astype(np.float32), b.astype(np.float32))
            except Exception:
                out[var] = zeros
        self._flow_cache[key] = out
        if len(self._flow_cache) > 64:
            self._flow_cache.popitem(last=False)
        return out

    # aurora_surf idx: 0 2t, 1 10u, 2 10v, 3 msl, 4 pm1, 5 pm2p5, 6 pm10,
    #                  7 tcco, 8 tc_no, 9 tcno2, 10 gtco3, 11 tcso2, 12 source_mask
    _GAS_IDX = (4, 7, 8, 9, 10, 11)
    _GAS_SCALE = (10.0, 0.1, 1e-5, 1e-3, 0.02, 5e-4)     # -> log1p(x/scale) ~ O(0-3)
    _MET_IDX = (0, 1, 2, 3)

    def _cmaq_surf_at(self, ts: datetime, idx) -> np.ndarray:
        try:
            mm = self._cmaq_mmap(ts)
            if mm is None:
                return np.zeros((len(idx), H, W), np.float32)
            sl = hour_index(ts)
            return np.stack([np.asarray(mm[sl, i], np.float32) for i in idx], axis=0)
        except Exception:
            return np.zeros((len(idx), H, W), np.float32)

    def _cmaq_pm_at(self, ts: datetime) -> np.ndarray:
        try:
            mm = self._cmaq_mmap(ts)
            if mm is None:
                return np.zeros((2, H, W), np.float32)
            sl = hour_index(ts)
            i25, i10 = self._CMAQ_SURF_PM_IDX
            return np.stack([np.asarray(mm[sl, i25], np.float32),
                             np.asarray(mm[sl, i10], np.float32)], axis=0)
        except Exception:
            return np.zeros((2, H, W), np.float32)

    # 12 CMAQ aerosol species (PM2.5 mode then PM10/coarse mode), order fixed.
    SPECIES12 = ("SO4_25", "NH4_25", "NO3_25", "ORG_25", "EC_25", "MISC_25",
                 "SO4_10", "NH4_10", "NO3_10", "ORG_10", "EC_10", "MISC_10")

    def _conc_species_day(self, ts: datetime):
        """Cached [25,12,H,W] of the 12 aerosol species (ug/m3) from conc .npz; None if missing."""
        key = _date8(ts)
        if key in self._conc_cache:
            self._conc_cache.move_to_end(key)
            return self._conc_cache[key]
        arr = None
        try:
            from plume.gridio import cmaq_daily_paths
            from plume.species import CONC_INDEX
            p = cmaq_daily_paths(self.cmaq_root, ts, GRID_NAME)["npz"]
            p = str(p)
            p_npy = (p[:-4] if p.endswith(".npz") else p) + "_sp12.npy"
            if Path(p_npy).exists():                                 # npy-first: precomputed [25,12,H,W]
                arr = np.asarray(np.load(p_npy), np.float32)
            elif Path(p).exists():                                   # fallback: decompress npz + select
                z = np.load(p, allow_pickle=True)
                idx = [CONC_INDEX[s] for s in self.SPECIES12]
                arr = np.asarray(z["conc"][:, idx, 0], np.float32)   # [25,12,H,W]
            elif not self._conc_warned:
                print(f"[warn] CMAQ conc npz missing ({key}); species channels set to 0")
                self._conc_warned = True
        except Exception as e:
            if not self._conc_warned:
                print(f"[warn] CMAQ conc read failed ({e}); species channels set to 0")
                self._conc_warned = True
            arr = None
        self._conc_cache[key] = arr
        if len(self._conc_cache) > max(4, self._cache_max // 2):
            self._conc_cache.popitem(last=False)
        return arr

    def _cmaq_misc10_at(self, ts: datetime) -> np.ndarray:
        """MISC_10 species (ug/m3); 0 if unavailable."""
        day = self._conc_species_day(ts)
        return np.zeros((H, W), np.float32) if day is None else day[hour_index(ts), 11]

    def _cmaq_species12_at(self, ts: datetime) -> np.ndarray:
        """All 12 species (ug/m3) at ts, [12,H,W]; 0 if unavailable."""
        day = self._conc_species_day(ts)
        return np.zeros((12, H, W), np.float32) if day is None else day[hour_index(ts)]

    # -- rollout support (paradigm ablation: autoregressive vs direct) -----
    def assemble_rollout_input(self, hist_rawlog: np.ndarray, hist_valid: np.ndarray,
                               target_time: datetime) -> "tuple":
        """Build (x, pm0_log) for ONE rollout step from an evolving history window.

        Mirrors the BASIC persistence config of __getitem__ (no cmaq/components/
        trend/tconv). Lead is fixed to "1 step ahead" (single-step model), so the
        lead encoding matches a model trained with max_lead_steps=1.
        hist_rawlog/hist_valid: [2, nf, H, W] (raw log1p / bool).
        """
        nf = self.nf
        hist_log = np.stack([self._std(hist_rawlog[pi], PM_VARS[pi]) for pi in range(2)])  # [2,nf,H,W]
        pm0_log = np.zeros((self.P, H, W), np.float32)
        for pi, v in enumerate(self.target_vars):
            ci = PM_VARS.index(v)
            base = np.full((H, W), self.stats[f"{v}_log_mean"], np.float32)
            for fi in range(nf):
                vm = hist_valid[ci, fi]
                if vm.any():
                    base = np.where(vm, hist_rawlog[ci, fi], base)
            pm0_log[pi] = base
        frac = 1.0   # one step ahead (single-step model: max_lead_steps==1)
        ang = 2.0 * math.pi * frac
        lead_maps = np.stack([np.full((H, W), frac, np.float32),
                              np.full((H, W), math.sin(ang), np.float32),
                              np.full((H, W), math.cos(ang), np.float32)], axis=0)
        hh = target_time.hour / 24.0
        doy = (target_time.timetuple().tm_yday - 1) / 366.0
        mo = (target_time.month - 1) / 12.0
        temporal = np.stack([
            np.full((H, W), math.sin(2 * math.pi * hh), np.float32),
            np.full((H, W), math.cos(2 * math.pi * hh), np.float32),
            np.full((H, W), math.sin(2 * math.pi * doy), np.float32),
            np.full((H, W), math.cos(2 * math.pi * doy), np.float32),
            np.full((H, W), math.sin(2 * math.pi * mo), np.float32),
            np.full((H, W), math.cos(2 * math.pi * mo), np.float32)], axis=0)
        valid_frac = hist_valid.mean(axis=1).astype(np.float32)
        x = np.concatenate([hist_log.reshape(2 * nf, H, W), valid_frac, lead_maps, temporal,
                            self.static_channels], axis=0).astype(np.float32)
        return x, pm0_log

    def real_history(self, init: datetime):
        """(hist_rawlog[2,nf,H,W], hist_valid[2,nf,H,W]) from OBS at the history offsets."""
        nf = self.nf
        hist_rawlog = np.zeros((2, nf, H, W), np.float32)
        hist_valid = np.zeros((2, nf, H, W), bool)
        for fi, off in enumerate(self.history_offsets):
            pm, m, _ = self._obs_pm_at(init + timedelta(hours=off))
            for pi, v in enumerate(PM_VARS):
                hist_rawlog[pi, fi] = np.where(m[pi], np.log1p(pm[pi]), self.stats[f"{v}_log_mean"])
                hist_valid[pi, fi] = m[pi]
        return hist_rawlog, hist_valid

    # -- introspection -----------------------------------------------------
    @property
    def hist_layout(self):
        return (2, self.nf)   # (n_pollutants in history, n_frames) for the temporal encoder

    def channel_names(self) -> List[str]:
        names: List[str] = []
        for v in PM_VARS:
            for off in self.history_offsets:
                names.append(f"{v}_log_h{off}")
        names += [f"{v}_valid_frac" for v in PM_VARS]
        if self.trend_features:
            for v in PM_VARS:
                names += [f"{v}_d_recent", f"{v}_d_day", f"{v}_hist_mean", f"{v}_hist_max"]
        names += ["lead_frac", "lead_sin", "lead_cos"]
        names += ["hod_sin", "hod_cos", "doy_sin", "doy_cos", "mon_sin", "mon_cos"]
        names += ["lat_n", "lon_n", "source_mask", "distance_n"]
        if self.use_cmaq:
            names += ["cmaq_pm2p5_log", "cmaq_pm10_log"]
        if self.causal_student:
            names += ["cmaq_pm2p5_init_log", "cmaq_pm10_init_log"]
        if getattr(self, "cmaq_history", False) and self.causal_student:
            for off in [o for o in self.history_offsets if o < 0]:
                names += [f"cmaq_pm2p5_log_h{off}", f"cmaq_pm10_log_h{off}"]
        if self.fused_init:
            names += ["fused_pm2p5_init_log", "fused_pm10_init_log",
                      "obs0h_pm2p5_mask", "obs0h_pm10_mask"]
        if self.init_species:
            sidx = getattr(self, "_species_idx", list(range(12)))
            names += [f"cmaq_{self.SPECIES12[si]}_init_log" for si in sidx]
        if getattr(self, "init_gas", False):
            names += ["init_pm1", "init_tcco", "init_tcno", "init_tcno2", "init_gtco3", "init_tcso2"]
            if getattr(self, "fuse_gas", False):
                names += [f"fusegas_{g}_mask" for g in ("co", "no2", "o3", "so2")]
        if getattr(self, "init_met", False):
            names += ["init_2t", "init_10u", "init_10v", "init_msl"]
        if getattr(self, "chem_prompt", False):
            names += ["chem_sia_pot", "chem_dust_reg", "chem_comb",
                      "chem_adv_sia", "chem_adv_dust", "chem_oxid"]
        if getattr(self, "obs_gas", False):
            names += [f"obs_{g}_locf" for g in self._OBS_GASES]
            names += [f"obs_{g}_frac" for g in self._OBS_GASES]
        if self.use_cmaq_components:
            names += ["cmaq_coarse_log", "cmaq_coarse_frac", "cmaq_misc10_log",
                      "cmaq_misc10_frac", "cmaq_pm2p5_init_log", "cmaq_pm10_init_log"]
        if self.speciated:
            names += [f"cmaq_{s}_log" for s in self.SPECIES12]
        if getattr(self, "flow_prompt", False):   # appended LAST in the per-lead x assembly
            names += [f"flow_{c}_{v}" for v in self.target_vars for c in ("u", "v")]
            names += [f"flow_{c}_{v}" for v in self.target_vars for c in ("conf", "valid")]
            names += [f"flow_adv_{v}" for v in self.target_vars]
        if getattr(self, "unc_input", False):
            names += ["unc_err_pm2p5", "unc_err_pm10", "unc_vol_pm2p5", "unc_vol_pm10"]
        if getattr(self, "unc_station_hist", False):
            names += ["stunc_bias_pm2p5", "stunc_bias_pm10",
                      "stunc_std_pm2p5", "stunc_std_pm10"]
        if getattr(self, "self_prompt", False):   # placeholders, filled by SelfPromptWrapper
            if getattr(self, "self_prompt_mode", "v2") in ("v3", "v3m", "v3u"):
                # KNOWLEDGE form: predicted-motion arrows + event-probability + tendency
                names += [f"self_{c}_{v}" for v in self.target_vars for c in ("u", "v")]
                if getattr(self, "self_prompt_mode", "v2") == "v3":
                    names += [f"self_ev_{v}" for v in self.target_vars]
                    names += [f"self_dprev_{v}" for v in self.target_vars]
                elif getattr(self, "self_prompt_mode", "v2") == "v3u":
                    # match confidence for each pollutant's predicted-motion arrows
                    names += [f"self_conf_{v}" for v in self.target_vars]
            else:
                names += [f"self_prev_{v}" for v in self.target_vars]
                names += [f"self_dprev_{v}" for v in self.target_vars]
                names += [f"self_adv_{v}" for v in self.target_vars]
        if getattr(self, "action_feedback_ch", 0):
            names += [f"actfb_{i}" for i in range(self.action_feedback_ch)]
        if getattr(self, "uncertainty_feedback", False):
            names += list(UNCFB_CHANNELS[self.uncertainty_feedback_mode])
        if getattr(self, "joint_leads", False):
            # joint mode: x is lead-independent (temporal channels are at INIT time)
            names = [n for n in names if not n.startswith("lead_")]
        return names

    @property
    def num_channels(self) -> int:
        return len(self.channel_names())
