"""Lead-conditioned DIRECT residual CNNs for East-Asia air-quality forecasting.

Two models live here:

* ``TinyWM``               - faithful reproduction of the colleague's smoke-test
                             CNN (4-step dilated stack), used as baseline D0.
* ``LeadFiLMResDilatedCNN`` - a stronger but still shape-preserving dilated
                             residual CNN with FiLM lead conditioning + an
                             ASPP-style multi-scale context block (D1+).

Both predict in log1p(ug/m3) space as a residual on top of a persistence base:

    pred_log = pm0_log + residual_log

The final regression conv is zero-initialised so that, at epoch 0, the network
output equals the persistence base (pred == pm0). All comments / names English.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from models.uncertainty import TwoComponentMDNHead, DetTwoStateHead
    from models.transport import (
        build_uncertainty_feedback, transport_uncertainty_channels)
except ImportError:                      # direct execution from models/
    from models.uncertainty import TwoComponentMDNHead, DetTwoStateHead
    from models.transport import (
        build_uncertainty_feedback, transport_uncertainty_channels)

_LOG_CLAMP = math.log1p(5000.0)

# Dust-regime gate on the init coarse fraction (PM10-PM2.5)/(PM10+1).
# SINGLE SOURCE OF TRUTH: the head's AMPLIFY gate, the object-action dust mask, the
# coarse-additive gate, the event-weight dust gate and the loss-side regime guard must
# agree -- they drifted (loss used 0.4, everything else 0.35), leaving a 0.35-0.40 band
# where the head passed AMPLIFY while the loss still penalised it. Unified at 0.35 (the
# value baked into every trained checkpoint's inference; moving it would silently change
# what existing ckpts predict).
DUST_COARSE_FRAC_THR = 0.35
DUST_GATE_SOFTNESS = 0.1


def dust_gate_from_coarse_frac(cf: "torch.Tensor",
                               thr: float = DUST_COARSE_FRAC_THR) -> "torch.Tensor":
    """Soft dust-regime gate in [0,1] from the coarse fraction.

    NB the default gate barely gates: measured over 2023 (363k obs cells) the coarse
    fraction has median 0.442, so thr=0.35 passes 68% of cells, and it does not separate
    PM10 events at all (event rate 17.55% inside the gate vs 17.39% overall -> lift 1.01;
    even thr=0.60 only reaches lift 1.21). --dust-thr exists to test tighter gates
    (0.60 ~ 22% of cells, 0.75 ~ 5%). The default stays 0.35: it is baked into every
    trained checkpoint's inference and moving it would silently change their predictions.
    """
    return torch.sigmoid((cf - float(thr)) / DUST_GATE_SOFTNESS)
_SQRT2 = math.sqrt(2.0)
# PhysChem-REPA teacher embedding dims (must match the teacher builder in the loss):
#   morphology = {future soft-event pm2p5, pm10; core-surround contrast pm2p5, pm10}
#   chemistry  = {future dust coarse-fraction gate; growth-tendency pm2p5, pm10}
REPA_MORPH_DIM = 4
REPA_CHEM_DIM = 3


# ---------------------------------------------------------------------------
# D0: faithful reproduction of the colleague's tiny dilated CNN
# ---------------------------------------------------------------------------
class TinyWM(nn.Module):
    """Colleague's tiny weather/air model.

    Identical structure (Conv-GELU stack with dilations 1,2,4,8) except:
      * proper ``__init__`` and configurable channel counts;
      * supports 1 or 2 output pollutants;
      * the final 1x1 conv is zero-initialised so it starts at persistence.
    """

    def __init__(self, cin: int, num_pollutants: int = 2, width: int = 48, drop: float = 0.0):
        super().__init__()
        ch = width
        dp = (lambda: nn.Dropout2d(drop)) if drop > 0 else (lambda: nn.Identity())
        self.body = nn.Sequential(
            nn.Conv2d(cin, ch, 3, padding=1), nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=2, dilation=2), nn.GELU(), dp(),
            nn.Conv2d(ch, ch, 3, padding=4, dilation=4), nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=8, dilation=8), nn.GELU(), dp(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.GELU(),
        )
        self.reg_head = nn.Conv2d(ch, num_pollutants, 1)
        nn.init.zeros_(self.reg_head.weight)
        nn.init.zeros_(self.reg_head.bias)

    def forward(self, x: torch.Tensor, pm0_log: torch.Tensor,
                lead_step: Optional[torch.Tensor] = None,
                return_aux: bool = False) -> Dict[str, torch.Tensor]:
        feats = self.body(x)
        residual = self.reg_head(feats)
        pred_log = pm0_log + residual
        out = {"pred_log": pred_log, "residual_log": residual}
        if return_aux:
            out["event_logits"] = None
            out["features"] = feats
        return out


# ---------------------------------------------------------------------------
# Building blocks for the improved model
# ---------------------------------------------------------------------------
def _gn(width: int) -> nn.GroupNorm:
    groups = math.gcd(8, width) if width % 8 == 0 else (4 if width % 4 == 0 else 1)
    return nn.GroupNorm(groups, width)


class SEBlock(nn.Module):
    """Lightweight squeeze-and-excitation channel attention."""

    def __init__(self, width: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, width // reduction)
        self.fc = nn.Sequential(
            nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width), nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3))            # [B, C] global average pool
        w = self.fc(w)[:, :, None, None]  # [B, C, 1, 1]
        return x * w


class FiLMResDilatedBlock(nn.Module):
    """Pre-activation dilated residual block with per-block FiLM modulation.

    out = x + res_scale * SE(conv(FiLM(act(norm(x)))))
    """

    def __init__(self, width: int, dilation: int, drop: float = 0.0,
                 use_se: bool = True, res_scale: float = 0.1):
        super().__init__()
        self.res_scale = float(res_scale)
        self.norm1 = _gn(width)
        self.act = nn.GELU()
        self.conv1 = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation)
        self.norm2 = _gn(width)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation)
        self.se = SEBlock(width) if use_se else nn.Identity()

    def forward(self, x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        y = self.act(self.norm1(x))
        # FiLM: per-channel affine conditioned on the lead embedding.
        y = y * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        y = self.conv1(y)
        y = self.act(self.norm2(y))
        y = self.drop(y)
        y = self.conv2(y)
        y = self.se(y)
        return x + self.res_scale * y


class ASPP(nn.Module):
    """Atrous spatial pyramid pooling style multi-scale context aggregator."""

    def __init__(self, width: int, dilations: Sequence[int] = (1, 2, 4, 8, 16)):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv2d(width, width, 3, padding=d, dilation=d) for d in dilations
        ])
        self.act = nn.GELU()
        self.project = nn.Conv2d(width * len(dilations), width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [self.act(b(x)) for b in self.branches]
        return self.project(torch.cat(feats, dim=1))


class TemporalConvEncoder(nn.Module):
    """Encode OBS history [B, P, T, H, W] -> [B, width, H, W] via 3D conv.

    Lets the model read the time ORDER of the -24..0h frames (and 10-step
    histories) instead of treating them as unordered channels. Pools over time.
    """

    def __init__(self, n_pollutants: int, width: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(n_pollutants, width, kernel_size=(3, 3, 3), padding=(1, 1, 1)), nn.GELU(),
            nn.Conv3d(width, width, kernel_size=(3, 3, 3), padding=(1, 1, 1)), nn.GELU(),
        )

    def forward(self, hist: torch.Tensor) -> torch.Tensor:  # [B,P,T,H,W]
        return self.net(hist).mean(dim=2)                   # [B,width,H,W]


def _bounded_residual(reg_out: torch.Tensor, pm0_log: torch.Tensor,
                      res_scales: Optional[torch.Tensor]) -> torch.Tensor:
    """pred_log = pm0_log + scale * tanh(reg_out); scale is per-pollutant learnable.

    Keeps the correction small and bounded so the dense CMAQ base structure is
    preserved (the CNN only learns an OBS bias-correction, not a free field)."""
    if res_scales is None:
        return reg_out
    return res_scales.view(1, -1, 1, 1) * torch.tanh(reg_out)


class ActionMoE(nn.Module):
    """Regime-routed mixture of ActionResidualHead experts.

    The world model chooses WHICH policy applies per cell: a learned router
    (zero-init -> uniform) softmax-blends E independent typed-action experts,
    letting e.g. a dust policy and a haze policy specialize. The blended
    action_probs stay a valid distribution, so every action regularizer and
    the feedback wrapper work unchanged."""

    def __init__(self, width: int, num_pollutants: int, scale_init: float = 0.12,
                 gated: bool = False, levels: str = "v1", n_experts: int = 2):
        super().__init__()
        self.experts = nn.ModuleList([
            ActionResidualHead(width, num_pollutants, scale_init, gated=gated, levels=levels)
            for _ in range(n_experts)])
        self.router = nn.Conv2d(width, n_experts, 1)
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)
        self.levels = self.experts[0].levels
        self.K = self.experts[0].K
        self.P = self.experts[0].P
        # loss code reads .raw/.scale for magnitude stats; expose expert-0's
        self.raw = self.experts[0].raw
        self.scale = self.experts[0].scale

    def forward(self, feats: torch.Tensor, pm0_log: Optional[torch.Tensor] = None):
        w = torch.softmax(self.router(feats), dim=1)                # [B,E,H,W]
        resid, probs = 0.0, 0.0
        for e, ex in enumerate(self.experts):
            r_e, p_e = ex(feats, pm0_log)
            resid = resid + w[:, e:e+1] * r_e
            probs = probs + w[:, e:e+1] * p_e
        return resid, probs


class ActionResidualHead(nn.Module):
    """Typed bounded corrective ACTIONS over the CMAQ physical prior.

    Instead of one free residual, predict a per-cell soft mixture over typed
    actions, each a bounded transform of the CMAQ base in log space:
        KEEP     -> 0                 (trust CMAQ)
        SUPPRESS -> -scale*sigmoid(.) (cut false alarms / shrink, down-only)
        AMPLIFY  -> +scale*sigmoid(.) (boost dust core, up-only)
        FINE     ->  scale*tanh(.)    (free small correction)
    residual = scale_p * sum_k pi_k * g_k,  |residual| <= scale_p (bounded).
    Returns (residual_log, action_probs[B,K,H,W]).  This is the "action model".
    """

    ACTIONS = ["keep", "suppress", "amplify", "fine"]
    ACTIONS_V2 = ["keep", "suppress", "amplify", "fine", "suppress_strong", "amplify_strong"]

    def __init__(self, width: int, num_pollutants: int, scale_init: float = 0.12,
                 gated: bool = False, levels: str = "v1",
                 dust_thr: float = DUST_COARSE_FRAC_THR,
                 pollutant_specific: bool = False):
        super().__init__()
        self.dust_thr = float(dust_thr)
        # pollutant_specific: give EACH pollutant its own action distribution (softmax over K)
        # instead of one shared pi broadcast to both. P0 showed PM2.5 and PM10 want opposite
        # actions (PM2.5 suppress/margin, PM10 amplify/recall); a shared pi forces one choice
        # and creates negative transfer. OFF => bit-identical to the shared-pi model.
        self.pollutant_specific = bool(pollutant_specific)
        # v2 = GRADED action ladder: the v1 {-1, 0, +1, fine} directions are refined into
        # {-1, -1/2, 0, +1/2, +1, fine} (half-strength SUPPRESS/AMPLIFY at idx 1/2, full-
        # strength *_STRONG at idx 4/5 — first four indices keep v1 semantics so the
        # action regularizers stay valid) PLUS a per-cell CONTINUOUS amplitude field
        # a in [0.5, 1.5] multiplying the mixed correction (direction x magnitude
        # factorization instead of a single fixed scale).
        # v3 = the ladder v2 CLAIMS to be. Measured on a trained v2 checkpoint, the two
        # STRONG rungs are dead: usage pi 0.0000 each, 0.01% of the correction, despite
        # having the LARGEST |g| (0.54/0.33). The cause is the parameterisation, not the
        # data: v2 gives every rung its OWN free magnitude head, so SUPPRESS spans (-0.5,0)
        # while SUPPRESS_STRONG spans (-1,0) -- a strict superset. The rungs are redundant,
        # not exclusive, and the model collapses onto the half-rungs. v3 shares ONE
        # magnitude m = sigmoid(.) per pollutant and makes each rung a FIXED multiplier of
        # it: {-1, -1/2, 0, +1/2, +1} x m (+ FINE, the free tanh rung). Now a rung is a
        # genuine choice: -m cannot be faked by the -m/2 rung. v3 is IDENTICAL to v2 at
        # init (both start at m=sigmoid(0)=0.5 -> -0.25/-0.5/...), so the A/B isolates the
        # parameterisation alone.
        self.levels = str(levels)
        self.K = 6 if self.levels in ("v2", "v3") else 4
        self.P = num_pollutants
        self.gated = bool(gated)          # chemistry-gate AMPLIFY -> AMPLIFY_DUST (dust regime only)
        gate_ch = self.K * (num_pollutants if self.pollutant_specific else 1)
        self.gate = nn.Conv2d(width, gate_ch, 1)                    # action logits (per cell)
        # v3 needs only a shared magnitude + the free FINE rung; v2/v1 need one per action.
        self.raw = nn.Conv2d(width, (2 if self.levels == "v3" else self.K) * num_pollutants, 1)
        nn.init.zeros_(self.raw.weight)
        nn.init.zeros_(self.raw.bias)
        nn.init.zeros_(self.gate.weight)
        with torch.no_grad():
            self.gate.bias.zero_()
            if self.pollutant_specific:
                # bias viewed as [K, P]; KEEP (row 0) dominant for every pollutant
                self.gate.bias.view(self.K, self.P)[0].fill_(3.0)
            else:
                self.gate.bias[0] = 3.0                             # start dominated by KEEP -> ~base
        self.scale = nn.Parameter(torch.full((num_pollutants,), float(scale_init)))
        if self.levels in ("v2", "v3"):
            self.amp_head = nn.Conv2d(width, num_pollutants, 1)    # continuous amplitude field
            nn.init.zeros_(self.amp_head.weight)
            nn.init.zeros_(self.amp_head.bias)                      # sigmoid(0)+0.5 = 1.0 = identity

    def forward(self, feats: torch.Tensor, pm0_log: Optional[torch.Tensor] = None,
                chem_logits: Optional[torch.Tensor] = None):
        B, _, Hh, Ww = feats.shape
        logits = self.gate(feats)                                   # [B,K,H,W] or [B,K*P,H,W]
        if self.pollutant_specific:
            logits = logits.view(B, self.K, self.P, Hh, Ww)         # [B,K,P,H,W]
        if chem_logits is not None:
            # CHEMISTRY ROUTES, PM SIZES. Additive per-action logit offsets computed from
            # the chemistry channels ALONE (see LeadFiLMResDilatedCNN.chem_enc), so the
            # only thing chemistry can do is re-rank WHICH action fires -- it never
            # touches the magnitudes g_k. Zero-init => exactly the un-routed model at step 0.
            logits = logits + (chem_logits.unsqueeze(2) if self.pollutant_specific else chem_logits)
        pi = torch.softmax(logits, dim=1)                           # softmax over K

        dust_gate = None
        if self.gated and pm0_log is not None and pm0_log.shape[1] >= 2:
            # dust regime from the INIT PM (leak-safe): high coarse fraction => dust.
            pm = torch.clamp(torch.expm1(torch.clamp(pm0_log[:, :2], -20.0, _LOG_CLAMP)), min=0.0)
            coarse_frac = torch.clamp(pm[:, 1] - pm[:, 0], min=0.0) / (pm[:, 1] + 1.0)  # [B,H,W]
            dust_gate = dust_gate_from_coarse_frac(coarse_frac, self.dust_thr)  # [B,H,W]

        def _dust(x):
            return x if dust_gate is None else x * dust_gate.unsqueeze(1)

        if self.levels == "v3":
            # TRUE LADDER: one shared magnitude, rungs are fixed multipliers of it.
            r = self.raw(feats).view(B, 2, self.P, Hh, Ww)
            m = torch.sigmoid(r[:, 0])                              # shared magnitude (0,1)
            parts = [torch.zeros_like(m),                           # KEEP        0
                     -0.5 * m,                                      # SUPPRESS   -m/2
                     _dust(0.5 * m),                                # AMPLIFY    +m/2 (dust-gated)
                     torch.tanh(r[:, 1]),                           # FINE (free tanh rung)
                     -m,                                            # SUPP_STRONG -m
                     _dust(m)]                                      # AMP_STRONG  +m (dust-gated)
        else:
            raw = self.raw(feats).view(B, self.K, self.P, Hh, Ww)
            amp = _dust(torch.sigmoid(raw[:, 2]))                   # AMPLIFY (up-only) [B,P,H,W]
            parts = [
                torch.zeros_like(raw[:, 0]),                        # KEEP
                -0.5 * torch.sigmoid(raw[:, 1]) if self.K == 6 else -torch.sigmoid(raw[:, 1]),  # SUPPRESS (half in v2)
                0.5 * amp if self.K == 6 else amp,                  # AMPLIFY(_DUST) (half in v2)
                torch.tanh(raw[:, 3]),                              # FINE (free)
            ]
            if self.K == 6:
                parts += [-torch.sigmoid(raw[:, 4]),                # SUPPRESS_STRONG (-1)
                          _dust(torch.sigmoid(raw[:, 5]))]          # AMPLIFY_STRONG (+1, dust-gated)
        g = torch.stack(parts, dim=1)                               # [B,K,P,H,W]
        pi_kp = pi if self.pollutant_specific else pi.unsqueeze(2)  # [B,K,P,H,W]
        mix = (pi_kp * g).sum(dim=1)                                # [B,P,H,W]
        if self.K == 6:
            mix = mix * (0.5 + torch.sigmoid(self.amp_head(feats)))  # amplitude in [0.5, 1.5]
        residual = self.scale.view(1, -1, 1, 1) * mix
        # action_probs stays [B,K,H,W] for legacy consumers (entropy reg, feedback, dumps);
        # pollutant-averaged when per-pollutant so the mixture is per-pollutant but the reported
        # distribution/regularizers are unchanged in shape.
        return residual, (pi.mean(dim=2) if self.pollutant_specific else pi)


class ObjectActionHead(nn.Module):
    """Object-level physchem actions (vs the per-cell ActionResidualHead).

    Soft object masks (event / dust / near-threshold / background) are derived from the
    INIT state (leak-safe). Features are pooled per object type into tokens; a small
    Transformer reasons across the object types; each object emits a bounded per-pollutant
    residual that is scattered back to the raster by its soft membership. Corrections are
    thus applied per OBJECT (localized to where that object type lives) rather than freely
    per cell -> naturally localized amplification/suppression, less speckle. Zero-init delta
    -> starts exactly at the base."""

    N_OBJ = 4   # event, dust, near-threshold, background

    def __init__(self, width: int, num_pollutants: int, scale_init: float = 0.2,
                 depth: int = 1, heads: int = 4,
                 dust_thr: float = DUST_COARSE_FRAC_THR):
        super().__init__()
        self.dust_thr = float(dust_thr)
        self.P = num_pollutants
        self.obj_embed = nn.Parameter(torch.randn(self.N_OBJ, width) * 0.02)
        self.tok_norm = nn.LayerNorm(width)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, 2 * width, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(depth)
        ])
        self.delta = nn.Linear(width, num_pollutants)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)                              # start at base
        self.scale = nn.Parameter(torch.full((num_pollutants,), float(scale_init)))

    def _object_masks(self, pm0_log: torch.Tensor) -> torch.Tensor:
        pm = torch.expm1(torch.clamp(pm0_log[:, :2], -20.0, _LOG_CLAMP)).clamp(min=0.0)
        pm25, pm10 = pm[:, 0], pm[:, 1]
        ev = torch.maximum(torch.sigmoid((pm25 - 35.0) / 10.0),
                           torch.sigmoid((pm10 - 80.0) / 20.0))          # exceedance object
        cf = torch.clamp(pm10 - pm25, min=0.0) / (pm10 + 1.0)
        dust = dust_gate_from_coarse_frac(cf, self.dust_thr)             # coarse/dust object
        near = torch.exp(-(((pm25 - 35.0) / 12.0).clamp(-4, 4)) ** 2)    # near-threshold band
        bg = torch.clamp(1.0 - torch.maximum(torch.maximum(ev, dust), near), min=0.0)
        return torch.stack([ev, dust, near, bg], dim=1)                  # [B,K,H,W]

    def forward(self, feats: torch.Tensor, pm0_log: torch.Tensor):
        B, C, Hh, Ww = feats.shape
        m = self._object_masks(pm0_log)                                  # [B,K,H,W]
        w = m / (m.flatten(2).sum(-1)[..., None, None] + 1e-4)           # per-object spatial weights
        tok = torch.einsum("bkhw,bchw->bkc", w, feats)                   # [B,K,C] object tokens
        tok = self.tok_norm(tok + self.obj_embed[None])
        for lyr in self.layers:
            tok = lyr(tok)
        raw = self.delta(tok)                                            # [B,K,P] object order: event,dust,near,bg
        # TYPED sign-constrained object actions (prevents broad over-amplification):
        g = torch.stack([
            torch.tanh(raw[:, 0]),                                       # event   -> FINE (free small)
            torch.sigmoid(raw[:, 1]),                                    # dust    -> AMPLIFY_DUST (up-only)
            -torch.sigmoid(raw[:, 2]),                                   # near    -> SUPPRESS_HALO (down-only)
            torch.zeros_like(raw[:, 3]),                                 # bg      -> KEEP (0)
        ], dim=1)                                                        # [B,K,P]
        delta = g * self.scale[None, None]
        assign = torch.softmax(m, dim=1)                                 # [B,K,H,W] per-cell membership
        residual = torch.einsum("bkhw,bkp->bphw", assign, delta)         # [B,P,H,W]
        return residual, None


class AFNOLite(nn.Module):
    """Lite Adaptive Fourier Neural Operator: global channel mixing in the
    Fourier domain (long-range transport) as an additive residual block."""

    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Conv2d(dim * 2, dim * 2, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(dim * 2, dim * 2, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)                               # start as identity (adds 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, Hh, Ww = x.shape
        ff = torch.fft.rfft2(x.float(), norm="ortho")              # [B,C,H,Wf] complex
        ri = torch.cat([ff.real, ff.imag], dim=1)                  # [B,2C,H,Wf]
        y = self.fc2(self.act(self.fc1(ri)))
        yr, yi = y[:, :C], y[:, C:]
        out = torch.fft.irfft2(torch.complex(yr, yi), s=(Hh, Ww), norm="ortho")
        return x + out.to(x.dtype)


class TransformerBottleneck(nn.Module):
    """Low-resolution multi-head self-attention global mixer (CNN + Transformer hybrid).

    The dilated-CNN backbone is purely LOCAL; PM at long lead is dominated by
    long-range transport across the domain. This downsamples the feature map,
    runs a few Transformer encoder layers over the low-res tokens (global
    receptive field), upsamples, and adds back as a ZERO-INITIALIZED residual
    (identity at init -> the model starts exactly as the CNN base). Position is
    injected by a depthwise conv (conditional positional encoding), so it is
    resolution-agnostic (no fixed-size position table)."""

    def __init__(self, width: int, down: int = 4, depth: int = 2, heads: int = 4,
                 mlp_ratio: float = 2.0, drop: float = 0.0):
        super().__init__()
        self.down = nn.Conv2d(width, width, down, stride=down)
        self.cpe = nn.Conv2d(width, width, 3, padding=1, groups=width)   # conditional pos-enc
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=width, nhead=heads,
                                       dim_feedforward=int(width * mlp_ratio), dropout=drop,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(depth)
        ])
        self.out = nn.Conv2d(width, width, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)                                    # identity at init

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, Hh, Ww = x.shape
        y = self.down(x)                                                 # [B,C,Hd,Wd]
        y = y + self.cpe(y)
        _, _, Hd, Wd = y.shape
        t = y.flatten(2).transpose(1, 2)                                 # [B, N, C]
        for lyr in self.layers:
            t = lyr(t)
        y = t.transpose(1, 2).reshape(B, C, Hd, Wd)
        y = F.interpolate(y, size=(Hh, Ww), mode="bilinear", align_corners=False)
        return x + self.out(y)                                           # zero-init residual


class StationGridAssim(nn.Module):
    """Learned OBS assimilation: grid feature queries cross-attend to tokens pooled
    from the OBS-informed init state (pm0_log = OBS-where-valid over CMAQ, in fused
    mode). Unlike the pixel-wise fused-init carry (which only touches observed cells),
    every grid cell can gather information from the observed state ACROSS the domain
    -- a learned spatial assimilation. Zero-init output -> identity at init. Leak-safe
    (pm0_log is init-time only; never future)."""

    def __init__(self, width: int, n_base: int = 2, q_down: int = 4, kv_down: int = 8,
                 heads: int = 4):
        super().__init__()
        self.q_down, self.kv_down = q_down, kv_down
        self.q_proj = nn.Conv2d(width, width, q_down, stride=q_down)
        self.kv_embed = nn.Conv2d(n_base + 2, width, 1)     # pooled base PM + (y,x) pos -> width
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm_q = nn.LayerNorm(width)
        self.norm_kv = nn.LayerNorm(width)
        self.out = nn.Conv2d(width, width, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)                        # identity at init

    def forward(self, feats: torch.Tensor, pm0_log: torch.Tensor) -> torch.Tensor:
        B, C, Hh, Ww = feats.shape
        q = self.q_proj(feats)
        Hq, Wq = q.shape[2:]
        qt = self.norm_q(q.flatten(2).transpose(1, 2))                   # [B,Nq,C]
        base = F.avg_pool2d(pm0_log[:, :2].float(), self.kv_down)        # [B,2,Hk,Wk] OBS-informed base
        Hk, Wk = base.shape[2:]
        ys = torch.linspace(-1, 1, Hk, device=feats.device)
        xs = torch.linspace(-1, 1, Wk, device=feats.device)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        pos = torch.stack([gy, gx])[None].expand(B, -1, -1, -1).to(base.dtype)
        kv = self.kv_embed(torch.cat([base, pos], dim=1))                # [B,C,Hk,Wk]
        kvt = self.norm_kv(kv.flatten(2).transpose(1, 2))                # [B,Nk,C]
        a, _ = self.attn(qt, kvt.to(qt.dtype), kvt.to(qt.dtype))
        a = a.transpose(1, 2).reshape(B, C, Hq, Wq)
        a = F.interpolate(a, size=(Hh, Ww), mode="bilinear", align_corners=False)
        return feats + self.out(a)                                       # zero-init residual


class FineCoarseInteract(nn.Module):
    """Gated low-res cross-talk between the FINE (PM2.5) and COARSE (dust) feature branches.

    PM2.5 and PM10 are not independent: PM10 = PM2.5(fine) + coarse. The fine branch (haze /
    secondary aerosol) and coarse branch (dust / soil) should exchange context, but mixing
    full-resolution features risks confusing dust with fine haze. So each branch attends,
    at 1/pool resolution (pooled tokens only — NO full-grid attention), to a pooled summary
    of the OTHER branch, producing a small refinement that is upsampled and added through a
    ZERO-INIT projection scaled by a learnable per-branch alpha (init 0 -> identity at start;
    interaction opens only as far as it helps). Cheap: attention is on pool*pool tokens.
    """

    def __init__(self, width: int, pool: int = 4, heads: int = 4):
        super().__init__()
        self.proj_f = nn.Conv2d(width, width, 1)
        self.proj_c = nn.Conv2d(width, width, 1)
        self.pool = nn.AdaptiveAvgPool2d(pool)
        self.attn_f = nn.MultiheadAttention(width, heads, batch_first=True)
        self.attn_c = nn.MultiheadAttention(width, heads, batch_first=True)
        self.out_f = nn.Conv2d(width, width, 1)
        self.out_c = nn.Conv2d(width, width, 1)
        for m in (self.out_f, self.out_c):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.alpha_f = nn.Parameter(torch.zeros(1))
        self.alpha_c = nn.Parameter(torch.zeros(1))

    def forward(self, feats: torch.Tensor):
        B, C, H, W = feats.shape
        zf, zc = self.proj_f(feats), self.proj_c(feats)
        tf = self.pool(zf).flatten(2).transpose(1, 2)          # [B, P*P, C] fine tokens
        tc = self.pool(zc).flatten(2).transpose(1, 2)          # [B, P*P, C] coarse tokens
        p = tf.shape[1]
        side = int(round(p ** 0.5))
        # fine queries attend to coarse context (and vice versa); both at pooled resolution
        af, _ = self.attn_f(tf, tc, tc)                        # [B, P*P, C]
        ac, _ = self.attn_c(tc, tf, tf)
        af = af.transpose(1, 2).reshape(B, C, side, side)
        ac = ac.transpose(1, 2).reshape(B, C, side, side)
        af = F.interpolate(af, size=(H, W), mode="bilinear", align_corners=False)
        ac = F.interpolate(ac, size=(H, W), mode="bilinear", align_corners=False)
        feats_f = feats + self.alpha_f * self.out_f(af)
        feats_c = feats + self.alpha_c * self.out_c(ac)
        return feats_f, feats_c


class LeadFiLMResDilatedCNN(nn.Module):
    """Shape-preserving dilated residual CNN with FiLM lead conditioning.

    Inputs
      x         : [B, C, H, W]  standardised input channels
      pm0_log   : [B, P, H, W]  log1p persistence base (un-standardised)
      lead_step : [B]           integer lead step in 1..max_lead_steps

    Output dict: pred_log, residual_log, event_logits (optional), features.
    """

    def __init__(self, cin: int, num_pollutants: int = 2, width: int = 64,
                 n_blocks: int = 9,
                 feedback_inject: str = "input",
                 fbinj_idx: Optional[Sequence[int]] = None,
                 dilations: Sequence[int] = (1, 2, 4, 8, 16, 8, 4, 2, 1),
                 drop: float = 0.05, max_lead_steps: int = 20,
                 use_se: bool = True, use_aspp: bool = True,
                 event_head: bool = True, res_scale: float = 0.1,
                 bounded_residual: bool = False, residual_scale_init: float = 0.07,
                 temporal_encoder: str = "none", hist_layout: Optional[Sequence[int]] = None,
                 action_head: bool = False, action_scale_init: float = 0.12,
                 action_gated: bool = False, action_pollutant_specific: bool = False,
                 physchem_repa: bool = False,
                 global_mixer: str = "none", object_action: bool = False,
                 fine_coarse_head: bool = False, fine_coarse_interact: bool = False,
                 event_bias: bool = False, event_dual: bool = False,
                 action_levels: str = "v1", world_state: bool = False,
                 action_moe: int = 0, film_extra_dim: int = 0,
                 cond_branch: str = "none", cond_idx=None, cond_inject: str = "std",
                 cond_lead_gate: bool = False, cond_head_split: bool = False,
                 cond_xattn: bool = False,
                 chem_gate: bool = False, chem_idx=None, chem_route: bool = False,
                 chem_gate_width: int = 32,
                 dust_thr: float = DUST_COARSE_FRAC_THR,
                 speciated: bool = False, n_species: int = 12,
                 quantile_head: bool = False,
                 quantile_levels: Sequence[float] = (0.25, 0.75, 0.9),
                 coarse_additive: bool = False, coarse_gate_kernel: int = 63,
                 joint_decode: bool = False,
                 unc_mdn: bool = False, mdn_pi_init: float = 0.10,
                 det_two_state: bool = False,
                 mdn_delta_init: float = 0.50, mdn_kappa_init: float = 0.4,
                 mdn_margin_free: bool = False, mdn_faithful: bool = False,
                 mdn_mean_preserving: bool = False, mdn_decision: str = "margin",
                 margin_station_gate: bool = False, margin_station_kappa: bool = False,
                 station_idx=None,
                 thresholds: Optional[Sequence[float]] = None):
        super().__init__()
        if len(dilations) != n_blocks:
            # Tile / trim the dilation schedule to match the requested depth.
            base = list(dilations)
            dilations = [base[i % len(base)] for i in range(n_blocks)]
        self.max_lead_steps = int(max_lead_steps)
        self.num_pollutants = int(num_pollutants)
        self.speciated = bool(speciated)
        self.n_species = int(n_species)
        out_ch = self.n_species if self.speciated else num_pollutants
        # Fine-Coarse factorized head: predict PM2.5 (fine) and coarse (PM10-PM2.5)
        # branches separately and recompose PM10 = PM2.5 + coarse (structural PM10>=PM2.5,
        # coarse>=0). Mutually exclusive with the action/object heads.
        self.fine_coarse_head = bool(fine_coarse_head) and not self.speciated
        self.object_action = bool(object_action) and not self.speciated and not self.fine_coarse_head
        self.use_action_head = ((bool(action_head) or self.object_action)
                                and not self.speciated and not self.fine_coarse_head)
        self.bounded_residual = bool(bounded_residual)
        # learnable correction scale (per output channel) in bounded mode
        self.res_scales = (nn.Parameter(torch.full((out_ch,), float(residual_scale_init)))
                           if bounded_residual else None)
        # optional temporal encoder over the leading P*T history channels of x
        self.temporal_encoder = temporal_encoder
        self.hist_layout = tuple(hist_layout) if hist_layout else None  # (P_hist, n_frames)
        if temporal_encoder == "tconv":
            assert self.hist_layout is not None, "tconv needs hist_layout=(P,nf)"
            self.tenc = TemporalConvEncoder(self.hist_layout[0], width)

        # ---- flow ControlNet side-branch (ported from the fc37/fc44 line) ----
        # Flow channels are SPLIT OUT of the trunk input, encoded by a side branch and
        # re-injected via zero-init 1x1 convs at several depths. Every injection is
        # identity-at-init, so enabling the branch cannot hurt a converged trunk; the
        # model learns how much motion evidence to admit, per lead.
        self.cond_branch = cond_branch if (cond_branch != "none" and cond_idx) else "none"
        if self.cond_branch != "none":
            ci = [int(i) for i in cond_idx]
            trunk_idx = [i for i in range(cin) if i not in set(ci)]
            self.register_buffer("cond_ch_idx", torch.tensor(ci, dtype=torch.long))
            self.register_buffer("trunk_ch_idx", torch.tensor(trunk_idx, dtype=torch.long))
            cin = len(trunk_idx)                      # trunk sees the rest
            self.cond_enc = nn.Sequential(
                nn.Conv2d(len(ci), width, 3, padding=1), _gn(width), nn.GELU(),
                nn.Conv2d(width, width, 3, padding=1), _gn(width), nn.GELU())
            self.cond_inject = cond_inject
            self.cond_zero_stem = nn.Conv2d(width, width, 1)
            self.cond_zero_mid = nn.Conv2d(width, width, 1)
            zs = [self.cond_zero_stem, self.cond_zero_mid]
            self.cond_head_split = False
            if cond_inject == "deep":
                self.cond_zero_late = nn.Conv2d(width, width, 1)
                zs += [self.cond_zero_late]
                # per-pollutant pre-head injection: PM10 can accept motion content at
                # the head while PM2.5 declines it (a shared injection trades KR-PM2.5
                # recall for KR-PM10 recall).
                self.cond_head_split = bool(cond_head_split) and num_pollutants == 2
                if self.cond_head_split:
                    self.cond_zero_head25 = nn.Conv2d(width, width, 1)
                    self.cond_zero_head10 = nn.Conv2d(width, width, 1)
                    zs += [self.cond_zero_head25, self.cond_zero_head10]
                else:
                    self.cond_zero_head = nn.Conv2d(width, width, 1)
                    zs += [self.cond_zero_head]
            elif cond_inject != "std":
                raise ValueError(f"unknown cond_inject: {cond_inject}")
            for z in zs:
                nn.init.zeros_(z.weight); nn.init.zeros_(z.bias)
            self.cond_lead_gate = bool(cond_lead_gate)
            if self.cond_lead_gate:
                # motion trust decays with lead: each injection point gets a scalar gate
                # 1 + tanh(zero-init Linear(lead)) -> exactly 1 at init.
                self.cond_gate = nn.Linear(3, len(zs))
                nn.init.zeros_(self.cond_gate.weight); nn.init.zeros_(self.cond_gate.bias)
            self.cond_xattn = bool(cond_xattn)
            if self.cond_xattn:
                # fine queries (stride 2) attend to coarse keys/values (stride 8) built
                # from trunk+cond -> any pixel can FETCH upwind evidence globally.
                hd = 64
                self.xat_q = nn.Conv2d(width, hd, 1)
                self.xat_k = nn.Conv2d(width, hd, 1)
                self.xat_v = nn.Conv2d(width, width, 1)
                self.xat_out = nn.Conv2d(width, width, 1)
                self.xat_gate = nn.Linear(3, 1)
                for m in (self.xat_out, self.xat_gate):
                    nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
                self.xat_scale = hd ** -0.5
        else:
            self.cond_inject = "std"; self.cond_head_split = False
            self.cond_lead_gate = False; self.cond_xattn = False

        self.dust_thr = float(dust_thr)   # one value for every dust gate in this model

        # ---- CHEMISTRY AS A ROUTER (not an additive input) ------------------------
        # Measured (tools/eval/action_evidence_attrib.py, fc48): shuffling all 18 chem
        # channels moves the action distribution by KL 0.003 / 1.4% argmax flips and costs
        # 0.2 F1 -- LESS than the lat/lon/calendar control. As a concatenated input,
        # chemistry is redundant given the PM init field, so "chemistry-guided actions" is
        # not a claim the model earns. Here chemistry instead feeds a dedicated encoder
        # whose ONLY output is a per-action logit offset: it decides WHICH action fires,
        # never how large it is. chem_route additionally blanks the chem channels in the
        # trunk, so the router is the sole path chemistry has -- making the attribution
        # test decisive instead of confounded by the trunk's redundant copy.
        _chi = [int(i) for i in (chem_idx or [])]
        self.chem_gate = bool(chem_gate) and len(_chi) > 0
        self.chem_route = bool(chem_route) and self.chem_gate
        if self.chem_gate:
            self.register_buffer("chem_ch_idx", torch.tensor(_chi, dtype=torch.long))
            _K = 6 if action_levels == "v2" else 4
            _cw = int(chem_gate_width)
            self.chem_enc = nn.Sequential(
                nn.Conv2d(len(_chi), _cw, 3, padding=1), _gn(_cw), nn.GELU(),
                nn.Conv2d(_cw, _cw, 3, padding=1), _gn(_cw), nn.GELU())
            self.chem_route_head = nn.Conv2d(_cw, _K, 1)  # zero-init => un-routed at step 0
            nn.init.zeros_(self.chem_route_head.weight)
            nn.init.zeros_(self.chem_route_head.bias)

        self.stem = nn.Sequential(nn.Conv2d(cin, width, 3, padding=1), _gn(width), nn.GELU())

        # Lead embedding -> per-block (gamma, beta) FiLM parameters.
        # film_extra_dim > 0: DECISION-CONDITIONED FiLM — pooled summaries of the
        # previous lead's decisions join the lead encoding, so the network's whole
        # computation (not just its input pixels) is modulated by its prior actions.
        self.film_extra_dim = int(film_extra_dim)
        self.lead_mlp = nn.Sequential(
            nn.Linear(3 + self.film_extra_dim, 64), nn.GELU(),
            nn.Linear(64, 2 * width * n_blocks)
        )
        self.width = width
        self.n_blocks = n_blocks

        # DEEP feedback injection (ControlNet-style, like the flow ctrl branch):
        # the transferred decision/uncertainty channels are re-injected at the stem
        # and at mid-depth through zero-init 1x1 convs, so the synoptic-scale blocks
        # see them directly instead of only through 12 dilated blocks of mixing.
        # Identity at init; the input-channel path stays as-is.
        self.feedback_inject = str(feedback_inject)
        self.fbinj_idx = list(fbinj_idx) if fbinj_idx else None
        if self.feedback_inject == "deep" and self.fbinj_idx:
            nfb = len(self.fbinj_idx)
            self.fbinj_stem = nn.Conv2d(nfb, width, 1)
            self.fbinj_mid = nn.Conv2d(nfb, width, 1)
            for c_ in (self.fbinj_stem, self.fbinj_mid):
                nn.init.zeros_(c_.weight); nn.init.zeros_(c_.bias)
            self.register_buffer("fbinj_idx_t", torch.tensor(self.fbinj_idx,
                                                             dtype=torch.long),
                                 persistent=False)
        self.blocks = nn.ModuleList([
            FiLMResDilatedBlock(width, d, drop=drop, use_se=use_se, res_scale=res_scale)
            for d in dilations
        ])
        # optional global mixer (long-range transport) after the local dilated stack;
        # both variants are zero-init additive residuals -> identity at init.
        self.global_mixer = global_mixer
        if global_mixer == "attn":
            self.gmix = TransformerBottleneck(width)
        elif global_mixer == "afno":
            self.gmix = AFNOLite(width)
        elif global_mixer == "station":
            self.gmix = StationGridAssim(width, n_base=num_pollutants)
        else:
            self.gmix = None
        self.aspp = ASPP(width) if use_aspp else nn.Identity()
        self.post_norm = _gn(width)
        self.post_act = nn.GELU()

        self.reg_head = nn.Conv2d(width, out_ch, 1)
        nn.init.zeros_(self.reg_head.weight)
        nn.init.zeros_(self.reg_head.bias)
        if self.fine_coarse_head:
            self.head_fine = nn.Conv2d(width, 1, 1)     # PM2.5 (fine) bounded log-residual
            self.head_coarse = nn.Conv2d(width, 1, 1)   # coarse (PM10-PM2.5) bounded log-residual
            for h in (self.head_fine, self.head_coarse):
                nn.init.zeros_(h.weight); nn.init.zeros_(h.bias)     # identity at init
            self.fc_scale_fine = nn.Parameter(torch.tensor(float(residual_scale_init or 0.3)))
            self.fc_scale_coarse = nn.Parameter(torch.tensor(0.5))   # coarse/dust needs more range
            # ADDITIVE coarse branch: the multiplicative log-residual can only SCALE the
            # init coarse (x0.6..1.65) and cannot create dust where coarse_init~0 (Korea
            # before arrival). The additive term can, but is gated by an UPSTREAM dust
            # gate (neighborhood max of init coarse-fraction): dust must already exist
            # somewhere within transport range at init. Leak-safe; ~0 at init (scale
            # softplus(-3)~0.05).
            self.coarse_additive = bool(coarse_additive)
            if self.coarse_additive:
                self.head_coarse_add = nn.Conv2d(width, 1, 1)
                nn.init.zeros_(self.head_coarse_add.weight)
                nn.init.zeros_(self.head_coarse_add.bias)
                self.fc_add_scale_raw = nn.Parameter(torch.tensor(-3.0))
                self.coarse_gate_kernel = int(coarse_gate_kernel)
            # optional fine<->coarse feature interaction (pollutant coupling; identity at init)
            self.fc_interact = FineCoarseInteract(width) if fine_coarse_interact else None
            self.action = None
        elif self.object_action:
            self.action = ObjectActionHead(width, num_pollutants, scale_init=action_scale_init,
                                           dust_thr=self.dust_thr)
        elif self.use_action_head and int(action_moe) >= 2:
            self.action = ActionMoE(width, num_pollutants, action_scale_init,
                                    gated=bool(action_gated), levels=action_levels,
                                    n_experts=int(action_moe))
        elif self.use_action_head:
            self.action = ActionResidualHead(width, num_pollutants, action_scale_init,
                                             gated=bool(action_gated),
                                             levels=action_levels, dust_thr=self.dust_thr,
                                             pollutant_specific=bool(action_pollutant_specific))
        else:
            self.action = None
        if self.chem_gate and not isinstance(self.action, ActionResidualHead):
            # fail loudly: only ActionResidualHead consumes chem_logits, and a silently
            # ignored router would look like "chemistry does not help".
            raise ValueError("chem_gate requires the plain action head "
                             f"(got {type(self.action).__name__}); "
                             "it is unsupported with object_action / action_moe")

        self.event_head = nn.Conv2d(width, num_pollutants, 1) if event_head else None
        # WORLD-STATE head: compact learned latent belief (8ch, tanh, zero-init) carried
        # across leads by ActionFeedbackWrapper(mode="world"): advected along the flow and
        # fed back as input — a learned generalization of hand-designed decision summaries.
        self.world_state_head = None
        if world_state:
            self.world_state_head = nn.Conv2d(width, 8, 1)
            nn.init.zeros_(self.world_state_head.weight)
            nn.init.zeros_(self.world_state_head.bias)
            # aux decoder: the latent must be DECODABLE into the event field (trained on
            # the refine pass — the draft pass is no-grad, so without this the zero-init
            # state head would never receive gradient and stay all-zero forever).
            self.ws_decoder = nn.Conv2d(8, num_pollutants, 1)
        # 18B differentiable calibration: learned POSITION bias map (regions are fixed on
        # the grid -> positional bias captures region base rates, e.g. the KR underfire)
        # + per-LEAD scalar bias per pollutant. Zero-init (identity at start).
        self.event_bias = bool(event_bias) and event_head
        if self.event_bias:
            self.ev_pos_bias = nn.Parameter(torch.zeros(num_pollutants, 117, 222))
            self.ev_lead_bias = nn.Embedding(int(max_lead_steps) + 1, num_pollutants)
            nn.init.zeros_(self.ev_lead_bias.weight)
        # 18A dual event head: a second (specialist) head blended through a learned
        # POSITION gate — the gate can converge to the KR region so the specialist owns
        # the KR decision boundary a single conv could not calibrate. gate init -4 ->
        # sigmoid ~0.018 = near-identity at start.
        self.event_dual = bool(event_dual) and event_head
        if self.event_dual:
            self.event_head2 = nn.Conv2d(width, num_pollutants, 1)
            self.ev_gate = nn.Parameter(torch.full((num_pollutants, 117, 222), -4.0))

        # Multi-quantile head: predict LOWER (q<0.5) and UPPER (q>0.5) quantiles as
        # monotone offsets around the main prediction (q50). q25 = fire only when even
        # the low quantile crosses the threshold (precision/FAR control); q90 = recall-
        # heavy dust-warning frontier. Monotone by construction (cumulative softplus);
        # ~identity at init (per-pollutant scale softplus(-3)~0.05). Direct paradigm ->
        # no autoregressive collapse path for the extra quantiles.
        self.q_levels = tuple(sorted(quantile_levels)) if quantile_head else ()
        if self.q_levels:
            assert all(abs(t - 0.5) > 1e-6 for t in self.q_levels), "q50 is the main pred"
            self.q_deltas = nn.Conv2d(width, len(self.q_levels) * num_pollutants, 1)
            nn.init.zeros_(self.q_deltas.weight)
            nn.init.zeros_(self.q_deltas.bias)
            self.q_scale_raw = nn.Parameter(torch.full((num_pollutants,), -3.0))

        # 2-COMPONENT MIXTURE head + between-mode decision margin (ported from the
        # fc57 line). The predictive density on event-candidate cells is BIMODAL
        # (plume arrives ~thr+, or it doesn't ~background); a single Gaussian smears
        # the between-mode mass into flat noise -- measured there as a CALIBRATED
        # sigma with ev/nonev ~0.9, useless as a margin (fc54: 64.55, BELOW its own
        # baseline). What paid was the decision axis:
        #     pred = mixture_mean + kappa(lead) * sqrt(pi(1-pi)) * delta
        # i.e. a bet sized by the BETWEEN-MODE std -- the variance term a single
        # Gaussian cannot represent (fc55 65.38 -> fc57 65.54 vs fc44 ~65.0).
        #   pi    = event-mode weight (sigmoid, init 0.10)
        #   mu2   = mu1 + softplus(delta): upper mode by construction (no swap collapse)
        #   ls1/2 = within-mode log-sigmas (init e^-1.2 ~ 0.30)
        #   kappa = softplus => BUY-ONLY. A free kappa drifts negative and sells recall
        #           (measured there as -1.7 KR25); softplus forbids selling structurally.
        # NOT identity at init: the margin fires from step 0 so delta/pi get gradient
        # immediately (deliberate -- the bootstrap cut in the source line).
# `mdn_decision` selects which of the two measured regimes this head runs in:
        #   "margin" = the fc57 decision axis (see above). mean_preserving=False,
        #              faithful=False. This is the variant that PAID upstream.
        #   "none"   = calibrated distribution branch only; pred_log is untouched.
        #              Pair with mean_preserving=True + faithful=True. Upstream this
        #              is the "aux" regime: fc57_cdf_aux (+Brier) = 65.64 vs fc57
        #              65.54, i.e. calibration on TOP of the margin is worth ~+0.1,
        #              and the ledger's verdict is that uncertainty's real value here
        #              is "calibration + KR-recall redistribution", not EA F1.
        # NOTE the init hyperparameters are FRAGILE upstream: pi 0.10->0.20 = 63.71,
        # delta 0.50->0.80 = 63.63, kappa 0.40->0.70 = 63.09 (vs 65.54). Do not
        # retune these casually.
        self.unc_mdn = bool(unc_mdn)
        self.det_two_state = bool(det_two_state)
        self.mdn_margin_free = bool(mdn_margin_free)
        self.mdn_decision = str(mdn_decision)
        if self.det_two_state:
            assert not self.unc_mdn, "det_two_state and unc_mdn are mutually exclusive"
            assert not (self.speciated or self.fine_coarse_head or self.object_action
                        or self.q_levels), "det_two_state composes on the action-head path only"
            self.det_head = DetTwoStateHead(width=width, num_pollutants=num_pollutants,
                                            pi_init=mdn_pi_init, delta_init=mdn_delta_init)
        if self.unc_mdn:
            assert not (self.speciated or self.fine_coarse_head or self.object_action
                        or self.q_levels), \
                "unc_mdn composes on the standard/action head path only"
            if self.mdn_decision not in ("margin", "none"):
                raise ValueError(f"mdn_decision: {self.mdn_decision}")
            self.mdn_head = TwoComponentMDNHead(
                width=width, num_pollutants=num_pollutants,
                pi_init=mdn_pi_init, delta_init=mdn_delta_init,
                faithful=mdn_faithful, mean_preserving=mdn_mean_preserving)
            if self.mdn_decision == "margin":
                # per-pollutant, lead-conditioned kappa on the raw 3-vector lead
                # features. Per-pollutant matters here: EA PM2.5 over-fires (recall 76
                # / prec 58) while KR PM10 under-fires (recall 27 / prec 48), so kappa
                # must be free to learn ~0 for one pollutant and >0 for the other.
                # E1/E3 station-aware decision margin.
                # The mixture sigma is supervised ONLY where observations exist (the NLL
                # shares the huber's valid mask) -- i.e. on ~2.4% of cells. So the margin
                # it drives is trustworthy exactly there and extrapolated everywhere else.
                #   E1 (gate)  : apply the margin only on observed cells.
                #   E3 (kappa) : let the margin scale read the local station evidence
                #                (obs-presence / density / distance) as well as the lead.
                self.margin_station_gate = bool(margin_station_gate)
                self.margin_station_kappa = bool(margin_station_kappa)
                if station_idx:
                    self.register_buffer("station_ch_idx",
                                         torch.tensor([int(i) for i in station_idx],
                                                      dtype=torch.long))
                if self.margin_station_kappa:
                    assert station_idx, "margin_station_kappa needs station_idx"
                    # kappa(lead, station-evidence): 1x1 conv over [lf3 broadcast | station ch]
                    self.unc_kappa_st = nn.Conv2d(3 + len(station_idx), num_pollutants, 1)
                    nn.init.zeros_(self.unc_kappa_st.weight)
                self.unc_kappa = nn.Linear(3, num_pollutants)
                nn.init.zeros_(self.unc_kappa.weight)
                k0 = max(float(mdn_kappa_init), 1e-3)
                nn.init.constant_(self.unc_kappa.bias, math.log(math.expm1(k0)))
                if self.margin_station_kappa:
                    # identical start to the lead-only kappa: softplus(bias) == k0
                    nn.init.constant_(self.unc_kappa_st.bias, math.log(math.expm1(k0)))
            # log1p-space exceedance thresholds. Required for p_exceed, which the
            # Brier loss and the mdn5/mdn7 feedback modes consume.
            if thresholds is None:
                raise ValueError("unc_mdn requires thresholds (log1p exceedance taus)")
            if len(thresholds) != num_pollutants:
                raise ValueError(f"thresholds must match num_pollutants: "
                                 f"{len(thresholds)} != {num_pollutants}")
            self.register_buffer("mdn_thresholds_log", torch.log1p(
                torch.tensor(list(thresholds), dtype=torch.float32)))

        # JOINT-LEAD decode: run the (lead-independent) trunk ONCE, then decode every
        # lead with a light per-lead FiLM decoder (2 dilated blocks + the shared head).
        # ~T x cheaper than T separate full passes, and the joint output enables a
        # cross-lead consistency loss on event flicker (a FP class per-lead training
        # cannot even see). Trunk FiLM is disabled (zero gamma/beta = plain blocks).
        self.joint_decode = bool(joint_decode)
        if self.joint_decode:
            self.dec_blocks = nn.ModuleList([
                FiLMResDilatedBlock(width, d, drop=drop, use_se=use_se, res_scale=res_scale)
                for d in (1, 2)
            ])
            self.dec_lead_mlp = nn.Sequential(
                nn.Linear(3, 64), nn.GELU(), nn.Linear(64, 2 * width * 2))

        # PhysChem-REPA projection heads: align the shared hidden feature to physical
        # (morphology) and chemical-regime teacher representations. Trained-only aux heads;
        # never used at inference (computed only under self.training) and never fed back.
        if physchem_repa:
            self.repa_morph = nn.Conv2d(width, REPA_MORPH_DIM, 1)   # future event/contrast morphology
            self.repa_chem = nn.Conv2d(width, REPA_CHEM_DIM, 1)     # dust/tendency chemistry regime
        else:
            self.repa_morph = self.repa_chem = None

    def _lead_features(self, lead_step: torch.Tensor) -> torch.Tensor:
        ls = lead_step.to(torch.float32)
        frac = ls / float(self.max_lead_steps)
        ang = 2.0 * math.pi * frac
        return torch.stack([frac, torch.sin(ang), torch.cos(ang)], dim=1)  # [B, 3]

    def _forward_joint(self, x: torch.Tensor, pm0_log: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Trunk once -> per-lead FiLM decoder for ALL leads. Returns
        pred_log_joint / residual_log_joint [B,T,P,H,W] (+ lead-1 aliases)."""
        B, _, Hh, Ww = x.shape
        feats = self.stem(x)
        if self.temporal_encoder == "tconv":
            P, nf = self.hist_layout
            feats = feats + self.tenc(x[:, :P * nf].view(B, P, nf, Hh, Ww))
        zg = torch.zeros(B, self.width, device=x.device, dtype=feats.dtype)
        for blk in self.blocks:                       # trunk WITHOUT lead conditioning
            feats = blk(feats, zg, zg)
        if self.gmix is not None:
            feats = self.gmix(feats, pm0_log) if self.global_mixer == "station" else self.gmix(feats)
        feats = self.aspp(feats)
        feats = self.post_act(self.post_norm(feats))
        T = self.max_lead_steps
        # fine-coarse decode in joint mode: init decomposition computed ONCE, the per-lead
        # decoder feats drive fine/coarse residuals per lead (same structural PM10 =
        # PM2.5 + coarse guarantee as the per-lead path).
        fc = self.fine_coarse_head
        if fc:
            pm25_init = torch.expm1(torch.clamp(pm0_log[:, 0], -20.0, _LOG_CLAMP)).clamp(min=0.0)
            pm10_init = torch.expm1(torch.clamp(pm0_log[:, 1], -20.0, _LOG_CLAMP)).clamp(min=0.0)
            coarse_init_log = torch.log1p(torch.clamp(pm10_init - pm25_init, min=0.0))
            gate = None
            if getattr(self, "coarse_additive", False):
                cf_init = torch.clamp(pm10_init - pm25_init, min=0.0) / (pm10_init + 1.0)
                k = self.coarse_gate_kernel
                nb = F.max_pool2d(cf_init.unsqueeze(1), k, stride=1, padding=k // 2).squeeze(1)
                gate = torch.sigmoid((nb - 0.35) / 0.1)
        preds, resids, coarses = [], [], []
        for t in range(1, T + 1):
            lf = self._lead_features(torch.full((B,), t, device=x.device))
            film = self.dec_lead_mlp(lf).view(B, 2, 2, self.width)
            d = feats
            for i, blk in enumerate(self.dec_blocks):
                d = blk(d, film[:, i, 0], film[:, i, 1])
            if fc:
                r_f = self.fc_scale_fine * torch.tanh(self.head_fine(d)[:, 0])
                r_c = self.fc_scale_coarse * torch.tanh(self.head_coarse(d)[:, 0])
                pm25 = torch.expm1(torch.clamp(pm0_log[:, 0] + r_f, -20.0, _LOG_CLAMP)).clamp(min=0.0)
                coarse = torch.expm1(torch.clamp(coarse_init_log + r_c, -20.0, _LOG_CLAMP)).clamp(min=0.0)
                if gate is not None:
                    coarse = coarse + (F.softplus(self.head_coarse_add(d)[:, 0])
                                       * F.softplus(self.fc_add_scale_raw) * gate)
                p = torch.log1p(torch.stack([pm25, pm25 + coarse], dim=1))
                preds.append(p)
                resids.append(p - pm0_log[:, :2])
                coarses.append(coarse)
            else:
                r = _bounded_residual(self.reg_head(d), pm0_log, self.res_scales)
                resids.append(r)
                preds.append(pm0_log + r)
        pred_log = torch.stack(preds, dim=1)          # [B,T,P,H,W]
        residual = torch.stack(resids, dim=1)
        return {"pred_log_joint": pred_log, "residual_log_joint": residual,
                "coarse_pred_joint": torch.stack(coarses, dim=1) if fc else None,  # [B,T,H,W]
                "pred_log": preds[0], "residual_log": resids[0],
                "event_logits": None, "action_probs": None}

    def forward(self, x: torch.Tensor, pm0_log: torch.Tensor,
                lead_step: torch.Tensor,
                return_aux: bool = False,
                film_extra: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        if self.joint_decode:
            return self._forward_joint(x, pm0_log)
        B, _, Hh, Ww = x.shape
        x_full = x                 # keep the pre-split input: station/margin channel
                                   # indices are resolved against the FULL channel list
        chem_logits = None
        if getattr(self, "chem_gate", False):
            chem_logits = self.chem_route_head(self.chem_enc(
                x_full.index_select(1, self.chem_ch_idx)))
            if self.chem_route:
                # blank chemistry in the trunk: the router becomes its ONLY path.
                x = x.clone()
                x[:, self.chem_ch_idx] = 0.0
        cond = None
        if self.cond_branch != "none":
            # split: flow channels feed the side encoder, trunk sees the rest
            cond = self.cond_enc(x.index_select(1, self.cond_ch_idx))
            x = x.index_select(1, self.trunk_ch_idx)
        lf = self._lead_features(lead_step)               # [B, 3]
        cg = (1.0 + torch.tanh(self.cond_gate(lf))) if (cond is not None
                                                        and self.cond_lead_gate) else None
        def _g(k):
            return 1.0 if cg is None else cg[:, k].view(B, 1, 1, 1)

        feats = self.stem(x)
        if getattr(self, "fbinj_idx", None) and self.feedback_inject == "deep":
            _fbch = x.index_select(1, self.fbinj_idx_t)
            feats = feats + self.fbinj_stem(_fbch)              # zero-init: identity at start
        if cond is not None:
            feats = feats + _g(0) * self.cond_zero_stem(cond)   # zero-init: identity at start

        if self.temporal_encoder == "tconv":
            P, nf = self.hist_layout
            hist = x[:, :P * nf].view(B, P, nf, Hh, Ww)    # [B,P,T,H,W]
            feats = feats + self.tenc(hist)

        lf3 = lf                                          # raw 3-vector: unc_kappa input
        if self.film_extra_dim > 0:
            fe = (film_extra if film_extra is not None
                  else torch.zeros(lf.shape[0], self.film_extra_dim,
                                   device=lf.device, dtype=lf.dtype))
            lf = torch.cat([lf, fe.to(lf.dtype)], dim=1)
        film = self.lead_mlp(lf)                           # [B, 2*width*n_blocks]
        film = film.view(B, self.n_blocks, 2, self.width)
        gammas, betas = film[:, :, 0, :], film[:, :, 1, :]

        for i, blk in enumerate(self.blocks):
            feats = blk(feats, gammas[:, i, :], betas[:, i, :])
            if (getattr(self, "fbinj_idx", None) and self.feedback_inject == "deep"
                    and i == self.n_blocks // 2 - 1):
                feats = feats + self.fbinj_mid(_fbch)           # mid-depth re-injection
            if cond is not None:
                if i == self.n_blocks // 2 - 1:
                    feats = feats + _g(1) * self.cond_zero_mid(cond)    # mid-depth injection
                    if self.cond_xattn:
                        # coarse cross-attention: fine queries fetch upwind evidence
                        qf = feats[:, :, ::2, ::2]
                        kvs = feats[:, :, ::8, ::8] + cond[:, :, ::8, ::8]
                        q = self.xat_q(qf).flatten(2).transpose(1, 2)      # [B,Nq,hd]
                        kk = self.xat_k(kvs).flatten(2)                    # [B,hd,Nk]
                        vv = self.xat_v(kvs).flatten(2).transpose(1, 2)    # [B,Nk,C]
                        att = torch.softmax(torch.bmm(q, kk) * self.xat_scale, dim=-1)
                        o_ = torch.bmm(att, vv).transpose(1, 2)
                        o_ = o_.view(B, feats.shape[1], qf.shape[-2], qf.shape[-1])
                        o_ = F.interpolate(o_, size=feats.shape[-2:], mode="bilinear",
                                           align_corners=False)
                        gx_ = 1.0 + torch.tanh(self.xat_gate(lf)).view(B, 1, 1, 1)
                        feats = feats + gx_ * self.xat_out(o_)
                elif self.cond_inject == "deep" and i == (3 * self.n_blocks) // 4 - 1:
                    feats = feats + _g(2) * self.cond_zero_late(cond)   # late injection

        if self.gmix is not None:
            if self.global_mixer == "station":
                feats = self.gmix(feats, pm0_log)   # OBS-informed spatial assimilation
            else:
                feats = self.gmix(feats)            # global long-range mixing (transport)

        feats = self.aspp(feats)
        feats = self.post_act(self.post_norm(feats))
        f25 = f10 = None
        if cond is not None and self.cond_inject == "deep":
            if self.cond_head_split:
                f25 = feats + _g(3) * self.cond_zero_head25(cond)
                f10 = feats + _g(4) * self.cond_zero_head10(cond)
            else:
                feats = feats + _g(3) * self.cond_zero_head(cond)   # pre-head injection

        if self.speciated:
            # 12-species bounded residual on the CMAQ species log-base, recomposed to totals.
            resid = _bounded_residual(self.reg_head(feats), None, self.res_scales)   # [B,12,H,W]
            sp_base = pm0_log[:, 2:2 + self.n_species]                                # species log-base
            sp_lin = torch.expm1(torch.clamp(sp_base + resid, -20.0, _LOG_CLAMP)).clamp(min=0.0)
            pm25 = sp_lin[:, 0:6].sum(dim=1)
            pm10 = sp_lin[:, 6:12].sum(dim=1)
            pred_log = torch.log1p(torch.stack([pm25, pm10], dim=1))
            out = {"pred_log": pred_log, "residual_log": resid, "action_probs": None}
        elif self.fine_coarse_head:
            # Fine-Coarse factorization: PM10 = PM2.5 + coarse, both non-negative.
            # bounded log-residual anchored on the init fine / init coarse (identity at init;
            # coarse can grow from 0 since log1p(0)=0 -> expm1(+delta)>0).
            pm25_init = torch.expm1(torch.clamp(pm0_log[:, 0], -20.0, _LOG_CLAMP)).clamp(min=0.0)
            pm10_init = torch.expm1(torch.clamp(pm0_log[:, 1], -20.0, _LOG_CLAMP)).clamp(min=0.0)
            coarse_init = torch.clamp(pm10_init - pm25_init, min=0.0)
            feats_f = feats_c = feats
            if getattr(self, "fc_interact", None) is not None:
                feats_f, feats_c = self.fc_interact(feats)   # pollutant cross-talk (identity at init)
            r_fine = self.fc_scale_fine * torch.tanh(self.head_fine(feats_f)[:, 0])
            r_coarse = self.fc_scale_coarse * torch.tanh(self.head_coarse(feats_c)[:, 0])
            pm25_pred = torch.expm1(torch.clamp(pm0_log[:, 0] + r_fine, -20.0, _LOG_CLAMP)).clamp(min=0.0)
            coarse_pred = torch.expm1(
                torch.clamp(torch.log1p(coarse_init) + r_coarse, -20.0, _LOG_CLAMP)).clamp(min=0.0)
            coarse_add = None
            if getattr(self, "coarse_additive", False):
                cf_init = torch.clamp(pm10_init - pm25_init, min=0.0) / (pm10_init + 1.0)
                k = self.coarse_gate_kernel
                nb = F.max_pool2d(cf_init.unsqueeze(1), k, stride=1, padding=k // 2).squeeze(1)
                gate = dust_gate_from_coarse_frac(nb, self.dust_thr)   # upstream dust gate
                coarse_add = (F.softplus(self.head_coarse_add(feats_c)[:, 0])
                              * F.softplus(self.fc_add_scale_raw) * gate)
                coarse_pred = coarse_pred + coarse_add
            pm10_pred = pm25_pred + coarse_pred
            pred_log = torch.log1p(torch.stack([pm25_pred, pm10_pred], dim=1))
            out = {"pred_log": pred_log, "residual_log": pred_log - pm0_log[:, :2],
                   "action_probs": None, "coarse_pred": coarse_pred,
                   "coarse_add_ug": coarse_add}
        else:
            if self.action is not None:
                # head-split + action head: the action head reads the PM10-side feature
                # for the coarse channel and the PM2.5-side for the fine one.
                ckw = (chem_logits,) if chem_logits is not None else ()
                if f25 is not None:
                    r25, ap25 = self.action(f25, pm0_log, *ckw)
                    r10, ap10 = self.action(f10, pm0_log, *ckw)
                    residual = torch.cat([r25[:, 0:1], r10[:, 1:2]], dim=1)
                    action_probs = 0.5 * (ap25 + ap10) if ap25 is not None else None
                else:
                    residual, action_probs = self.action(feats, pm0_log, *ckw)
            else:
                raw = (torch.cat([self.reg_head(f25)[:, 0:1], self.reg_head(f10)[:, 1:2]], dim=1)
                       if f25 is not None else self.reg_head(feats))
                residual, action_probs = _bounded_residual(raw, pm0_log, self.res_scales), None
            pred_log = pm0_log + residual
            out = {"pred_log": pred_log, "residual_log": residual, "action_probs": action_probs}
        if self.event_head is None:
            ev_logits = None
        elif f25 is not None:      # head-split: per-pollutant pre-head features
            ev_logits = torch.cat([self.event_head(f25)[:, 0:1],
                                   self.event_head(f10)[:, 1:2]], dim=1)
        else:
            ev_logits = self.event_head(feats)
        if ev_logits is not None and getattr(self, "event_dual", False):
            g = torch.sigmoid(self.ev_gate).unsqueeze(0)
            ev_logits = ev_logits + g * (self.event_head2(feats) - ev_logits)
        if ev_logits is not None and getattr(self, "event_bias", False):
            lb = self.ev_lead_bias(lead_step.clamp(min=0, max=self.max_lead_steps).long())
            ev_logits = ev_logits + self.ev_pos_bias.unsqueeze(0) + lb.view(B, -1, 1, 1)
        out["event_logits"] = ev_logits
        if getattr(self, "det_two_state", False):
            # deterministic matched control: pred_log = mu_base + sigmoid(a)*softplus(d).
            # Same mean parameterization as the MDN mixture expectation, no distribution.
            det = self.det_head(feats, out["pred_log"])
            out["pred_log"] = det["pred_log"]
            out.update({k: det[k] for k in ("det_a", "det_d", "det_shift", "det_mu_base")})
        if getattr(self, "unc_mdn", False):
            # mu1 = the action-head anchor = the POINT prediction BEFORE the MDN adds the
            # mode shift (pi*delta) or the margin. Exposed so P0b can decompose
            # point -> mixture-mean -> final-margin (guideline: the alpha=0 sweep point is
            # the mixture mean, NOT the point, so it does not isolate the mode shift).
            out["mdn_mu1"] = out["pred_log"]
            mdn = self.mdn_head(feats, out["pred_log"], self.mdn_thresholds_log)
            out.update(mdn)
            stats = mdn["mdn_stats"]
            out["p_exc"] = stats["p_exceed"]        # exact mixture exceedance, NOT pi
            if self.mdn_decision == "margin":
                # huber/NLL train the MIXTURE MEAN via mu_log; the margin-shifted
                # pred_log is shaped ONLY by the F1-side (event/soft-F1/FAR) losses.
                # Only set in margin mode: in "none" mode the mean is mean-preserving
                # (== pred_log) and, under faithful, DETACHED -- routing huber to it
                # would zero the trunk gradient and silently stop training.
                out["mu_log"] = stats["mean_log"]
                if getattr(self, "margin_station_kappa", False):
                    # E3: kappa reads the LOCAL station evidence as well as the lead, so
                    # the operating point can differ where observations constrain sigma
                    # (measured asymmetry: EA PM2.5 over-fires, KR PM10 under-fires).
                    st = x_full.index_select(1, self.station_ch_idx).float()
                    lfm = lf3.float().view(B, 3, 1, 1).expand(B, 3, *st.shape[-2:])
                    kap = F.softplus(self.unc_kappa_st(torch.cat([lfm, st], dim=1)))
                else:
                    kap = F.softplus(self.unc_kappa(lf3).view(B, -1, 1, 1).float())
                sig_b = torch.sqrt(stats["between_var"].clamp(min=1e-12))
                if getattr(self, "margin_station_gate", False):
                    # E1: the margin only fires where sigma is actually supervised
                    # (obs-present cells); elsewhere the mixture mean stands unshifted.
                    stg = x_full.index_select(1, self.station_ch_idx[:1]).float()
                    kap = kap * (stg > 0.5).float()
                if not getattr(self, "mdn_margin_free", False):
                    # honest mixture: the F1-side losses tune ONLY the operating point
                    # kappa; pi/delta/sigmas stay anchored by the mixture NLL, so the
                    # decision cannot distort the distribution to win F1.
                    sig_b = sig_b.detach()
                out["mdn_sigma_b"] = sig_b
                out["mdn_kappa"] = kap
                out["pred_log"] = stats["mean_log"] + kap * sig_b
            # decision == "none": pred_log deliberately untouched (calibration branch)
        if getattr(self, "world_state_head", None) is not None:
            ws = torch.tanh(self.world_state_head(feats))
            out["world_state"] = ws
            out["ws_dec_logits"] = self.ws_decoder(ws)
        if self.q_levels:
            # monotone quantile offsets around the main pred (q50): lower quantiles walk
            # DOWN (nearest-to-median first), upper quantiles walk UP, both via cumulative
            # softplus increments -> q25 <= q50 <= q75 <= q90 by construction.
            nq = len(self.q_levels)
            d = (F.softplus(self.q_deltas(feats)).view(B, nq, self.num_pollutants, Hh, Ww)
                 * F.softplus(self.q_scale_raw).view(1, 1, -1, 1, 1))
            base = out["pred_log"]
            lows = [t for t in self.q_levels if t < 0.5]
            highs = [t for t in self.q_levels if t > 0.5]
            preds, ch = {}, 0
            acc = torch.zeros_like(base)
            for t in sorted(lows, reverse=True):
                acc = acc + d[:, ch]; preds[t] = base - acc; ch += 1
            acc = torch.zeros_like(base)
            for t in sorted(highs):
                acc = acc + d[:, ch]; preds[t] = base + acc; ch += 1
            out["pred_log_q"] = torch.stack([preds[t] for t in self.q_levels], dim=1)  # [B,nq,P,H,W]
        if self.repa_morph is not None and self.training:
            out["z_morph"] = self.repa_morph(feats)   # [B,REPA_MORPH_DIM,H,W]
            out["z_chem"] = self.repa_chem(feats)      # [B,REPA_CHEM_DIM,H,W]
        if return_aux:
            out["features"] = feats
        return out


class ConvNeXtFiLMBlock(nn.Module):
    """ConvNeXt block (depthwise large kernel + inverted-bottleneck) with FiLM + LayerScale."""

    def __init__(self, dim: int, kernel: int = 7, drop: float = 0.0):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.norm = _gn(dim)
        self.pw1 = nn.Conv2d(dim, 4 * dim, 1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(4 * dim, dim, 1)
        self.gamma = nn.Parameter(1e-6 * torch.ones(dim))   # LayerScale
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x, film_g, film_b):
        y = self.norm(self.dw(x))
        y = y * (1.0 + film_g[:, :, None, None]) + film_b[:, :, None, None]
        y = self.pw2(self.act(self.pw1(y)))
        y = self.drop(self.gamma.view(1, -1, 1, 1) * y)
        return x + y


class CMAQConvNeXtFPN(nn.Module):
    """Large-kernel ConvNeXt + multi-scale FPN with lead FiLM and a bounded residual head.

    Full-res branch + 1/2 + 1/4 context branches give a large receptive field for
    China/Mongolia->Korea transport while keeping a stable full-resolution output
    (smoother continuous fields than deep dilations). Designed for the CMAQ base.
    """

    def __init__(self, cin: int, num_pollutants: int = 2, width: int = 96,
                 depths: Sequence[int] = (2, 2, 2), kernel: int = 7, drop: float = 0.05,
                 max_lead_steps: int = 20, event_head: bool = True,
                 bounded_residual: bool = True, residual_scale_init: float = 0.07,
                 temporal_encoder: str = "none", hist_layout: Optional[Sequence[int]] = None,
                 use_afno: bool = False, action_head: bool = False, action_scale_init: float = 0.12,
                 action_gated: bool = False):
        super().__init__()
        self.max_lead_steps = int(max_lead_steps)
        self.width = width
        self.depths = tuple(depths)
        self.total_blocks = sum(depths)
        self.use_afno = bool(use_afno)
        self.afno = AFNOLite(width) if use_afno else None
        self.use_action_head = bool(action_head)
        self.bounded_residual = bool(bounded_residual)
        self.res_scales = (nn.Parameter(torch.full((num_pollutants,), float(residual_scale_init)))
                           if bounded_residual else None)
        self.temporal_encoder = temporal_encoder
        self.hist_layout = tuple(hist_layout) if hist_layout else None
        if temporal_encoder == "tconv":
            assert self.hist_layout is not None
            self.tenc = TemporalConvEncoder(self.hist_layout[0], width)

        self.stem = nn.Sequential(nn.Conv2d(cin, width, 3, padding=1), _gn(width), nn.GELU())
        self.lead_mlp = nn.Sequential(nn.Linear(3, 64), nn.GELU(),
                                      nn.Linear(64, 2 * width * self.total_blocks))
        self.blocks0 = nn.ModuleList([ConvNeXtFiLMBlock(width, kernel, drop) for _ in range(depths[0])])
        self.blocks1 = nn.ModuleList([ConvNeXtFiLMBlock(width, kernel, drop) for _ in range(depths[1])])
        self.blocks2 = nn.ModuleList([ConvNeXtFiLMBlock(width, kernel, drop) for _ in range(depths[2])])
        self.down1 = nn.Conv2d(width, width, 2, stride=2)
        self.down2 = nn.Conv2d(width, width, 2, stride=2)
        self.lat0 = nn.Conv2d(width, width, 1)
        self.lat1 = nn.Conv2d(width, width, 1)
        self.fuse1 = nn.Conv2d(width, width, 3, padding=1)
        self.fuse0 = nn.Conv2d(width, width, 3, padding=1)
        self.post_norm = _gn(width)
        self.post_act = nn.GELU()
        self.reg_head = nn.Conv2d(width, num_pollutants, 1)
        nn.init.zeros_(self.reg_head.weight)
        nn.init.zeros_(self.reg_head.bias)
        self.action = (ActionResidualHead(width, num_pollutants, action_scale_init,
                                          gated=bool(action_gated))
                       if action_head else None)
        self.event_head = nn.Conv2d(width, num_pollutants, 1) if event_head else None

    def _lead_features(self, lead_step):
        ls = lead_step.to(torch.float32)
        frac = ls / float(self.max_lead_steps)
        ang = 2.0 * math.pi * frac
        return torch.stack([frac, torch.sin(ang), torch.cos(ang)], dim=1)

    def forward(self, x, pm0_log, lead_step, return_aux: bool = False):
        B, _, Hh, Ww = x.shape
        f0 = self.stem(x)
        if self.temporal_encoder == "tconv":
            P, nf = self.hist_layout
            f0 = f0 + self.tenc(x[:, :P * nf].view(B, P, nf, Hh, Ww))
        film = self.lead_mlp(self._lead_features(lead_step)).view(B, self.total_blocks, 2, self.width)
        bi = 0
        for blk in self.blocks0:
            f0 = blk(f0, film[:, bi, 0], film[:, bi, 1]); bi += 1
        f1 = self.down1(f0)
        for blk in self.blocks1:
            f1 = blk(f1, film[:, bi, 0], film[:, bi, 1]); bi += 1
        f2 = self.down2(f1)
        for blk in self.blocks2:
            f2 = blk(f2, film[:, bi, 0], film[:, bi, 1]); bi += 1
        if self.afno is not None:                       # long-range transport mixing at 1/4 res
            f2 = self.afno(f2)
        # top-down FPN fusion back to full resolution
        u1 = self.fuse1(self.lat1(f1) + F.interpolate(f2, size=f1.shape[-2:], mode="bilinear", align_corners=False))
        u0 = self.fuse0(self.lat0(f0) + F.interpolate(u1, size=f0.shape[-2:], mode="bilinear", align_corners=False))
        feats = self.post_act(self.post_norm(u0))
        if self.action is not None:
            residual, action_probs = self.action(feats, pm0_log)
        else:
            residual, action_probs = _bounded_residual(self.reg_head(feats), pm0_log, self.res_scales), None
        pred_log = pm0_log + residual
        out = {"pred_log": pred_log, "residual_log": residual, "action_probs": action_probs,
               "event_logits": self.event_head(feats) if self.event_head is not None else None}
        if return_aux:
            out["features"] = feats
        return out


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def _torch_block_flow(a: torch.Tensor, b: torch.Tensor, scale: int = 4, search: int = 3,
                      lo_gate: float = 3.2, return_conf: bool = False):
    """Batched GPU block flow a->b for [B,H,W] log fields: downsample x`scale`, local
    windowed-SSD search over (2*search+1)^2 shifts, upsample. Returns (u, v) in FULL-RES
    cells. Arrows are gated to high-PM structures (soft gate above `lo_gate` log1p).
    ~ms per batch — usable inside the training loop (unlike the numpy block matcher).

    return_conf adds the MATCH CONFIDENCE as a third output, defined exactly as the numpy
    matcher defines flow_conf_* (direct_lead_dataset.py:210): 1 - best/mean over the search
    surface, ~0 where the surface is flat (a featureless field the matcher cannot lock on
    to) and ->1 for a distinct plume lock-on. Same definition on both sides ON PURPOSE, so
    the CMAQ-derived and prediction-derived reliabilities are directly comparable.

    This is FREE: all (2*search+1)^2 costs are already computed and the running minimum
    already scans them; only the running SUM is new. Note that the amplitude gate above is
    NOT a substitute -- a high-concentration but featureless blob passes the gate with a
    completely unreliable match, which is exactly the case the confidence catches."""
    B, H_, W_ = a.shape
    ad = F.avg_pool2d(a.unsqueeze(1), scale)                    # [B,1,h,w]
    bd = F.avg_pool2d(b.unsqueeze(1), scale)
    best = None
    ssum = torch.zeros_like(ad)
    bu = torch.zeros_like(ad)
    bv = torch.zeros_like(ad)
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            shifted = torch.roll(bd, shifts=(dy, dx), dims=(2, 3))
            ssd = F.avg_pool2d((ad - shifted) ** 2, 5, stride=1, padding=2)
            ssum = ssum + ssd
            if best is None:
                best = ssd
                bu = torch.full_like(ad, float(dx)); bv = torch.full_like(ad, float(dy))
            else:
                m = ssd < best
                best = torch.where(m, ssd, best)
                bu = torch.where(m, torch.full_like(bu, float(dx)), bu)
                bv = torch.where(m, torch.full_like(bv, float(dy)), bv)
    gate = torch.sigmoid((ad - lo_gate) / 0.3)                  # only trust plume motion
    bu = bu * gate * float(scale)                                # coarse cells -> full-res cells
    bv = bv * gate * float(scale)
    u = F.interpolate(bu, size=(H_, W_), mode="bilinear", align_corners=False)[:, 0]
    v = F.interpolate(bv, size=(H_, W_), mode="bilinear", align_corners=False)[:, 0]
    if not return_conf:
        return u, v
    n = float((2 * search + 1) ** 2)
    # The same amplitude gate multiplies the confidence, mirroring the numpy matcher,
    # where cc stays 0 on patches the trackability mask rejects. Without it "no plume"
    # and "unreadable plume" would both report whatever the noise surface happened to do.
    # Written as (mean-best)/mean, NOT 1-best/mean. They are the same algebraically and
    # DIFFERENT at the degenerate point: a featureless field matches equally well at every
    # shift, so best = mean = 0, and 1-best/(mean+eps) reports 1.0 -- maximum confidence
    # for the surface that carries no information at all. (mean-best)/(mean+eps) reports 0
    # there, which is the truth. Verified: a clean 8-cell shift scores 0.98, a uniform
    # high-PM field 0.00. The numpy matcher uses the 1-best/mean form and escapes this only
    # because its 90th-percentile trackability mask never lets a flat patch through.
    conf = ((ssum / n - best) / (ssum / n + 1e-6)).clamp(0.0, 1.0) * gate
    c = F.interpolate(conf, size=(H_, W_), mode="bilinear", align_corners=False)[:, 0]
    return u, v, c


class ActionFeedbackWrapper(nn.Module):
    """Feed the PREVIOUS lead's action DECISIONS back as input for the next lead.

    Draft pass (no-grad) at lead-1 with zeroed feedback channels -> the model's own
    action probabilities [B,K,H,W] + its applied log-residual [B,P,H,W] become input
    channels for the refine pass at the requested lead. Two passes exactly (no
    autoregression); lead 1 gets zeros ("no previous decision"). Param-free wrapper;
    checkpoints store the wrapper state_dict (inner.*)."""

    def __init__(self, inner: nn.Module, fb_idx, mode: str = "raw",
                 flow_uv_idx=None, flow_scale: float = 6.0, film_stats: bool = False,
                 unc_err_idx=None, unc_fb_idx=None, unc_mode: str = "mdn5",
                 unc_control: str = "none", gap_cap: int = 8, statefix: bool = False,
                 trust_gate: bool = False, trust_gate_uncertainty: bool = True,
                 feedback_dropout: float = 0.0, feedback_content: str = "hand",
                 msg_width: int = 192):
        super().__init__()
        # LEARNED-MESSAGE transfer (feedback_content="learned"): instead of the
        # hand-crafted decision/uncertainty maps, a small head reads the DRAFT'S
        # TRUNK FEATURES (detached — the draft runs under no_grad) and emits
        # len(fb_idx)+len(unc_fb_idx) message channels, tanh-bounded, zero-init
        # (training starts exactly at "no message" = the fc79 no-content control).
        # The head's parameters receive gradients THROUGH THE REFINE PASS input,
        # so the network learns WHAT is worth telling the next lead, rather than
        # us prescribing q_k / omega / delta summaries.
        self.feedback_content = str(feedback_content)
        self.inner = inner
        self.fb_idx = list(fb_idx)     # raw: K probs + P residual | flow: 6 knowledge channels
        self.mode = str(mode)
        # STATEFIX (guideline Round-1): transport-correctness fixes for rand/randunc.
        # OFF => byte-identical to the legacy assembly (old checkpoints stay valid).
        # ON  => (a) gap capped at gap_cap not a hardcoded 8; (b) the activity channel is
        #        advected like every other state; (c) a separate advected CONFIDENCE
        #        channel 1-H(action)/logK is added (activity != confidence); (d) a
        #        warp-valid channel from a zeros-padded advection; (e) the consistency
        #        polarity target is advected by the true gap and weighted by activity*conf.
        #        Adds 2 channels to rand/randunc (confidence + warp-valid).
        self.statefix = bool(statefix)
        self.flow_uv_idx = list(flow_uv_idx or [])   # u25,v25,u10,v10 (for mode="flow")
        self.flow_scale = float(flow_scale)
        self.film_stats = bool(film_stats)   # decision-conditioned FiLM (film_extra_dim=6)
        self.unc_err_idx = list(unc_err_idx or [])   # unc_err channels -> advect to valid time
        # transported predictive uncertainty (uncfb_*), parallel to the action state
        self.unc_fb_idx = list(unc_fb_idx or [])
        self.unc_mode = str(unc_mode)
        self.unc_control = str(unc_control)          # none | shuffle | zero (ablations)
        self.gap_cap = int(gap_cap)
        if self.unc_fb_idx:
            want = {"proxy3": 3, "mdn5": 5, "mdn7": 7, "mdnstate6": 6, "mdnstate4": 4}
            if self.unc_mode not in want:
                raise ValueError(f"unc_mode: {self.unc_mode}")
            if len(self.unc_fb_idx) != want[self.unc_mode]:
                raise ValueError(f"uncfb channel count mismatch: mode={self.unc_mode} "
                                 f"expects {want[self.unc_mode]}, got {len(self.unc_fb_idx)}")
            if len(self.flow_uv_idx) < 4:
                raise ValueError("uncertainty transport requires flow_uv_idx (u25,v25,u10,v10)")
            if self.unc_control not in ("none", "shuffle", "zero"):
                raise ValueError(f"unc_control: {self.unc_control}")
        # INPUT-STATE TRUST GATE (guideline Section 6 B1): a scalar spatial gate multiplies
        # the transported action CONTENT before it enters the refine trunk. g=1 -> full
        # transfer (current model); g=0 -> no-transfer; the gate spans the P1 endpoints
        # without a second refine pass. Reads action content + (optionally) uncertainty +
        # lead. Zero-init last conv + bias 2.94 => g~0.95 at start, so training begins
        # essentially at the full-transfer base and learns where to suppress.
        self.trust_gate = bool(trust_gate)
        self.trust_gate_uncertainty = bool(trust_gate_uncertainty)
        self.feedback_dropout = float(feedback_dropout)
        if self.feedback_content == "learned":
            n_msg = len(self.fb_idx) + len(self.unc_fb_idx)
            self.msg_head = nn.Sequential(
                nn.Conv2d(int(msg_width), 48, 1), nn.SiLU(),
                nn.Conv2d(48, n_msg, 1))
            nn.init.zeros_(self.msg_head[-1].weight)
            nn.init.zeros_(self.msg_head[-1].bias)
        if self.trust_gate:
            gin = len(self.fb_idx) + 3            # action content + lead(3)
            if self.trust_gate_uncertainty and self.unc_fb_idx:
                gin += len(self.unc_fb_idx)       # + transported uncertainty
            self.gate_net = nn.Sequential(
                nn.Conv2d(gin, 32, 3, padding=1), nn.SiLU(),
                nn.Conv2d(32, 1, 1))
            nn.init.zeros_(self.gate_net[-1].weight)
            nn.init.constant_(self.gate_net[-1].bias, 2.94)   # sigmoid(2.94) ~= 0.95

    @property
    def q_levels(self):
        return getattr(self.inner, "q_levels", ())

    def _advect(self, field, u, v):
        """Backward semi-Lagrangian warp of [B,1,H,W] by one flow step (grid_sample)."""
        B, _, Hh, Ww = field.shape
        yy, xx = torch.meshgrid(torch.arange(Hh, device=field.device, dtype=field.dtype),
                                torch.arange(Ww, device=field.device, dtype=field.dtype),
                                indexing="ij")
        gx = 2.0 * (xx.unsqueeze(0) - u) / max(Ww - 1, 1) - 1.0
        gy = 2.0 * (yy.unsqueeze(0) - v) / max(Hh - 1, 1) - 1.0
        return F.grid_sample(field, torch.stack([gx, gy], dim=-1), mode="bilinear",
                             padding_mode="border", align_corners=True)[:, 0]

    def _advect_n(self, field, u, v, steps):
        """Advect [B,1,H,W] by a PER-SAMPLE number of flow steps [B]."""
        st = steps.to(field.dtype).view(-1, 1, 1)
        return self._advect(field, u * st, v * st)

    def _warp_valid(self, u, v, steps):
        """Fraction of a cell that sampled from INSIDE the domain after n-step advection.
        A ones-field advected with zeros padding: cells that pulled from outside the grid
        (plume left the domain) drop below 1, so the trust gate can down-weight them. The
        `_advect` helper uses border padding, so do the sampling here with zeros."""
        st = steps.to(u.dtype).view(-1, 1, 1)
        uu, vv = u * st, v * st
        B = uu.shape[0]
        H, W = uu.shape[-2:]
        yy, xx = torch.meshgrid(torch.arange(H, device=uu.device, dtype=uu.dtype),
                                torch.arange(W, device=uu.device, dtype=uu.dtype),
                                indexing="ij")
        gx = 2.0 * (xx.unsqueeze(0) - uu) / max(W - 1, 1) - 1.0
        gy = 2.0 * (yy.unsqueeze(0) - vv) / max(H - 1, 1) - 1.0
        ones = torch.ones(B, 1, H, W, device=uu.device, dtype=uu.dtype)
        return F.grid_sample(ones, torch.stack([gx, gy], dim=-1), mode="bilinear",
                             padding_mode="zeros", align_corners=True)[:, 0]

    def _forward_uncnone(self, x, pm0_log, lead_step, **kw):
        """DATA-ONLY UNCERTAINTY TRANSFER: the draft's mixture state crosses leads and
        nothing else does. This is the D+U cell -- no action head, so no action state
        to transfer, and no action channels in the input.

        It is a SEPARATE path rather than another branch of the mode chain below,
        because that chain opens with `probs = d["action_probs"].float()` and every
        one of its ~300 lines assumes an action head exists. Threading a None through
        it would be far riskier than duplicating the twelve lines that actually
        matter: the draft-lead policy (identical to `rand`, so the transport distance
        distribution matches the deployed model), the no-grad draft, build+transport,
        the ablation controls, and the lead-1 mask.

        Nothing here reads the action distribution. pi, delta and both sigmas are 1x1
        convs on the trunk features, and the transport is by the pollutant-specific
        WIND field -- the physics that moves the air mass, not the action state. The
        one place an action correction could reach this state in the full model is
        that mu1 anchors on the action-corrected point field, and with no action head
        that anchor is simply the base prediction.
        """
        mid = torch.div(lead_step + 1, 2, rounding_mode="floor").clamp(min=1)
        if self.training:
            span = (lead_step - 1 - mid).clamp(min=0)
            u = torch.rand(lead_step.shape, device=lead_step.device)
            lead_prev = (mid + (u * (span + 1)).long().clamp(max=span)).clamp(min=1)
        else:
            lead_prev = mid
        with torch.no_grad():
            d = self.inner(x, pm0_log, lead_prev)
            gap = (lead_step - lead_prev).clamp(min=0, max=self.gap_cap)
            u25 = x[:, self.flow_uv_idx[0]].float() * self.flow_scale
            v25 = x[:, self.flow_uv_idx[1]].float() * self.flow_scale
            u10 = x[:, self.flow_uv_idx[2]].float() * self.flow_scale
            v10 = x[:, self.flow_uv_idx[3]].float() * self.flow_scale
            unc_fb = build_uncertainty_feedback(d, mode=self.unc_mode)
            unc_fb = transport_uncertainty_channels(
                unc_fb, flow_u25=u25, flow_v25=v25, flow_u10=u10, flow_v10=v10,
                gap_steps=gap, mode=self.unc_mode, gap_cap=self.gap_cap)
            if self.unc_control == "shuffle":
                # shift_override applies here too, so the UNCERTAINTY state can be traced
                # against displacement on exactly the same footing as the correction state.
                _ovu = getattr(self, "shift_override", None)
                sh = ((int(_ovu[0]), int(_ovu[1])) if _ovu is not None else
                      (int(torch.randint(30, 90, (1,)).item()),
                       int(torch.randint(60, 160, (1,)).item())))
                unc_fb = torch.roll(unc_fb, shifts=sh, dims=(-2, -1))
            elif self.unc_control == "zero":
                unc_fb = torch.zeros_like(unc_fb)
            lm = (lead_step > 1).view(-1, 1, 1).float()
            unc_fb = (unc_fb * lm.unsqueeze(1)).detach()
        # weight casts cached under no_grad inside autocast come back detached; clear
        # so the refine pass gets grad-tracked casts (same hazard as the main path).
        torch.clear_autocast_cache()
        x2 = x.clone()
        x2[:, self.unc_fb_idx] = unc_fb.to(x.dtype)
        out = self.inner(x2, pm0_log, lead_step, **kw)
        out["transported_uncertainty"] = unc_fb
        return out

    def forward(self, x, pm0_log, lead_step, **kw):
        if self.mode == "uncnone":
            return self._forward_uncnone(x, pm0_log, lead_step, **kw)
        if self.mode == "mid":
            # MIDPOINT decision transfer: draft at ceil(k/2) — a meaningful intermediate
            # world state for LONG leads (k-1 barely differs from k at 114h) — decisions
            # transported the remaining k-ceil(k/2) steps along the flow.
            lead_prev = torch.div(lead_step + 1, 2, rounding_mode="floor").clamp(min=1)
        elif self.mode == "rand":
            # STOCHASTIC DRAFT-POINT: unify mid+gap — train with a draft lead uniform in
            # [ceil(k/2), k-1] (decision transfer must work at ANY transport distance);
            # eval at the midpoint (the long-lead strength of mode="mid").
            mid = torch.div(lead_step + 1, 2, rounding_mode="floor").clamp(min=1)
            if self.training:
                span = (lead_step - 1 - mid).clamp(min=0)
                u = torch.rand(lead_step.shape, device=lead_step.device)
                lead_prev = (mid + (u * (span + 1)).long().clamp(max=span)).clamp(min=1)
            else:
                lead_prev = mid
        elif self.mode in ("randunc", "randunc2", "certgate", "unconly",
                           "zerofb", "shufact", "noisefb", "fieldfb"):
            # rand policy + UNCERTAINTY transfer (see fb assembly below)
            mid = torch.div(lead_step + 1, 2, rounding_mode="floor").clamp(min=1)
            if self.training:
                span = (lead_step - 1 - mid).clamp(min=0)
                u = torch.rand(lead_step.shape, device=lead_step.device)
                lead_prev = (mid + (u * (span + 1)).long().clamp(max=span)).clamp(min=1)
            else:
                lead_prev = mid
        elif self.mode == "randpure":
            # rand draft policy + PURE-DECISION channels (no residual): the purest
            # world-action transfer — typed decisions only, at any transport distance.
            mid = torch.div(lead_step + 1, 2, rounding_mode="floor").clamp(min=1)
            if self.training:
                span = (lead_step - 1 - mid).clamp(min=0)
                u = torch.rand(lead_step.shape, device=lead_step.device)
                lead_prev = (mid + (u * (span + 1)).long().clamp(max=span)).clamp(min=1)
            else:
                lead_prev = mid
        elif self.mode == "gap":
            # STOCHASTIC-GAP transfer: draft j in {1,2,3} steps back during training
            # (transport-invariant decision transfer as augmentation), j=1 at eval.
            if self.training:
                j = torch.randint(1, 4, lead_step.shape, device=lead_step.device)
            else:
                j = torch.ones_like(lead_step)
            lead_prev = (lead_step - j).clamp(min=1)
        else:
            lead_prev = (lead_step - 1).clamp(min=1)
        with torch.no_grad():
            d = self.inner(x, pm0_log, lead_prev,
                           return_aux=(self.feedback_content == "learned"))
            _draft_feats = d.get("features")
            probs = d.get("action_probs").float()                  # [B,K,H,W]
            resid = d["residual_log"].float().clamp(-2.0, 2.0)     # [B,P,H,W]
            K = probs.shape[1]
            ampP = probs[:, 2] + (probs[:, 5] if K > 5 else 0.0)
            supP = probs[:, 1] + (probs[:, 4] if K > 4 else 0.0)
            # gap computed ONCE, right after lead_prev, so action / uncertainty /
            # consistency all use the SAME transport distance (statefix bug #4/#3). The
            # cap is gap_cap under statefix, else the legacy hardcoded 8.
            _cap = self.gap_cap if self.statefix else 8
            gap = (lead_step - lead_prev).clamp(min=0, max=_cap)
            _wv_local = None      # index of warp-valid within fb (set only for statefix rand)
            # confidence = 1 - normalized action entropy (statefix bug #1): "how sure the
            # action CHOICE is", distinct from activity = 1 - p(KEEP) = "wants to modify".
            _Hn = (-(probs.clamp_min(1e-6) * probs.clamp_min(1e-6).log()).sum(1)
                   / math.log(probs.shape[1]))
            _confidence = (1.0 - _Hn)
            _activity = 1.0 - probs[:, 0]
            _adv_pol = None
            if self.flow_uv_idx:
                # p_flow_mult: inference-time P-only warp control (unset in training);
                # lets the P and U transports be perturbed independently.
                _pfm = float(getattr(self, "p_flow_mult", 1.0))
                u25 = x[:, self.flow_uv_idx[0]].float() * self.flow_scale * _pfm
                v25 = x[:, self.flow_uv_idx[1]].float() * self.flow_scale * _pfm
                u10 = x[:, self.flow_uv_idx[2]].float() * self.flow_scale * _pfm
                v10 = x[:, self.flow_uv_idx[3]].float() * self.flow_scale * _pfm
                # consistency target: where the draft polarity LANDS at valid time.
                # statefix advects by the true gap (bug #3); legacy used 1 step.
                _adv_pol = (self._advect_n((ampP - supP).unsqueeze(1), u10, v10, gap)
                            if self.statefix
                            else self._advect((ampP - supP).unsqueeze(1), u10, v10))
            if self.mode in ("mid", "gap", "rand", "randpure", "randunc",
                             "randunc2", "certgate", "unconly",
                             "zerofb", "shufact", "noisefb", "fieldfb"):
                ev = torch.sigmoid(d["event_logits"].float())
                # statefix: activity is ADVECTED to valid time like every other state
                # (bug #2); legacy left it at source coords (1.0 - probs[:, 0]).
                _act_ch = (self._advect_n(_activity.unsqueeze(1), u10, v10, gap)
                           if self.statefix else 1.0 - probs[:, 0])
                parts = [
                    self._advect_n(ampP.unsqueeze(1), u10, v10, gap),
                    self._advect_n(supP.unsqueeze(1), u10, v10, gap),
                    self._advect_n((ampP - supP).unsqueeze(1), u10, v10, gap),
                    _act_ch,
                    self._advect_n(ev[:, 0:1], u25, v25, gap),
                    self._advect_n(ev[:, 1:2], u10, v10, gap),
                    self._advect_n(resid[:, 0:1], u25, v25, gap),
                    self._advect_n(resid[:, 1:2], u10, v10, gap),
                ]
                if self.statefix and self.mode in ("rand", "randunc", "randunc2"):
                    # +2 channels (bug #1 + warp-valid): advected confidence, and the
                    # fraction of the cell that stayed inside the domain after advection.
                    parts.append(self._advect_n(_confidence.unsqueeze(1), u10, v10, gap))
                    if getattr(self, "freeze_warp_valid", False):
                        # P2 primary control: hold warp-valid CONSTANT across flow controls
                        # so correct/noadv/reversed differ only in the advected content, not
                        # in the valid mask (reversed flow would otherwise move the mask too).
                        parts.append(torch.ones_like(_confidence))
                    else:
                        parts.append(self._warp_valid(u10, v10, gap))   # [B,H,W]
                    _wv_local = len(parts) - 1     # index of warp-valid within fb
                if self.mode == "zerofb":
                    # SAME-COMPUTE control: the draft pass runs (identical FLOPs) but
                    # NOTHING is transferred — isolates 2-pass compute from information.
                    parts = [torch.zeros_like(parts[0]) for _ in range(8)]
                elif self.mode == "shufact":
                    # control: real decisions, spatial alignment DESTROYED (stats kept).
                    # shift_override turns the random displacement into a FIXED one so the
                    # effect can be traced as a function of distance. The random draw spans
                    # 26-76% of the grid, so a single shufact number is an average over a
                    # wide range of displacements and cannot separate "misaligned" from
                    # "misaligned by how much". Inference-time attribute; unset in training.
                    _ov = getattr(self, "shift_override", None)
                    sh = ((int(_ov[0]), int(_ov[1])) if _ov is not None else
                          (int(torch.randint(30, 90, (1,)).item()),
                           int(torch.randint(60, 160, (1,)).item())))
                    parts = [torch.roll(pp, shifts=sh, dims=(-2, -1)) for pp in parts]
                elif self.mode == "noisefb":
                    # control: channel-wise scale-matched Gaussian noise
                    parts = [torch.randn_like(pp) * pp.flatten(1).std(-1).view(-1, 1, 1)
                             for pp in parts]
                elif self.mode == "fieldfb":
                    # control: transfer the RAW predicted FIELD (AR-style content) instead
                    # of decisions — advected the same way.
                    pl = d["pred_log"].float() / 8.6
                    parts = [self._advect_n(pl[:, 0:1], u25, v25, gap),
                             self._advect_n(pl[:, 1:2], u10, v10, gap)]
                elif self.mode == "randpure":
                    parts = parts[:6]                               # decisions only
                elif self.mode == "certgate":
                    # SIMPLIFIED transfer: pre-combine decision x certainty — the
                    # decision channels arrive already weighted by how sure the draft
                    # was (no separate uncertainty channels to integrate).
                    ent = -(probs.clamp_min(1e-6) * probs.clamp_min(1e-6).log()).sum(1)                           / math.log(probs.shape[1])
                    cert = (1.0 - ent)
                    cg = self._advect_n((ampP * cert).unsqueeze(1), u10, v10, gap)
                    parts = [cg,
                             self._advect_n((supP * cert).unsqueeze(1), u10, v10, gap),
                             self._advect_n(((ampP - supP) * cert).unsqueeze(1), u10, v10, gap),
                             1.0 - probs[:, 0],
                             parts[4], parts[5],
                             self._advect_n((resid[:, 0] * cert).unsqueeze(1), u25, v25, gap),
                             self._advect_n((resid[:, 1] * cert).unsqueeze(1), u10, v10, gap)]
                elif self.mode == "unconly":
                    # EXTREME simplification (ablation): transfer ONLY uncertainty —
                    # no decisions, no residuals. Does uncertainty alone carry value?
                    ent = -(probs.clamp_min(1e-6) * probs.clamp_min(1e-6).log()).sum(1)                           / math.log(probs.shape[1])
                    parts = [self._advect_n(ent.unsqueeze(1), u10, v10, gap),
                             self._advect_n((ev[:, 0:1] * (1 - ev[:, 0:1])) * 4.0, u25, v25, gap),
                             self._advect_n((ev[:, 1:2] * (1 - ev[:, 1:2])) * 4.0, u10, v10, gap),
                             1.0 - probs[:, 0]]
                elif self.mode == "randunc2":
                    # GRANULAR uncertainty: randunc + DIRECTIONAL ambiguity — cells where
                    # amplify and suppress are BOTH plausible (conflicted decision).
                    ent = -(probs.clamp_min(1e-6) * probs.clamp_min(1e-6).log()).sum(1)                           / math.log(probs.shape[1])
                    amb = torch.minimum(ampP, supP) * 2.0
                    parts = parts + [
                        self._advect_n(ent.unsqueeze(1), u10, v10, gap),
                        self._advect_n((ev[:, 0:1] * (1 - ev[:, 0:1])) * 4.0, u25, v25, gap),
                        self._advect_n((ev[:, 1:2] * (1 - ev[:, 1:2])) * 4.0, u10, v10, gap),
                        self._advect_n(amb.unsqueeze(1), u10, v10, gap),
                    ]
                elif self.mode == "randunc":
                    # PREDICTIVE-UNCERTAINTY transfer: how UNSURE was the draft where its
                    # decision lands? action entropy (normalized) + event-prob variance
                    # p(1-p), all advected with the decisions they qualify.
                    ent = -(probs.clamp_min(1e-6) * probs.clamp_min(1e-6).log()).sum(1)                           / math.log(probs.shape[1])
                    parts = parts + [
                        self._advect_n(ent.unsqueeze(1), u10, v10, gap),
                        self._advect_n((ev[:, 0:1] * (1 - ev[:, 0:1])) * 4.0, u25, v25, gap),
                        self._advect_n((ev[:, 1:2] * (1 - ev[:, 1:2])) * 4.0, u10, v10, gap),
                    ]
                fb = torch.stack(parts, dim=1)                      # [B,11|8|6,H,W]
            elif self.mode == "decision":
                # PURE-DECISION transfer: NO field/residual channels at all — only the
                # previous lead's typed decisions (action + event), transported to this
                # lead's valid time. Tests the hypothesis that decision-form information
                # avoids the noise/error-accumulation of feeding spatial maps.
                ev = torch.sigmoid(d["event_logits"].float())       # [B,P,H,W]
                fb = torch.stack([
                    self._advect(ampP.unsqueeze(1), u10, v10),
                    self._advect(supP.unsqueeze(1), u10, v10),
                    ampP - supP,
                    1.0 - probs[:, 0],
                    self._advect(ev[:, 0:1], u25, v25),             # p_event pm2.5, advected
                    self._advect(ev[:, 1:2], u10, v10),             # p_event pm10, advected
                ], dim=1)                                           # [B,6,H,W]
            elif self.mode == "chain":
                # DECISION TRAJECTORY: two drafts (lead-2, lead-1) -> the model sees how
                # its own decisions EVOLVE (tendency), each transported to valid time.
                d2 = self.inner(x, pm0_log, (lead_step - 2).clamp(min=1))
                p2 = d2.get("action_probs").float()
                amp2 = p2[:, 2] + (p2[:, 5] if K > 5 else 0.0)
                sup2 = p2[:, 1] + (p2[:, 4] if K > 4 else 0.0)
                ev = torch.sigmoid(d["event_logits"].float())
                pol1 = self._advect((ampP - supP).unsqueeze(1), u10, v10)
                pol2 = self._advect(self._advect((amp2 - sup2).unsqueeze(1), u10, v10)
                                    .unsqueeze(1), u10, v10)        # advected twice (2 steps old)
                fb = torch.stack([
                    pol1, pol2, pol1 - pol2,                        # position + velocity of decisions
                    1.0 - probs[:, 0],
                    self._advect(ev[:, 0:1], u25, v25),
                    self._advect(ev[:, 1:2], u10, v10),
                ], dim=1)                                           # [B,6,H,W]
            elif self.mode == "world":
                # WORLD-ACTION: learned latent world-state (8ch) advected along the dust
                # flow + distilled decision polarity/confidence — a state -> action ->
                # consequence loop across leads with a LEARNED carrier.
                ws = d["world_state"].float()                       # [B,8,H,W]
                fb = torch.stack([self._advect(ws[:, i:i+1], u10, v10)
                                  for i in range(ws.shape[1])]
                                 + [ampP - supP, 1.0 - probs[:, 0]], dim=1)  # [B,10,H,W]
            elif self.mode == "flow":
                # KNOWLEDGE-form delivery: the previous lead's DECISIONS advected along
                # the flow to this lead's valid time — 'where the amplified/suppressed
                # region will have moved' — plus distilled polarity and confidence.
                fb = torch.stack([
                    self._advect(ampP.unsqueeze(1), u10, v10),      # AMPLIFY region, advected (dust flow)
                    self._advect(supP.unsqueeze(1), u10, v10),      # SUPPRESS region, advected
                    ampP - supP,                                    # net decision polarity at k-1
                    1.0 - probs[:, 0],                              # decision confidence (1-KEEP)
                    self._advect(resid[:, 0:1], u25, v25),          # applied residual, advected (per-poll flow)
                    self._advect(resid[:, 1:2], u10, v10),
                ], dim=1)                                           # [B,6,H,W]
            else:
                fb = torch.cat([probs, resid], dim=1)               # [B,K+P,H,W]
            fb = torch.where((lead_step <= 1).view(-1, 1, 1, 1), torch.zeros_like(fb), fb)
            if getattr(self, "force_zero_feedback", False):
                fb = torch.zeros_like(fb)     # P1 no-transfer probe: same weights & channel
                                              # count, ALL feedback zeroed post-assembly
            elif getattr(self, "force_zero_content", False):
                # P1 cleaner no-transfer: zero the transported CONTENT (decisions, event,
                # residual, activity, confidence, uncertainty) but KEEP the warp-valid
                # metadata channel, so the counterfactual removes information without also
                # telling the trunk "the whole domain is invalid" (a meta intervention).
                zfb = torch.zeros_like(fb)
                if _wv_local is not None:
                    zfb[:, _wv_local] = fb[:, _wv_local]
                fb = zfb
            lm = (lead_step > 1).view(-1, 1, 1).float()
            # consistency weight (statefix bug #1): confident KEEP cells must NOT be forced
            # to keep polarity continuity, so weight by activity*confidence, not activity
            # alone. Legacy used 1-p(KEEP) (activity), which pins even a sure KEEP.
            _conf = ((_activity * _confidence) if self.statefix
                     else (1.0 - probs[:, 0])) * lm
            _fe = None
            if self.film_stats:
                # pooled decision summaries -> decision-conditioned FiLM (belief state
                # modulates the whole computation, not just the input pixels)
                evf = torch.sigmoid(d["event_logits"].float())
                lm1 = (lead_step > 1).float().view(-1, 1)
                _fe = torch.stack([
                    (ampP - supP).mean(dim=(1, 2)),
                    (1.0 - probs[:, 0]).mean(dim=(1, 2)),
                    (evf[:, 0] > 0.5).float().mean(dim=(1, 2)),
                    (evf[:, 1] > 0.5).float().mean(dim=(1, 2)),
                    resid[:, 0].abs().mean(dim=(1, 2)),
                    resid[:, 1].abs().mean(dim=(1, 2)),
                ], dim=1) * lm1                                     # [B,6]
            # UNCERTAINTY feedback (uncfb_*): built from the SAME no-grad draft, and
            # transported by the same pollutant-specific flow + draft->target gap as
            # the action state. Kept in its own block (not the per-mode chain above)
            # so it composes with any action mode, including the controls.
            unc_fb = None
            if self.unc_fb_idx:
                gap_u = (lead_step - lead_prev).clamp(min=0, max=self.gap_cap)
                # u_flow_mult: inference-time U-only warp control (unset in training)
                _ufm = float(getattr(self, "u_flow_mult", 1.0))
                u25u = x[:, self.flow_uv_idx[0]].float() * self.flow_scale * _ufm
                v25u = x[:, self.flow_uv_idx[1]].float() * self.flow_scale * _ufm
                u10u = x[:, self.flow_uv_idx[2]].float() * self.flow_scale * _ufm
                v10u = x[:, self.flow_uv_idx[3]].float() * self.flow_scale * _ufm
                unc_fb = build_uncertainty_feedback(d, mode=self.unc_mode)
                unc_fb = transport_uncertainty_channels(
                    unc_fb, flow_u25=u25u, flow_v25=v25u,
                    flow_u10=u10u, flow_v10=v10u, gap_steps=gap_u,
                    mode=self.unc_mode, gap_cap=self.gap_cap)
                if self.unc_control == "shuffle":
                    # control: real uncertainty, spatial alignment DESTROYED (stats kept)
                    sh = (int(torch.randint(30, 90, (1,)).item()),
                          int(torch.randint(60, 160, (1,)).item()))
                    unc_fb = torch.roll(unc_fb, shifts=sh, dims=(-2, -1))
                elif self.unc_control == "zero":
                    # control: identical 2-pass compute, no uncertainty information
                    unc_fb = torch.zeros_like(unc_fb)
                elif self.unc_control == "mean":
                    # control: lead-conditioned climatological mean of the transported
                    # state — a NEUTRAL level (all-zero is a strong low-risk statement
                    # for probability-valued channels, not an absence of information)
                    mm = getattr(self, "unc_mean_map", None)
                    if mm is not None:
                        li = (lead_step.long().clamp(min=1) - 1).clamp(max=mm.shape[0] - 1)
                        unc_fb = mm.to(unc_fb.dtype)[li]
                # u_content_mult: inference-time dose knob on the transferred U
                # content (unset in training) -- the retraining-free operating-point
                # control that an implicit no-transfer model cannot offer.
                _ucm = float(getattr(self, "u_content_mult", 1.0))
                if _ucm != 1.0:
                    unc_fb = unc_fb * _ucm
                # lead<=1 has no previous decision -> no transported uncertainty either
                unc_fb = (unc_fb * lm.unsqueeze(1)).detach()
        # CRITICAL (see SelfPromptWrapper): weight casts cached under no_grad inside an
        # autocast region are detached; clear so the refine pass gets grad-tracked casts.
        torch.clear_autocast_cache()
        if self.feedback_content == "learned":
            # outside no_grad: the conv runs on DETACHED draft features, so only the
            # message head (and downstream refine trunk) get gradients. Channels are
            # advected to the target valid time like every hand-crafted map; the first
            # half rides the PM2.5 flow, the second half the PM10/dust flow.
            msg = torch.tanh(self.msg_head(_draft_feats.float()))
            n_fb = len(self.fb_idx)
            adv = []
            for c in range(msg.shape[1]):
                uu, vv = (u25, v25) if c < msg.shape[1] // 2 else (u10, v10)
                adv.append(self._advect_n(msg[:, c:c + 1], uu, vv, gap))
            msg = torch.stack(adv, dim=1)
            lm_ = (lead_step > 1).view(-1, 1, 1, 1).float()
            fb = msg[:, :n_fb] * lm_
            if self.unc_fb_idx:
                unc_fb = msg[:, n_fb:] * lm_          # NOT detached: grads reach msg_head
        # feedback dropout (guideline Section 7): during training, sometimes remove the
        # action content entirely so the trunk sees the g->0 (no-transfer) regime it will
        # be pushed into at test time; keeps that endpoint on-manifold.
        if self.training and self.feedback_dropout > 0:
            drop = (torch.rand(fb.shape[0], 1, 1, 1, device=fb.device) < self.feedback_dropout)
            fb = torch.where(drop, torch.zeros_like(fb), fb)
        if getattr(self, "trust_gate", False):
            gin = [fb.float()]
            if self.trust_gate_uncertainty and unc_fb is not None:
                gin.append(unc_fb.float())
            mls = float(getattr(self.inner, "max_lead_steps", 20))
            frac = lead_step.float() / mls
            ang = 2.0 * math.pi * frac
            lf3 = torch.stack([frac, torch.sin(ang), torch.cos(ang)], dim=1).view(
                fb.shape[0], 3, 1, 1).expand(fb.shape[0], 3, fb.shape[-2], fb.shape[-1])
            gin.append(lf3)
            g = torch.sigmoid(self.gate_net(torch.cat(gin, dim=1)))   # [B,1,H,W]
            fb = fb * g                                               # gate the action content
            out_gate = g                                             # expose for probes/loss
        else:
            out_gate = None
        # STATE-TRANSPLANT HOOKS (world-model P3): inference-time attributes, unset in
        # training. fb_override / unc_override replace the ASSEMBLED state exactly at
        # the injection point (post gate/dropout), so a donor's state, a climatological
        # state or a wrong-horizon state arrives through the identical interface.
        if getattr(self, "fb_override", None) is not None:
            fb = self.fb_override.to(device=fb.device, dtype=fb.dtype)
        # ACTION-SEMANTICS PROBES (inference-time, unset in training). The typed
        # action channels of the rand/statefix assembly are 0 ampP, 1 supP,
        # 2 polarity (amp-sup), 3 activity; 4-7 carry draft event probability and
        # the applied residual. p_act_swap exchanges the amplify and suppress
        # recommendations and negates the polarity (activity untouched) -> the
        # decision response must reverse if P is read as a typed action.
        # p_act_mult doses those four channels, p_content_mult the whole message
        # (the P-side analogue of u_content_mult).
        if fb is not None and fb.shape[1] >= 4:
            if getattr(self, "p_act_swap", False):
                fb = fb.clone()
                amp = fb[:, 0].clone()
                fb[:, 0] = fb[:, 1]
                fb[:, 1] = amp
                fb[:, 2] = -fb[:, 2]
            _pam = float(getattr(self, "p_act_mult", 1.0))
            if _pam != 1.0:
                fb = fb.clone()
                fb[:, :4] = fb[:, :4] * _pam
        _pcm = float(getattr(self, "p_content_mult", 1.0))
        if fb is not None and _pcm != 1.0:
            fb = fb * _pcm
        # INTERFACE ROBUSTNESS PROBE: additive noise scaled by each channel's own
        # spatial standard deviation, so the same relative corruption can be
        # applied to a structured state, a relayed field or a learned latent and
        # the degradation curves compared on equal terms.
        _fns = float(getattr(self, "fb_noise_scale", 0.0))
        if fb is not None and _fns > 0.0:
            sd = fb.float().flatten(2).std(-1).clamp_min(1e-6).view(
                fb.shape[0], fb.shape[1], 1, 1)
            fb = fb + torch.randn_like(fb.float()) * sd * _fns
        if unc_fb is not None and getattr(self, "unc_override", None) is not None:
            unc_fb = self.unc_override.to(device=unc_fb.device, dtype=unc_fb.dtype)
        if unc_fb is not None and _fns > 0.0:
            usd = unc_fb.float().flatten(2).std(-1).clamp_min(1e-6).view(
                unc_fb.shape[0], unc_fb.shape[1], 1, 1)
            unc_fb = unc_fb + torch.randn_like(unc_fb.float()) * usd * _fns
        x2 = x.clone()
        x2[:, self.fb_idx] = fb.to(x.dtype)
        if unc_fb is not None:
            x2[:, self.unc_fb_idx] = unc_fb.to(x.dtype)
        if self.unc_err_idx and self.flow_uv_idx:
            # transport the INIT-time CMAQ-reliability map to the VALID time: "where
            # the unreliable air mass will be when this forecast verifies".
            with torch.no_grad():
                kk = lead_step.clamp(min=0, max=8)
                u25a = x[:, self.flow_uv_idx[0]].float() * self.flow_scale
                v25a = x[:, self.flow_uv_idx[1]].float() * self.flow_scale
                u10a = x[:, self.flow_uv_idx[2]].float() * self.flow_scale
                v10a = x[:, self.flow_uv_idx[3]].float() * self.flow_scale
                a25 = self._advect_n(x[:, self.unc_err_idx[0]].float().unsqueeze(1), u25a, v25a, kk)
                a10 = self._advect_n(x[:, self.unc_err_idx[1]].float().unsqueeze(1), u10a, v10a, kk)
            x2[:, self.unc_err_idx[0]] = a25.to(x.dtype)
            x2[:, self.unc_err_idx[1]] = a10.to(x.dtype)
        if self.film_stats and _fe is not None:
            kw = dict(kw); kw["film_extra"] = _fe
        out = self.inner(x2, pm0_log, lead_step, **kw)
        if _adv_pol is not None:
            # transport-consistency targets: where the k-1 decision LANDS at valid time
            # (detached) — the refine action field can be pulled toward it by an optional
            # loss (decisions follow the flow unless the input says otherwise).
            out["draft_adv_polarity"] = _adv_pol * lm
            out["draft_conf"] = _conf
        if unc_fb is not None:
            out["transported_uncertainty"] = unc_fb      # analysis/calibration probes
        out["transported_action"] = fb                   # P state (transplant dumps)
        if out_gate is not None:
            out["trust_gate"] = out_gate
        if getattr(self, "return_state_debug", False):
            # EVALUATION-ONLY (attribute is never set in training). Exposes the draft
            # decode and the EXACT tensors that were written into the refine input at
            # x2[:, fb_idx] / x2[:, unc_fb_idx], so analysis code can plot the state the
            # target decode actually consumed instead of a recomputed approximation.
            # Purely additive: it runs AFTER self.inner and only copies tensors that
            # already exist, so every returned prediction is bit-identical with the
            # flag off.
            out["state_debug"] = self._pack_state_debug(d, lead_prev, gap, fb,
                                                        unc_fb, x, x2)
        return out

    @torch.no_grad()
    def _pack_state_debug(self, d, lead_prev, gap, fb, unc_fb, x, x2):
        """EVALUATION-ONLY state capture (see `return_state_debug`).

        Returns detached float32 CPU copies of the draft decode, of the assembled
        state, and of the state slices read back out of the refine input tensor, so a
        caller can prove that what it plots is what the refine pass consumed. The
        PRE-transport channels are not stored: every one of them is reconstructible
        from `draft_action_probs`, `draft_event_prob` and `draft_residual_log`, and
        letting the caller rebuild them is what makes the channel labelling checkable
        rather than asserted.
        """
        def cp(t):
            return None if t is None else t.detach().float().cpu()

        dbg = {"action_mode": str(self.mode), "unc_mode": str(self.unc_mode),
               "statefix": bool(self.statefix), "flow_scale": float(self.flow_scale),
               "gap_cap": int(self.gap_cap if self.statefix else 8),
               "fb_idx": list(self.fb_idx),
               "unc_fb_idx": list(self.unc_fb_idx) if self.unc_fb_idx else [],
               "draft_lead_step": cp(lead_prev), "gap_steps": cp(gap),
               "draft_pred_log": cp(d.get("pred_log")),
               "draft_mu_log": cp(d.get("mu_log")),
               "draft_residual_log": cp(d.get("residual_log")),
               "draft_action_probs": cp(d.get("action_probs")),
               "draft_event_prob": cp(torch.sigmoid(d["event_logits"].float())
                                      if d.get("event_logits") is not None else None),
               "P_injected": cp(fb), "U_injected": cp(unc_fb),
               "P_from_refine_input": cp(x2[:, self.fb_idx]),
               "U_from_refine_input": (cp(x2[:, self.unc_fb_idx])
                                       if self.unc_fb_idx else None)}
        for key, val in (d.get("mdn_stats") or {}).items():
            if key in ("pi", "mu1", "mu2", "p_exceed", "mean_log"):
                dbg[f"draft_mdn_{key}"] = cp(val)
        if self.unc_fb_idx:
            dbg["U_raw"] = cp(build_uncertainty_feedback(d, mode=self.unc_mode))
        if self.flow_uv_idx:
            # base flow (already scaled by flow_scale); the P/U warp multipliers are
            # kept separate so a caller can rebuild either transport exactly.
            for name, idx in (("u_pm2p5", 0), ("v_pm2p5", 1),
                              ("u_pm10", 2), ("v_pm10", 3)):
                dbg[f"flow_{name}"] = cp(x[:, self.flow_uv_idx[idx]].float()
                                         * self.flow_scale)
            dbg["p_flow_mult"] = float(getattr(self, "p_flow_mult", 1.0))
            dbg["u_flow_mult"] = float(getattr(self, "u_flow_mult", 1.0))
        return dbg


class SelfPromptWrapper(nn.Module):
    """Draft-and-refine SELF-PROMPT (v2 of the flow visual prompt).

    Pass 1 (no-grad DRAFT): run the inner model at lead-1 with the self channels still
    zero -> the model's own prediction for the PREVIOUS lead. Pass 2 (REFINE): fill the
    self channels with (a) the draft field (standardized log), (b) the predicted
    evolution draft-init (clamped log delta), (c) the draft advected ONE step along the
    v1 flow channels — then run the inner model at the requested lead. For lead 1 the
    draft is the persistence base itself (delta 0). Exactly TWO passes per sample at
    train AND eval (identical protocol, no train/test mismatch, no autoregression).

    The wrapper owns no parameters; checkpoints store the INNER model's state_dict.
    """

    def __init__(self, inner: nn.Module, self_idx, flow_uv_idx, norm_mean, norm_std,
                 flow_scale: float = 6.0, mode: str = "v2"):
        super().__init__()
        self.inner = inner
        self.self_idx = list(self_idx)            # v2: prev/dprev/adv (6) | v3: u,v/ev/dprev (8)
        self.flow_uv_idx = list(flow_uv_idx)      # 4 channels: u25, v25, u10, v10
        self.register_buffer("nm", torch.tensor(norm_mean, dtype=torch.float32))   # [2]
        self.register_buffer("ns", torch.tensor(norm_std, dtype=torch.float32))    # [2]
        self.flow_scale = float(flow_scale)
        self.mode = str(mode)

    @property
    def q_levels(self):
        return getattr(self.inner, "q_levels", ())

    def _fill(self, x, draft_log, pm0_log):
        B, _, Hh, Ww = x.shape
        prev_std = (draft_log - self.nm.view(1, 2, 1, 1)) / self.ns.view(1, 2, 1, 1)
        dprev = (draft_log - pm0_log[:, :2]).clamp(-2.0, 2.0)
        # advect the draft one more step along the v1 flow (backward warp, grid_sample)
        u25 = x[:, self.flow_uv_idx[0]] * self.flow_scale
        v25 = x[:, self.flow_uv_idx[1]] * self.flow_scale
        u10 = x[:, self.flow_uv_idx[2]] * self.flow_scale
        v10 = x[:, self.flow_uv_idx[3]] * self.flow_scale
        yy, xx = torch.meshgrid(torch.arange(Hh, device=x.device, dtype=x.dtype),
                                torch.arange(Ww, device=x.device, dtype=x.dtype), indexing="ij")
        adv = []
        for pi, (uu, vv) in enumerate(((u25, v25), (u10, v10))):
            gx = 2.0 * (xx.unsqueeze(0) - uu) / max(Ww - 1, 1) - 1.0
            gy = 2.0 * (yy.unsqueeze(0) - vv) / max(Hh - 1, 1) - 1.0
            g = torch.stack([gx, gy], dim=-1)                     # [B,H,W,2]
            a = F.grid_sample(draft_log[:, pi:pi + 1], g, mode="bilinear",
                              padding_mode="border", align_corners=True)[:, 0]
            adv.append((a - self.nm[pi]) / self.ns[pi])
        x = x.clone()
        x[:, self.self_idx] = torch.stack(
            [prev_std[:, 0], prev_std[:, 1], dprev[:, 0], dprev[:, 1], adv[0], adv[1]], dim=1
        ).to(x.dtype)
        return x

    def _fill_v3(self, x, draft_log, pm0_log, lead_step):
        """KNOWLEDGE-form prompt: per pollutant (a) PREDICTED-MOTION arrows u,v between
        init and the draft (per-step, /6-normalized like the v1 flow channels), (b) the
        draft's EVENT-PROBABILITY map (soft exceedance — the decision-relevant summary),
        (c) the predicted tendency draft-init. No raw field copy: the model already
        computes fields internally; the prompt carries distilled decisions + dynamics."""
        thr = torch.tensor([35.0, 80.0], device=x.device)
        temp = torch.tensor([10.0, 20.0], device=x.device)
        steps = (lead_step - 1).clamp(min=1).view(-1, 1, 1).float()
        ch, cf = [], []
        want_conf = self.mode == "v3u"
        for pi in range(2):
            r = _torch_block_flow(pm0_log[:, pi].float(), draft_log[:, pi],
                                  return_conf=want_conf)
            u, v = r[0], r[1]
            ch += [torch.clamp(u / steps / 6.0, -1, 1), torch.clamp(v / steps / 6.0, -1, 1)]
            if want_conf:
                cf.append(r[2])
        if want_conf:
            # UNCERTAINTY ON THE MOTION. The arrows say where the model thinks the plume
            # goes; these say how much the match that produced them can be believed. They
            # are kept SEPARATE from the arrows rather than multiplied into them because a
            # product collapses two different states -- "the plume is not moving" and "the
            # motion is unreadable" would both arrive as zero, and only the first of those
            # is a reason to trust a stationary forecast.
            x = x.clone()
            x[:, self.self_idx] = torch.stack(ch + cf, dim=1).to(x.dtype)
            return x
        # v3m stops here. The event-probability and tendency groups below DUPLICATE state
        # this configuration already transfers -- mdnstate6 carries p_exceed per pollutant
        # and actfb carries the applied log-residual -- so including them makes a win
        # unattributable to the motion, which is the only new quantity. Motion-only is the
        # arm the claim rests on; v3 is kept as the more-information upper bound.
        if self.mode == "v3m":
            x = x.clone()
            x[:, self.self_idx] = torch.stack(ch, dim=1).to(x.dtype)
            return x
        dug = torch.expm1(torch.clamp(draft_log, -20.0, 8.6))
        for pi in range(2):
            ch.append(torch.sigmoid((dug[:, pi] - thr[pi]) / temp[pi]))
        dprev = (draft_log - pm0_log[:, :2]).clamp(-2.0, 2.0)
        ch += [dprev[:, 0], dprev[:, 1]]
        x = x.clone()
        x[:, self.self_idx] = torch.stack(ch, dim=1).to(x.dtype)
        return x

    def forward(self, x, pm0_log, lead_step, **kw):
        lead_prev = (lead_step - 1).clamp(min=1)
        with torch.no_grad():
            d = self.inner(x, pm0_log, lead_prev)["pred_log"].float()
            is_first = (lead_step <= 1).view(-1, 1, 1, 1)
            draft = torch.where(is_first, pm0_log[:, :2].float(), d)   # lead1: persistence draft
        # CRITICAL: inside an enclosing torch.autocast region, weight casts created during
        # the no_grad draft above are CACHED WITHOUT autograd history; the refine pass would
        # silently reuse those detached casts and every conv weight would receive ZERO
        # gradient (verified: heads stayed exactly 0 for 3 epochs). Clearing the cache
        # forces fresh, grad-tracked casts for the refine pass. No-op outside autocast.
        torch.clear_autocast_cache()
        if self.mode in ("v3", "v3m", "v3u"):
            return self.inner(self._fill_v3(x, draft, pm0_log, lead_step), pm0_log, lead_step, **kw)
        return self.inner(self._fill(x, draft, pm0_log), pm0_log, lead_step, **kw)


def build_model(name: str, cin: int, num_pollutants: int = 2, *,
                feedback_inject: str = "input", fbinj_idx=None,
                width: Optional[int] = None, drop: float = 0.05,
                max_lead_steps: int = 20, n_blocks: int = 9,
                dilations: Optional[Sequence[int]] = None,
                event_head: bool = True, bounded_residual: bool = False,
                residual_scale_init: float = 0.07, temporal_encoder: str = "none",
                hist_layout: Optional[Sequence[int]] = None, action_head: bool = False,
                action_scale_init: float = 0.12, action_gated: bool = False,
                action_pollutant_specific: bool = False,
                physchem_repa: bool = False, global_mixer: str = "none",
                object_action: bool = False, fine_coarse_head: bool = False,
                fine_coarse_interact: bool = False, event_bias: bool = False,
                event_dual: bool = False, action_levels: str = "v1",
                world_state: bool = False, action_moe: int = 0, film_extra_dim: int = 0,
                cond_branch: str = "none", cond_idx=None, cond_inject: str = "std",
                cond_lead_gate: bool = False, cond_head_split: bool = False,
                cond_xattn: bool = False,
                chem_gate: bool = False, chem_idx=None, chem_route: bool = False,
                chem_gate_width: int = 32, dust_thr: float = DUST_COARSE_FRAC_THR,
                use_afno: bool = False, quantile_head: bool = False,
                quantile_levels: Sequence[float] = (0.25, 0.75, 0.9),
                coarse_additive: bool = False, coarse_gate_kernel: int = 63,
                joint_decode: bool = False,
                unc_mdn: bool = False, mdn_pi_init: float = 0.10,
                det_two_state: bool = False,
                mdn_delta_init: float = 0.50, mdn_kappa_init: float = 0.4,
                mdn_margin_free: bool = False,
                margin_station_gate: bool = False, margin_station_kappa: bool = False,
                station_idx=None, mdn_faithful: bool = False,
                mdn_mean_preserving: bool = False, mdn_decision: str = "margin",
                thresholds: Optional[Sequence[float]] = None) -> nn.Module:
    name = name.lower()
    if name == "tiny_wm":
        return TinyWM(cin, num_pollutants=num_pollutants, width=width or 48, drop=drop)
    if name in ("lead_film_dilated", "lead_film_dilated_wide", "cmaq_speciated"):
        w = width or (96 if name.endswith("wide") else 64)
        dil = tuple(dilations) if dilations else (1, 2, 4, 8, 16, 8, 4, 2, 1)
        return LeadFiLMResDilatedCNN(
            cin, num_pollutants=num_pollutants, width=w, n_blocks=n_blocks,
            feedback_inject=feedback_inject, fbinj_idx=fbinj_idx,
            dilations=dil, drop=drop, max_lead_steps=max_lead_steps, event_head=event_head,
            bounded_residual=bounded_residual, residual_scale_init=residual_scale_init,
            temporal_encoder=temporal_encoder, hist_layout=hist_layout,
            action_head=action_head, action_scale_init=action_scale_init,
            action_gated=action_gated, action_pollutant_specific=action_pollutant_specific,
            physchem_repa=physchem_repa,
            global_mixer=global_mixer, object_action=object_action,
            fine_coarse_head=fine_coarse_head, fine_coarse_interact=fine_coarse_interact,
            event_bias=event_bias, event_dual=event_dual, action_levels=action_levels,
            world_state=world_state, action_moe=action_moe, film_extra_dim=film_extra_dim,
            cond_branch=cond_branch, cond_idx=cond_idx, cond_inject=cond_inject,
            cond_lead_gate=cond_lead_gate, cond_head_split=cond_head_split,
            cond_xattn=cond_xattn,
            chem_gate=chem_gate, chem_idx=chem_idx, chem_route=chem_route,
            chem_gate_width=chem_gate_width, dust_thr=dust_thr,
            speciated=(name == "cmaq_speciated"),
            quantile_head=quantile_head, quantile_levels=quantile_levels,
            coarse_additive=coarse_additive, coarse_gate_kernel=coarse_gate_kernel,
            joint_decode=joint_decode,
            unc_mdn=unc_mdn, det_two_state=det_two_state, mdn_pi_init=mdn_pi_init, mdn_delta_init=mdn_delta_init,
            mdn_kappa_init=mdn_kappa_init, mdn_margin_free=mdn_margin_free,
            margin_station_gate=margin_station_gate,
            margin_station_kappa=margin_station_kappa, station_idx=station_idx,
            mdn_faithful=mdn_faithful, mdn_mean_preserving=mdn_mean_preserving,
            mdn_decision=mdn_decision, thresholds=thresholds)
    if name in ("cmaq_convnext_fpn", "cmaq_convnext_fpn_afno"):
        w = width or 96
        return CMAQConvNeXtFPN(
            cin, num_pollutants=num_pollutants, width=w, drop=drop, max_lead_steps=max_lead_steps,
            event_head=event_head, bounded_residual=bounded_residual,
            residual_scale_init=residual_scale_init, temporal_encoder=temporal_encoder,
            hist_layout=hist_layout, use_afno=use_afno or name.endswith("afno"),
            action_head=action_head, action_scale_init=action_scale_init,
            action_gated=action_gated)
    raise ValueError(f"unknown model name: {name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
