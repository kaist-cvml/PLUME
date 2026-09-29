"""Minimal uncertainty modules ported from port_fc_line.

This file intentionally contains only the 2-component MDN pieces needed by the
CNN direct-lead action-feedback model. It does not include the unrelated WM
stepper, Koopman, flow sampler, or decision adapter from the source branch.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_SQRT2 = math.sqrt(2.0)


def gaussian_exceed_prob(mu: torch.Tensor, sigma: torch.Tensor,
                         threshold: torch.Tensor | float) -> torch.Tensor:
    """Stable P[N(mu, sigma^2) > threshold]."""
    tau = torch.as_tensor(threshold, dtype=mu.dtype, device=mu.device)
    z = (tau - mu) / (sigma.clamp_min(1e-6) * _SQRT2)
    return 0.5 * torch.erfc(z)


def mixture_exceed_prob(pi: torch.Tensor, mu1: torch.Tensor, mu2: torch.Tensor,
                        sigma1: torch.Tensor, sigma2: torch.Tensor,
                        threshold: torch.Tensor | float) -> torch.Tensor:
    return ((1.0 - pi) * gaussian_exceed_prob(mu1, sigma1, threshold)
            + pi * gaussian_exceed_prob(mu2, sigma2, threshold))


def mean_preserving_components(mean: torch.Tensor, pi: torch.Tensor,
                               delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two ordered components whose mixture mean equals `mean` exactly."""
    mu1 = mean - pi * delta
    mu2 = mean + (1.0 - pi) * delta
    return mu1, mu2


def mdn_statistics(mu1: torch.Tensor, mu2: torch.Tensor,
                   sigma1: torch.Tensor, sigma2: torch.Tensor,
                   pi: torch.Tensor,
                   thresholds_log: Optional[torch.Tensor] = None,
                   eps: float = 1e-6) -> dict[str, torch.Tensor]:
    """Read-only uncertainty statistics for a two-component Gaussian mixture."""
    mu1 = mu1.float()
    mu2 = mu2.float()
    sigma1 = sigma1.float().clamp_min(eps)
    sigma2 = sigma2.float().clamp_min(eps)
    pi = pi.float().clamp(eps, 1.0 - eps)
    delta = mu2 - mu1

    mean = (1.0 - pi) * mu1 + pi * mu2
    within_var = (1.0 - pi) * sigma1.square() + pi * sigma2.square()
    between_var = pi * (1.0 - pi) * delta.square()
    total_var = within_var + between_var
    mixture_entropy = -((1.0 - pi) * torch.log(1.0 - pi)
                        + pi * torch.log(pi)) / math.log(2.0)
    between_ratio = between_var / (total_var + eps)

    out = {
        "mean_log": mean,
        "within_var": within_var,
        "between_var": between_var,
        "total_var": total_var,
        "sigma_total": torch.sqrt(total_var + eps),
        "mixture_entropy": mixture_entropy,
        "between_ratio": between_ratio,
        "pi": pi,
        "mu1": mu1,
        "mu2": mu2,
        "sigma1": sigma1,
        "sigma2": sigma2,
    }
    if thresholds_log is not None:
        tau = thresholds_log.to(device=mu1.device, dtype=mu1.dtype)
        if tau.dim() == 1:
            tau = tau.view(1, -1, 1, 1)
        out["p_exceed"] = mixture_exceed_prob(pi, mu1, mu2, sigma1, sigma2, tau)
    return out


class TwoComponentMDNHead(nn.Module):
    """Calibrated distribution branch around an existing point forecast.

    The point forecast is not replaced. With faithful=True, both the trunk
    feature and mean are detached before entering the distribution branch, so
    NLL/Brier losses train only the MDN head.
    """

    def __init__(self, width: int, num_pollutants: int = 2,
                 pi_init: float = 0.10, delta_init: float = 0.50,
                 faithful: bool = True, mean_preserving: bool = True):
        super().__init__()
        self.faithful = bool(faithful)
        # mean_preserving=False reproduces the source line's fc57 parameterization
        # (mu1 = point field, mu2 = mu1 + delta, mean = mu1 + pi*delta), where the
        # mixture mean is ALLOWED to sit above the point field -- required when the
        # between-mode margin is the decision axis. True = the spec's calibration
        # branch: (1-pi)mu1 + pi*mu2 == point field exactly, so adding the head
        # cannot shift the deterministic forecast.
        self.mean_preserving = bool(mean_preserving)
        self.num_pollutants = int(num_pollutants)

        self.pi_head = nn.Conv2d(width, num_pollutants, 1)
        self.delta_head = nn.Conv2d(width, num_pollutants, 1)
        self.log_sigma1_head = nn.Conv2d(width, num_pollutants, 1)
        self.log_sigma2_head = nn.Conv2d(width, num_pollutants, 1)

        for module in (self.pi_head, self.delta_head,
                       self.log_sigma1_head, self.log_sigma2_head):
            nn.init.zeros_(module.weight)

        p0 = min(max(float(pi_init), 1e-3), 1.0 - 1e-3)
        nn.init.constant_(self.pi_head.bias, math.log(p0 / (1.0 - p0)))
        nn.init.constant_(self.delta_head.bias, math.log(math.expm1(float(delta_init))))
        nn.init.constant_(self.log_sigma1_head.bias, -1.2)
        nn.init.constant_(self.log_sigma2_head.bias, -1.2)

    def forward(self, features: torch.Tensor, point_mean_log: torch.Tensor,
                thresholds_log: torch.Tensor) -> dict[str, torch.Tensor]:
        features_dist = features.detach() if self.faithful else features
        mean_dist = point_mean_log.detach() if self.faithful else point_mean_log

        pi = torch.sigmoid(self.pi_head(features_dist).float())
        delta = F.softplus(self.delta_head(features_dist).float())
        sigma1 = torch.exp(self.log_sigma1_head(features_dist).float().clamp(-3.0, 1.5))
        sigma2 = torch.exp(self.log_sigma2_head(features_dist).float().clamp(-3.0, 1.5))
        if self.mean_preserving:
            mu1, mu2 = mean_preserving_components(mean_dist.float(), pi, delta)
        else:
            mu1 = mean_dist.float()
            mu2 = mu1 + delta
        stats = mdn_statistics(mu1, mu2, sigma1, sigma2, pi,
                               thresholds_log=thresholds_log)
        return {
            "mdn_pi": pi,
            "mdn_delta": delta,
            "mdn_mu1": mu1,
            "mdn_mu2": mu2,
            "mdn_sigma1": sigma1,
            "mdn_sigma2": sigma2,
            "mdn_stats": stats,
        }


class DetTwoStateHead(nn.Module):
    """Deterministic two-state MEAN control (matched to the MDN's pi/delta parameterization).

    pred_log = mu_base + sigmoid(a) * softplus(d)

    This is exactly the mixture-EXPECTATION correction of TwoComponentMDNHead (mu1 + pi*delta
    in non-mean-preserving mode) with sigmoid(a) playing the role of pi and softplus(d) the
    role of delta -- but with NO sigma heads, NO mixture NLL, NO p_exceed. So it isolates
    "does the mode-aware gated mean correction alone account for the point-forecast gain?"
    from "does the probabilistic distribution add anything". The a/d heads are initialised
    IDENTICALLY to the MDN's pi/delta heads so the two share the exact mean parameterization
    at step 0; the only structural difference is the absence of the distribution + NLL.
    """

    def __init__(self, width: int, num_pollutants: int = 2,
                 pi_init: float = 0.10, delta_init: float = 0.50):
        super().__init__()
        self.a_head = nn.Conv2d(width, num_pollutants, 1)      # <-> pi
        self.d_head = nn.Conv2d(width, num_pollutants, 1)      # <-> delta
        for m in (self.a_head, self.d_head):
            nn.init.zeros_(m.weight)
        p0 = min(max(float(pi_init), 1e-3), 1.0 - 1e-3)
        nn.init.constant_(self.a_head.bias, math.log(p0 / (1.0 - p0)))
        nn.init.constant_(self.d_head.bias, math.log(math.expm1(float(delta_init))))

    def forward(self, features: torch.Tensor, point_mean_log: torch.Tensor) -> dict:
        a = torch.sigmoid(self.a_head(features))
        d = F.softplus(self.d_head(features))
        shift = a * d
        return {"pred_log": point_mean_log + shift, "det_mu_base": point_mean_log,
                "det_a": a, "det_d": d, "det_shift": shift}
