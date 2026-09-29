"""Reference helpers for adding uncertainty channels to action feedback."""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F


def normalized_action_entropy(action_probs: torch.Tensor) -> torch.Tensor:
    """Return [B,1,H,W] entropy in [0,1] for K action probabilities."""
    p = action_probs.float().clamp_min(1e-6)
    k = p.shape[1]
    h = -(p * p.log()).sum(dim=1, keepdim=True)
    return h / math.log(max(k, 2))


def event_variance(prob: torch.Tensor) -> torch.Tensor:
    """Bernoulli variance scaled to [0,1], maximal at p=0.5."""
    return 4.0 * prob.float().clamp(0.0, 1.0) * (1.0 - prob.float().clamp(0.0, 1.0))


def stable_log_total_variance(total_var: torch.Tensor) -> torch.Tensor:
    """Bound the positive MDN variance map for use as a neural input channel."""
    return torch.tanh(0.5 * torch.log1p(total_var.float().clamp_min(0.0)))


def build_uncertainty_feedback(draft: dict[str, torch.Tensor],
                               mode: str = "proxy3") -> torch.Tensor:
    """Build uncertainty channels before spatial transport.

    proxy3:    [action entropy, event variance PM2.5, event variance PM10]
    mdn5:      [action entropy, mixture entropy x2, between-mode sigma x2]
    mdn7:      mdn5 + MDN p-exceed variance x2
    mdnstate6: [pi x2, tanh(delta) x2, p_exceed x2] -- the draft's PREDICTIVE STATE
               (upper-mode weight / mode gap / exact exceedance prob per pollutant),
               not its dispersion; B0 probes ranked this signal above dispersion.

    ONLY the dispersion modes read the action distribution. proxy3, mdn5 and mdn7
    open with the action entropy; mdnstate6 and mdnstate4 carry the mixture's own
    state and never touch it. Requiring action_probs for all five was a leftover
    from when proxy3 was the only mode, and it is not free: it made the uncertainty
    transfer unreachable without an action head, so the factorial could not have a
    U cell that transfers, and the coupling read as though the uncertainty were
    somehow derived from the action state. It is not -- pi, delta and the sigmas
    are 1x1 convs on the trunk features (wm_uncertainty.py:127-131), and the only
    action dependency anywhere in the transferred state is that mu1 anchors on the
    action-corrected point field, which reaches p_exceed alone.
    """
    def _action_h():
        if draft.get("action_probs") is None:
            raise RuntimeError(f"{mode} reads the action distribution and needs an "
                               "action head in the draft.")
        return normalized_action_entropy(draft["action_probs"])

    if mode == "proxy3":
        if draft.get("event_logits") is None:
            raise RuntimeError("proxy3 requires event_logits.")
        p_event = torch.sigmoid(draft["event_logits"].float())
        return torch.cat([_action_h(), event_variance(p_event)], dim=1)

    stats = draft.get("mdn_stats")
    if stats is None or "p_exceed" not in stats:
        raise RuntimeError(f"{mode} requires mdn_stats with p_exceed.")
    p_exc = stats["p_exceed"].float()
    if mode == "mdnstate6":
        pi = stats["pi"].float().clamp(0.0, 1.0)
        delta = torch.tanh((stats["mu2"].float() - stats["mu1"].float()).clamp_min(0.0))
        return torch.cat([pi, delta, p_exc.clamp(0.0, 1.0)], dim=1)
    if mode == "mdnstate4":
        pi = stats["pi"].float().clamp(0.0, 1.0)
        delta = torch.tanh((stats["mu2"].float() - stats["mu1"].float()).clamp_min(0.0))
        return torch.cat([pi, delta], dim=1)
    mix_entropy = stats["mixture_entropy"].float().clamp(0.0, 1.0)
    between_sigma = torch.tanh(torch.sqrt(stats["between_var"].float().clamp_min(0.0)))
    parts = [_action_h(), mix_entropy, between_sigma]
    if mode == "mdn7":
        parts.append(event_variance(p_exc))
    if mode not in ("mdn5", "mdn7"):
        raise ValueError(f"Unknown uncertainty feedback mode: {mode}")
    return torch.cat(parts, dim=1)


def advect_field(field: torch.Tensor, u: torch.Tensor, v: torch.Tensor,
                  gap_steps: torch.Tensor, gap_cap: int = 8) -> torch.Tensor:
    """One-shot backward semi-Lagrangian warp for a per-sample lead gap.

    field: [B,C,H,W]
    u,v:   [B,H,W] in full-resolution grid cells per 6 h step
    gap_steps: [B] integer/float lead-step distance
    """
    b, _, h, w = field.shape
    dtype = field.dtype
    gap = gap_steps.float().clamp(min=0.0, max=float(gap_cap)).view(b, 1, 1)
    yy, xx = torch.meshgrid(
        torch.arange(h, device=field.device, dtype=dtype),
        torch.arange(w, device=field.device, dtype=dtype),
        indexing="ij",
    )
    xsrc = xx.unsqueeze(0) - gap * u.to(dtype)
    ysrc = yy.unsqueeze(0) - gap * v.to(dtype)
    gx = 2.0 * xsrc / max(w - 1, 1) - 1.0
    gy = 2.0 * ysrc / max(h - 1, 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1)
    return F.grid_sample(field, grid, mode="bilinear",
                         padding_mode="border", align_corners=True)


def transport_uncertainty_channels(uncertainty: torch.Tensor,
                                   flow_u25: torch.Tensor,
                                   flow_v25: torch.Tensor,
                                   flow_u10: torch.Tensor,
                                   flow_v10: torch.Tensor,
                                   gap_steps: torch.Tensor,
                                   mode: str,
                                   gap_cap: int = 8) -> torch.Tensor:
    """Transport channels with pollutant-specific flows.

    Channel layout:
      proxy3:    [action_entropy, event_var25, event_var10]
      mdn5:      [action_entropy, mix_entropy25, mix_entropy10, between_sigma25, between_sigma10]
      mdn7:      mdn5 + [p_exceed_var25, p_exceed_var10]
      mdnstate6: [pi25, pi10, delta25, delta10, p_exc25, p_exc10] -- three
                 per-pollutant pairs, each advected by its own pollutant flow
    """
    if mode in ("mdnstate6", "mdnstate4"):
        result = []
        for c in range(0, 6 if mode == "mdnstate6" else 4, 2):
            result.append(advect_field(uncertainty[:, c:c + 1], flow_u25, flow_v25,
                                       gap_steps, gap_cap))
            result.append(advect_field(uncertainty[:, c + 1:c + 2], flow_u10, flow_v10,
                                       gap_steps, gap_cap))
        return torch.cat(result, dim=1)
    # Shared action entropy uses PM10/coarse flow because the action head is most
    # strongly tied to PM10 dust transport in this task.
    result = [advect_field(uncertainty[:, 0:1], flow_u10, flow_v10,
                            gap_steps, gap_cap)]
    result.append(advect_field(uncertainty[:, 1:2], flow_u25, flow_v25,
                               gap_steps, gap_cap))
    result.append(advect_field(uncertainty[:, 2:3], flow_u10, flow_v10,
                               gap_steps, gap_cap))
    if mode in ("mdn5", "mdn7"):
        result.append(advect_field(uncertainty[:, 3:4], flow_u25, flow_v25,
                                   gap_steps, gap_cap))
        result.append(advect_field(uncertainty[:, 4:5], flow_u10, flow_v10,
                                   gap_steps, gap_cap))
    if mode == "mdn7":
        result.append(advect_field(uncertainty[:, 5:6], flow_u25, flow_v25,
                                   gap_steps, gap_cap))
        result.append(advect_field(uncertainty[:, 6:7], flow_u10, flow_v10,
                                   gap_steps, gap_cap))
    return torch.cat(result, dim=1)
