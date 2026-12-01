"""Pure-torch contact planning + reward math (no mjlab dependency)."""

from __future__ import annotations

import math
from typing import Any

import torch

NUM_FEET = 4
NUM_SWITCHES = 2  # Horizon of two contact switches (current + next).
FOOT_ORDER = ("FL", "FR", "RL", "RR")

GAITS = ("trot", "pace", "bound", "jump", "crawl")

GAIT_PATTERNS: dict[str, list[list[int]]] = {
  "trot": [[1, 0, 0, 1], [0, 1, 1, 0]],  # Diagonal pairs.
  "pace": [[1, 0, 1, 0], [0, 1, 0, 1]],  # Lateral pairs.
  "bound": [[1, 1, 0, 0], [0, 0, 1, 1]],  # Front / hind pairs.
  "jump": [[1, 1, 1, 1], [0, 0, 0, 0]],  # Full flight phase.
  "crawl": [[0, 1, 1, 1], [1, 1, 1, 0], [1, 0, 1, 1], [1, 1, 0, 1]],
}

GO2_HIP_X = (0.1934, 0.1934, -0.1934, -0.1934)
SIDE = (1.0, -1.0, 1.0, -1.0)  # Left +, right -.
PAIR = (0, 0, 1, 1)  # 0 = front pair, 1 = hind pair.


def _validate_patterns() -> None:
  for name, pat in GAIT_PATTERNS.items():
    for foot in range(NUM_FEET):
      swings = sum(1 - row[foot] for row in pat)
      if swings != 1:
        raise ValueError(f"Gait '{name}': foot {foot} swings {swings}x per period.")


_validate_patterns()


def yaw_from_quat_wxyz(quat: torch.Tensor) -> torch.Tensor:
  """Heading (yaw) of a MuJoCo ``(w, x, y, z)`` quaternion, ``[..., 4] -> [...]``."""
  w, x, y, z = quat.unbind(-1)
  return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def rot2d(yaw: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
  """Rotate ``xy [..., 2]`` by ``yaw`` (broadcast over the leading dims)."""
  c, s = torch.cos(yaw), torch.sin(yaw)
  x, y = xy[..., 0], xy[..., 1]
  return torch.stack([c * x - s * y, s * x + c * y], dim=-1)


def unit(yaw: torch.Tensor) -> torch.Tensor:
  return torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1)


def arc_displacement(
  theta0: torch.Tensor, w: torch.Tensor, v: torch.Tensor, tau: torch.Tensor
) -> torch.Tensor:
  """Exact displacement ``[n, 2]`` after ``tau`` switches along a constant-
  curvature path: speed ``v`` and yaw rate ``w`` (both per switch), initial
  travel direction ``theta0``.
  """
  eps = 1e-6
  straight = torch.abs(w) < eps
  w_safe = torch.where(straight, torch.full_like(w, eps), w)
  th1 = theta0 + w_safe * tau
  r = v / w_safe
  arc = torch.stack(
    [r * (torch.sin(th1) - torch.sin(theta0)), r * (torch.cos(theta0) - torch.cos(th1))],
    dim=-1,
  )
  line = (v * tau).unsqueeze(-1) * unit(theta0)
  return torch.where(straight.unsqueeze(-1), line, arc)


def proximity_kernel(dist: torch.Tensor, sigma_sq: float, kernel: str) -> torch.Tensor:
  """Spatial kernel of Eq. 1-2."""
  if sigma_sq <= 0.0:
    raise ValueError(f"sigma_sq must be > 0, got {sigma_sq}.")
  if kernel == "l2":
    return torch.exp(-dist / sigma_sq)
  if kernel == "gaussian":
    return torch.exp(-torch.square(dist) / sigma_sq)
  raise ValueError(f"Unknown kernel '{kernel}' (expected 'l2' or 'gaussian').")


def phase_masks(
  i_con1: torch.Tensor, i_act: torch.Tensor, s: torch.Tensor, delta: float | torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Boolean reach / hold / detach masks ``[N, F]`` of Eq. 1-3."""
  s_ = s.unsqueeze(-1)
  delta_ = delta.unsqueeze(-1) if isinstance(delta, torch.Tensor) and delta.dim() == 1 else delta
  swing = i_con1 < 0.5
  act = i_act > 0.5
  reach = swing & (s_ <= delta_)
  hold = (~swing) & act
  detach = swing & (~act) & (s_ > delta_)
  return reach, hold, detach


class GaitPlanner:
  """Prespecified contact planner (the paper's "high-level planner")."""

  def __init__(
    self,
    cfg: Any,
    num_envs: int,
    device: str | torch.device,
    hip_x: tuple[float, ...] = GO2_HIP_X,
    generator: torch.Generator | None = None,
  ):
    N, dev = num_envs, device
    self.cfg = cfg
    self.num_envs = N
    self.device = dev
    self._generator = generator
    g = generator

    def U(shape, lo_hi):
      lo, hi = lo_hi
      return torch.rand(shape, device=dev, generator=g) * (hi - lo) + lo

    self._hip_x = torch.tensor(hip_x, device=dev)
    self._side = torch.tensor(SIDE, device=dev)
    self._pair = torch.tensor(PAIR, device=dev, dtype=torch.long)

    periods = [len(GAIT_PATTERNS[name]) for name in GAITS]
    self._periods = torch.tensor(periods, device=dev, dtype=torch.long)
    max_p = max(periods)
    pats = torch.zeros(len(GAITS), max_p, NUM_FEET, device=dev)
    for gi, name in enumerate(GAITS):
      pat = GAIT_PATTERNS[name]
      for k in range(max_p):
        pats[gi, k] = torch.tensor(pat[k % len(pat)], dtype=torch.float, device=dev)
    self._patterns = pats  # [G, max_p, 4]

    allowed = tuple(cfg.gaits) if cfg.gaits is not None else GAITS
    unknown = set(allowed) - set(GAITS)
    if unknown:
      raise ValueError(f"Unknown gaits {sorted(unknown)}; choose from {GAITS}.")
    allowed_ids = torch.tensor([GAITS.index(x) for x in allowed], device=dev)
    self._allowed_ids = allowed_ids
    self.gait = allowed_ids[
      torch.randint(0, len(allowed_ids), (N,), device=dev, generator=g)
    ]
    self.stride = U((N, 2), cfg.stride_length_range)  # [N, (front, hind)]
    self.stance = U((N, 2), cfg.stance_width_range)  # [N, (front, hind)]
    self.leg_off = U((N, NUM_FEET, 2), cfg.leg_offset_range)  # [N, 4, (lon, lat)]
    use_yaw_rate = torch.rand(N, device=dev, generator=g) < cfg.rel_yaw_rate_envs
    self.use_yaw_rate = use_yaw_rate
    self.heading_off = torch.where(
      use_yaw_rate, torch.zeros(N, device=dev), U((N,), cfg.heading_range)
    )
    self.yaw_rate = torch.where(
      use_yaw_rate, U((N,), cfg.yaw_rate_range), torch.zeros(N, device=dev)
    )
    lo, hi = cfg.resampling_time_range
    self.switch_dt = 0.5 * (lo + hi)  # Nominal command duration S.
    self.env_switch_dt: torch.Tensor | None = None

    self.ref_xy = torch.zeros(N, 2, device=dev)
    self.ref_yaw = torch.zeros(N, device=dev)
    self.switch = torch.zeros(N, device=dev, dtype=torch.long)
    self.foot_xy = torch.zeros(N, NUM_FEET, 2, device=dev)  # p1 (world xy)
    self.prev_foot_xy = torch.zeros(N, NUM_FEET, 2, device=dev)  # lift-off xy
    self.next_xy = torch.zeros(N, NUM_FEET, 2, device=dev)  # p2 (world xy)
    self.cur_contact = torch.zeros(N, NUM_FEET, device=dev)  # I^con_1
    self.next_contact = torch.zeros(N, NUM_FEET, device=dev)  # I^con_2

  def switch_dt_for(self, ids: torch.Tensor) -> float | torch.Tensor:
    if self.env_switch_dt is not None:
      return self.env_switch_dt[ids]
    return self.switch_dt

  def resample_commands(
    self,
    ids: torch.Tensor,
    difficulty_scale: torch.Tensor | None = None,
  ) -> None:
    """Resample per-environment command parameters for ``ids``."""
    n = len(ids)
    if n == 0:
      return
    dev = self.device
    g = self._generator
    cfg = self.cfg

    def U(shape, lo_hi):
      lo, hi = lo_hi
      return torch.rand(shape, device=dev, generator=g) * (hi - lo) + lo

    self.gait[ids] = self._allowed_ids[
      torch.randint(0, len(self._allowed_ids), (n,), device=dev, generator=g)
    ]
    stride = U((n, 2), cfg.stride_length_range)
    stance = U((n, 2), cfg.stance_width_range)
    leg_off = U((n, NUM_FEET, 2), cfg.leg_offset_range)
    use_yaw_rate = torch.rand(n, device=dev, generator=g) < cfg.rel_yaw_rate_envs
    heading_off = torch.where(
      use_yaw_rate, torch.zeros(n, device=dev), U((n,), cfg.heading_range)
    )
    yaw_rate = torch.where(
      use_yaw_rate, U((n,), cfg.yaw_rate_range), torch.zeros(n, device=dev)
    )

    if difficulty_scale is not None:
      scale = torch.clamp(0.80 + 0.20 * difficulty_scale.to(dev).float(), 0.80, 1.0)
      stride = stride * scale.unsqueeze(-1)
      yaw_rate = yaw_rate * scale

    self.stride[ids] = stride
    self.stance[ids] = stance
    self.leg_off[ids] = leg_off
    self.use_yaw_rate[ids] = use_yaw_rate
    self.heading_off[ids] = heading_off
    self.yaw_rate[ids] = yaw_rate

  def pattern_at(self, ids: torch.Tensor, switch: torch.Tensor) -> torch.Tensor:
    gait = self.gait[ids]
    k = torch.remainder(switch, self._periods[gait])
    return self._patterns[gait, k]  # [n, 4]

  def period(self, ids: torch.Tensor) -> torch.Tensor:
    return self._periods[self.gait[ids]].float()  # [n]

  def mean_stride(self, ids: torch.Tensor) -> torch.Tensor:
    return self.stride[ids].mean(dim=1)  # [n]

  def nominal_offsets(self, ids: torch.Tensor) -> torch.Tensor:
    """Stance layout in the body-facing frame, ``[n, 4, 2]`` (lon, lat)."""
    n = len(ids)
    pair_idx = self._pair.unsqueeze(0).expand(n, -1)
    stance_f = self.stance[ids].gather(1, pair_idx)  # [n, 4]
    lon = self._hip_x.unsqueeze(0) + self.leg_off[ids, :, 0]
    lat = self._side.unsqueeze(0) * 0.5 * stance_f + self.leg_off[ids, :, 1]
    return torch.stack([lon, lat], dim=-1)

  def footholds(self, ids: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """Footholds of all feet for a stance centred ``tau`` switches ahead of
    the current reference, ``tau: [n]`` -> ``[n, 4, 2]`` (world xy)."""
    n = len(ids)
    w_s = self.yaw_rate[ids] * self.switch_dt_for(ids)  # yaw change per switch
    yaw0 = self.ref_yaw[ids]
    yaw_pred = yaw0 + w_s * tau
    mean = self.mean_stride(ids)
    v = mean / self.period(ids)  # reference speed, metres per switch
    ref_pred = self.ref_xy[ids] + arc_displacement(
      yaw0 + self.heading_off[ids], w_s, v, tau
    )
    layout = rot2d(yaw_pred.view(n, 1), self.nominal_offsets(ids))  # [n, 4, 2]
    pair_idx = self._pair.unsqueeze(0).expand(n, -1)
    asym = 0.5 * (self.stride[ids].gather(1, pair_idx) - mean.unsqueeze(-1))
    travel_pred = unit(yaw_pred + self.heading_off[ids])  # [n, 2]
    return (
      ref_pred.unsqueeze(1)
      + layout
      + asym.unsqueeze(-1) * travel_pred.unsqueeze(1)
    )

  def _landing_tau(self, ids: torch.Tensor) -> torch.Tensor:
    return 1.0 + 0.5 * (self.period(ids) - 1.0)

  def _refresh_goals(self, ids: torch.Tensor, lifted: torch.Tensor) -> None:
    cur = self.pattern_at(ids, self.switch[ids])
    nxt = self.pattern_at(ids, self.switch[ids] + 1)
    tau_land = self._landing_tau(ids)
    land = self.footholds(ids, tau_land)
    self.prev_foot_xy[ids] = torch.where(
      lifted.unsqueeze(-1), self.foot_xy[ids], self.prev_foot_xy[ids]
    )
    foot = torch.where(lifted.unsqueeze(-1), land, self.foot_xy[ids])
    lifts_next = (cur > 0.5) & (nxt < 0.5)
    land_next = self.footholds(ids, tau_land + 1.0)
    self.foot_xy[ids] = foot
    self.next_xy[ids] = torch.where(lifts_next.unsqueeze(-1), land_next, foot)
    self.cur_contact[ids] = cur
    self.next_contact[ids] = nxt

  def reset(self, ids: torch.Tensor, base_xy: torch.Tensor, base_yaw: torch.Tensor):
    """Anchor the plan to the (freshly reset) base pose of ``ids``."""
    if len(ids) == 0:
      return
    self.ref_xy[ids] = base_xy
    self.ref_yaw[ids] = base_yaw
    self.switch[ids] = 0
    init_fh = self.footholds(ids, torch.zeros(len(ids), device=self.device))
    self.foot_xy[ids] = init_fh
    self.prev_foot_xy[ids] = init_fh.clone()
    cur = self.pattern_at(ids, self.switch[ids])
    self._refresh_goals(ids, lifted=cur < 0.5)

  def advance(self, ids: torch.Tensor) -> None:
    """Advance the plan by one contact switch for ``ids``."""
    if len(ids) == 0:
      return
    prev = self.cur_contact[ids]
    w_s = self.yaw_rate[ids] * self.switch_dt_for(ids)
    v = self.mean_stride(ids) / self.period(ids)
    one = torch.ones(len(ids), device=self.device)
    self.ref_xy[ids] = self.ref_xy[ids] + arc_displacement(
      self.ref_yaw[ids] + self.heading_off[ids], w_s, v, one
    )
    self.ref_yaw[ids] = (
      torch.remainder(self.ref_yaw[ids] + w_s + math.pi, 2 * math.pi) - math.pi
    )
    self.switch[ids] = self.switch[ids] + 1
    cur = self.pattern_at(ids, self.switch[ids])
    lifted = (prev > 0.5) & (cur < 0.5)
    self._refresh_goals(ids, lifted=lifted)
