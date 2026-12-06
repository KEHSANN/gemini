"""Curriculum progression for contact-explicit locomotion on sloped & soft terrains.

Preserves the exact v6 curriculum dynamics that trained ``model_20000.pt`` to
high performance, while ensuring smooth progression up to 20-deg slopes and
rotating sub-terrain columns (flat mats + 6 slope azimuths) on reset.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

from contact_rl.tasks.contact.mdp.contact_command import ContactGoalCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_SCENE_CFG = SceneEntityCfg("robot")


def terrain_levels_contact(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice,
  command_name: str = "contact",
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
  promote_survival_frac: float = 0.70,
  demote_survival_frac: float = 0.35,
  promote_tracking_err: float = 0.14,
  demote_tracking_err: float = 0.25,
  promote_hamming_err: float = 1.15,
  reroll_type_prob: float = 0.50,
) -> torch.Tensor:
  """Update per-environment terrain difficulty level (row 0 -> 7, i.e., 0 to 20
  deg slope + scaled ground softness) based on episode contact tracking and
  survival performance.
  """
  terrain = env.scene.terrain
  if terrain is None or terrain.terrain_origins is None:
    return torch.tensor(0.0, device=env.device)

  if isinstance(env_ids, slice):
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids]
  else:
    env_ids = env_ids.to(device=env.device, dtype=torch.long)

  if len(env_ids) == 0:
    return torch.mean(terrain.terrain_levels.float())

  term = env.command_manager.get_term(command_name)
  if not isinstance(term, ContactGoalCommand):
    return torch.mean(terrain.terrain_levels.float())

  # Guard against the very first env.reset() at step 0 before any episode runs.
  ep_len = env.episode_length_buf[env_ids].float()
  has_run = (ep_len > 0) & (term._m_steps[env_ids] > 0)
  if not torch.any(has_run):
    term.refresh_env_origins(env_ids)
    return torch.mean(terrain.terrain_levels.float())

  max_len = float(max(env.max_episode_length, 1))
  survived = ep_len >= (promote_survival_frac * max_len)
  fell_early = ep_len < (demote_survival_frac * max_len)

  track_err = term.metrics["tracking_error"][env_ids]
  good_track = (track_err < promote_tracking_err) | (term.goals_discovered[env_ids] >= 8.0)
  if "contact_plan_hamming" in term.metrics:
    good_track = good_track & (
      term.metrics["contact_plan_hamming"][env_ids] < promote_hamming_err
    )

  # Ensure robots with straight translation commands actually progress across the patch.
  asset: Entity = env.scene[asset_cfg.name]
  sw_dt = (
    term.current_switch_dt[env_ids]
    if getattr(term, "current_switch_dt", None) is not None
    else term.planner.switch_dt
  )
  v_cmd = term.planner.mean_stride(env_ids) / (
    term.planner.period(env_ids) * sw_dt
  )
  straight_mask = (~term.planner.use_yaw_rate[env_ids]).float()
  expected_dist = v_cmd * (ep_len * env.step_dt) * straight_mask
  raw_pos_xy = asset.data.root_link_pos_w[env_ids, :2]
  nan_pose = ~torch.isfinite(raw_pos_xy).all(dim=-1)
  actual_dist = torch.norm(
    torch.nan_to_num(raw_pos_xy, nan=0.0) - term.env_origins[env_ids, :2], dim=-1
  )
  walked_ok = ((expected_dist < 0.80) | (actual_dist >= 0.40 * expected_dist)) & (~nan_pose)

  move_up = has_run & survived & good_track & walked_ok & (~nan_pose)
  move_down = has_run & (fell_early | nan_pose | (track_err > demote_tracking_err)) & (~move_up)

  # Rotate sub-terrain column (flat mat vs 6 slope azimuth directions) so no
  # environment is permanently stuck in a single slope direction or flat column.
  num_cols = terrain.terrain_origins.shape[1]
  reroll_col = has_run & (
    move_up
    | move_down
    | (torch.rand(len(env_ids), device=env.device) < reroll_type_prob)
  )
  if torch.any(reroll_col):
    col_ids = env_ids[reroll_col]
    terrain.terrain_types[col_ids] = torch.randint(
      0, num_cols, (len(col_ids),), device=env.device
    )

  # Update terrain levels (row 0 .. max_terrain_level - 1) and env_origins.
  terrain.update_env_origins(env_ids, move_up, move_down)

  # Immediately sync ContactGoalCommand's env_origins and 3D slope normals on GPU
  # BEFORE reset_root_state_on_terrain spawns the robot on its new patch!
  term.refresh_env_origins(env_ids)

  # Resample command parameters for environments that changed terrain level.
  changed_mask = move_up | move_down
  if torch.any(changed_mask):
    changed_ids = env_ids[changed_mask]
    denom = float(max(terrain.max_terrain_level - 1, 1))
    diff_scale = terrain.terrain_levels[changed_ids].float() / denom
    term.planner.resample_commands(changed_ids, difficulty_scale=diff_scale)

  return torch.mean(terrain.terrain_levels.float())
