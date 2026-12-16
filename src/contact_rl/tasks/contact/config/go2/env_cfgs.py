"""Unitree Go2 contact-explicit locomotion environment configurations (Flat & SlopeSoft)."""

from __future__ import annotations

from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.terrains import TerrainEntityCfg

from contact_rl.robots.go2 import get_go2_robot_cfg
from contact_rl.tasks.contact import mdp
from contact_rl.tasks.contact.contact_env_cfg import (
  COMMAND_NAME,
  FEET_SENSOR_NAME,
  FOOT_ORDER,
  ILLEGAL_CONTACT_SENSOR_NAME,
  make_contact_env_cfg,
)

# Foot collision geoms, ordered to match ``FOOT_ORDER`` (FL, FR, RL, RR).
# Note: In src/contact_rl/robots/go2.py (FULL_COLLISION), _FOOT_GEOMS are
# explicitly configured with condim=3 (tangential friction cone) and priority=1,
# whereas all other collision geoms are overridden to condim=1 (frictionless).
_FOOT_GEOMS = tuple(f"{name}_foot_collision" for name in FOOT_ORDER)

# Every non-foot collision geom of go2.xml. Ground contact on any of them
# (knees / calves, thighs, hips, body) is penalised by ``illegal_contact``.
_ILLEGAL_GEOMS = ("base1_collision", "base2_collision", "base3_collision") + tuple(
  f"{leg}_{part}_collision"
  for leg in FOOT_ORDER
  for part in ("hip", "thigh", "calf1", "calf2")
)

# On soft spongy ground where feet intentionally sink 2.5-3.5 cm into the mat,
# exclude calf2_collision (lower ankle) from illegal contact while keeping all
# upper calf (knee), thigh, hip, and base geoms strictly penalized.
_SLOPE_SOFT_ILLEGAL_GEOMS = ("base1_collision", "base2_collision", "base3_collision") + tuple(
  f"{leg}_{part}_collision"
  for leg in FOOT_ORDER
  for part in ("hip", "thigh", "calf1")
)

# Paper, Section 4 "Training": 8192 parallel environments. Override with
# ``--env.scene.num-envs`` on smaller GPUs (``contact-bench`` helps pick one).
PAPER_NUM_ENVS = 8192

# Uniform 0.35 rad action scale as reported in Omar & Khadiv (SLowRL 2026, §5).
GO2_PAPER_ACTION_SCALE = 0.35


def unitree_go2_flat_env_cfg(
  play: bool = False, improved: bool = True
) -> ManagerBasedRlEnvCfg:
  """Go2 flat-terrain contact-explicit configuration."""
  cfg = make_contact_env_cfg(actor_imu=improved)

  cfg.scene.entities = {"robot": get_go2_robot_cfg()}
  cfg.scene.num_envs = PAPER_NUM_ENVS

  feet_ground_cfg = ContactSensorCfg(
    name=FEET_SENSOR_NAME,
    primary=ContactMatch(mode="geom", pattern=_FOOT_GEOMS, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  illegal_ground_cfg = ContactSensorCfg(
    name=ILLEGAL_CONTACT_SENSOR_NAME,
    primary=ContactMatch(mode="geom", pattern=_ILLEGAL_GEOMS, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found",),
    reduce="netforce",
    num_slots=1,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (feet_ground_cfg, illegal_ground_cfg)

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = GO2_PAPER_ACTION_SCALE

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = _FOOT_GEOMS
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)

  cfg.viewer.body_name = "base_link"
  cfg.commands["contact"].debug_vis = play

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.scene.num_envs = 64
    cfg.viewer.max_extra_envs = 0
    cfg.viewer.width = 640
    cfg.viewer.height = 480

  return cfg


def unitree_go2_slope_soft_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Go2 multi-regime Slope (0 to 20 deg) + Soft/Compliant ground configuration
  with automatic 3-axis stage progression (Curriculum Learning).
  """
  cfg = unitree_go2_flat_env_cfg(play=play, improved=True)

  # Exclude lower ankle (calf2_collision) from illegal contact sensor so 2.5-3.5 cm
  # foot sinkage into soft spongy mats is not falsely penalized as kneeling.
  new_sensors = []
  for s_cfg in cfg.scene.sensors or ():
    if s_cfg.name == ILLEGAL_CONTACT_SENSOR_NAME:
      s_cfg = replace(
        s_cfg,
        primary=ContactMatch(
          mode="geom", pattern=_SLOPE_SOFT_ILLEGAL_GEOMS, entity="robot"
        ),
      )
    new_sensors.append(s_cfg)
  cfg.scene.sensors = tuple(new_sensors)

  # Ensure physical Coulomb traction on 20-deg dynamic slopes:
  # tan(20 deg) = 0.364, and dynamic 2-foot gaits (trot/pace/bound/jump) on
  # 20-deg soft slopes require mu >= 0.60 so feet do not physically slide out!
  # In play/evaluation mode, use deterministic nominal rubber friction (0.85).
  cfg.events["foot_friction"].params["ranges"] = (0.85, 0.85) if play else (0.60, 1.25)

  # 1. Procedural 20m x 20m tilted-box terrain generator (0 to 20 degrees).
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=replace(mdp.SLOPE_SOFT_TERRAINS_CFG),
    max_init_terrain_level=None if play else 1,
  )

  contact_cmd = cfg.commands[COMMAND_NAME]
  assert isinstance(contact_cmd, mdp.ContactGoalCommandCfg)
  contact_cmd.resample_on_reset_prob = 0.0 if play else 0.50

  # 2. Privileged Critic-only observation: slope normal (3) + ground softness (2).
  cfg.observations["critic"].terms["terrain_and_compliance"] = ObservationTermCfg(
    func=mdp.terrain_and_compliance_privileged,
    params={"command_name": COMMAND_NAME},
  )
  # Phase 1: Privileged supervised target phi_true_t = (nx_b, ny_b, nz_b, tc/0.08, dr)
  # stored separately in RolloutStorage; NEVER exposed to the 87-dim Actor!
  cfg.observations["estimator_target"] = ObservationGroupCfg(
    terms={
      "phi_true": ObservationTermCfg(
        func=mdp.estimator_target_privileged,
        params={"command_name": COMMAND_NAME},
      ),
    },
    concatenate_terms=True,
    enable_corruption=False,
    nan_policy="warn",
    nan_check_per_term=False,
  )

  # 3. Slope-aware root reset (spawns at exact sloped Z + h0/nz + normal orientation).
  cfg.events["reset_base"] = EventTermCfg(
    func=mdp.reset_root_state_on_terrain,
    mode="reset",
    params={
      "pose_range": {
        "x": (-0.5, 0.5),
        "y": (-0.5, 0.5),
        "z": (0.0, 0.02),
        "yaw": (-3.14, 3.14),
      },
      "velocity_range": {},
      "command_name": COMMAND_NAME,
    },
  )

  # 4. Soft/compliant vs Hard ground randomisation applied strictly to
  # _FOOT_GEOMS (which have condim=3 and priority=1 in go2.py).
  cfg.events["ground_compliance_startup"] = EventTermCfg(
    mode="startup",
    func=mdp.randomize_ground_compliance,
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=_FOOT_GEOMS),
      "soft_prob": 0.5,
      "scale_by_terrain_level": not play,
      "command_name": COMMAND_NAME,
    },
  )
  cfg.events["ground_compliance_reset"] = EventTermCfg(
    mode="reset",
    func=mdp.randomize_ground_compliance,
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=_FOOT_GEOMS),
      "soft_prob": 0.5,
      "scale_by_terrain_level": not play,
      "command_name": COMMAND_NAME,
    },
  )

  # 5. Stage progression curriculum (active during training, disabled in play).
  if not play:
    cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
      func=mdp.terrain_levels_contact,
      params={"command_name": COMMAND_NAME},
    )

  # 6. Increase solver iterations slightly for stable 20-deg slope + soft contact.
  cfg.sim.nconmax = 48
  cfg.sim.njmax = 180
  cfg.sim.mujoco.iterations = 10
  cfg.sim.mujoco.ls_iterations = 16
  cfg.sim.mujoco.ccd_iterations = 35

  return cfg


def unitree_go2_ablation_paper_rewards_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Phase 4 — Baseline 1: Pure L4DC-2026 Paper Rewards on OUR exact 12-column
  Hetero-Journal terrain, curriculum, ground compliance randomization, and
  99-dim Asymmetric Critic (zero terrain-distribution confounding vs Ours).

  Removes:
    * 3D cycloidal swing arch & in-air gate (replaces with raw Euclidean Eq. 1)
    * Soft-ground sinkage forgiveness ``d_sink`` in hold, base_height, knee_height
    * ``premature_contact`` penalty and ``foot_clearance`` reward
    * ``calf2_collision`` exemption (uses full ``_ILLEGAL_GEOMS``)
    * Phase 3 command duration curriculum (keeps paper's fixed 0.34-0.36 s)
  """
  cfg = unitree_go2_hetero_journal_env_cfg(play=play)

  # Restore strict _ILLEGAL_GEOMS (no calf2 exemption)
  new_sensors = []
  for s_cfg in cfg.scene.sensors or ():
    if s_cfg.name == ILLEGAL_CONTACT_SENSOR_NAME:
      s_cfg = replace(
        s_cfg,
        primary=ContactMatch(mode="geom", pattern=_ILLEGAL_GEOMS, entity="robot"),
      )
    new_sensors.append(s_cfg)
  cfg.scene.sensors = tuple(new_sensors)

  contact_params = {"command_name": COMMAND_NAME, "sensor_name": FEET_SENSOR_NAME}
  cfg.rewards["reach"] = RewardTermCfg(
    func=mdp.paper_contact_reach,
    weight=2.0,
    params={**contact_params, "sigma_sq": 0.06, "kernel": "l2"},
  )
  cfg.rewards["hold"] = RewardTermCfg(
    func=mdp.paper_contact_hold,
    weight=2.0,
    params={**contact_params, "hold_alpha": 1.5, "hold_base": 1.0, "sigma_sq": 0.06, "kernel": "l2"},
  )
  cfg.rewards["detach"] = RewardTermCfg(
    func=mdp.paper_contact_detach,
    weight=0.8,
    params=dict(contact_params),
  )
  cfg.rewards.pop("premature_contact", None)
  cfg.rewards.pop("foot_clearance", None)

  contact_cmd = cfg.commands[COMMAND_NAME]
  assert isinstance(contact_cmd, mdp.ContactGoalCommandCfg)
  contact_cmd.sink_mode = "none"
  contact_cmd.resampling_time_range = (0.34, 0.36)
  contact_cmd.duration_curriculum_init_range = None
  contact_cmd.duration_curriculum_target_range = None

  if "base_height_below" in cfg.rewards:
    cfg.rewards["base_height_below"].params["allow_soft_sink"] = False
  if "knee_height" in cfg.rewards:
    cfg.rewards["knee_height"].params["allow_soft_sink"] = False

  return cfg


def unitree_go2_slope_soft_journal_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Phases 1 + 3 Journal configuration on 8-regime SlopeSoft:
    * Phase 1 privileged ``estimator_target`` group for online estimator training
    * Phase 3 force-dependent dynamic ``d_sink_dyn,i`` (d_max = 5.2 cm for Jump downhill)
    * Phase 3 curriculum-expanded command duration S: [0.34, 0.36] -> [0.25, 0.55] s
      to eliminate the 0.6s-0.9s Fig. 6 tracking error jump on 20-deg Soft slopes.
  """
  cfg = unitree_go2_slope_soft_env_cfg(play=play)
  contact_cmd = cfg.commands[COMMAND_NAME]
  assert isinstance(contact_cmd, mdp.ContactGoalCommandCfg)
  contact_cmd.sink_mode = "dynamic"
  contact_cmd.sink_alpha = 0.55
  contact_cmd.sink_f_nom = 55.0
  contact_cmd.sink_d_max = 0.052
  contact_cmd.sink_min_load_ratio = 0.50
  if not play:
    contact_cmd.resampling_time_range = (0.25, 0.55)
    contact_cmd.duration_curriculum_init_range = (0.34, 0.36)
    contact_cmd.duration_curriculum_target_range = (0.25, 0.55)
  else:
    contact_cmd.resampling_time_range = (0.34, 0.36)
    contact_cmd.duration_curriculum_init_range = None
    contact_cmd.duration_curriculum_target_range = None
  return cfg


def unitree_go2_hetero_journal_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Full Phases 1 + 2 + 3 Journal configuration:
    * Phase 1 Online Terrain & Compliance Estimator target
    * Phase 2 Mixed Planar (0-20°) + Undulating Sinusoidal (20°) + Split-Stiffness
      (Left Hard / Right Soft) + Step-Change Stiffness (H->S->H & S->H->S) terrains
      with independent per-foot height/normal queries and 50 Hz per-foot live
      spatial compliance updates
    * Phase 3 Dynamic force-dependent ``d_sink_dyn,i`` + expanded duration curriculum
  """
  cfg = unitree_go2_slope_soft_journal_env_cfg(play=play)
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=replace(mdp.HETEROGENEOUS_SLOPE_SOFT_TERRAINS_CFG),
    max_init_terrain_level=None if play else 3,
  )
  # Boost soft-ground sampling & compliance depth specifically on undulating
  # sinusoidal columns (ptype == 1) so Undulating 20° Soft receives ample exposure,
  # and enable independent per-foot compliance randomization on 35% of planar
  # resets (ptype == 0) + 70% seam-straddling spawn on Split-Stiffness (ptype == 2)
  # during training so the 8D estimator genuinely breaks mean-collapse.
  for ev_name in ("ground_compliance_startup", "ground_compliance_reset"):
    if ev_name in cfg.events:
      ev = cfg.events[ev_name]
      extra_params = {
        "undulating_soft_prob": 0.65,
        "undulating_min_level_scale": 0.60,
      }
      if not play:
        extra_params["independent_foot_soft_prob"] = 0.35
      cfg.events[ev_name] = replace(
        ev,
        params={**dict(ev.params), **extra_params},
      )
  if not play and "reset_base" in cfg.events:
    rb = cfg.events["reset_base"]
    cfg.events["reset_base"] = replace(
      rb,
      params={**dict(rb.params), "split_straddle_prob": 0.70},
    )
  cfg.events["spatial_foot_compliance"] = EventTermCfg(
    mode="step",
    func=mdp.update_spatial_foot_compliance,
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=_FOOT_GEOMS),
      "command_name": COMMAND_NAME,
    },
  )
  # Extra contact buffer & solver headroom for sinusoidal heightfields + compliant sinking
  cfg.sim.nconmax = 64
  cfg.sim.njmax = 256
  cfg.sim.mujoco.iterations = 14
  cfg.sim.mujoco.ls_iterations = 20
  cfg.sim.mujoco.ccd_iterations = 35
  return cfg


def unitree_go2_ablation_no_sink_forgive_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Phase 4 — Baseline 2: ``Ours w/o Sink Forgiveness`` on the exact same
  12-column Hetero-Journal terrain & curriculum as ``Ours``.

  Identical to ``unitree_go2_hetero_journal_env_cfg`` EXCEPT:
    * Disables ``d_sink`` everywhere (``sink_mode="none"``, ``allow_soft_sink=False``)
    * Removes ``calf2_collision`` exemption (restores full ``_ILLEGAL_GEOMS``)
  Designed to expose Foot-Pulling Instability (force oscillation & stance chatter)
  and hold spatial error degradation on 20-deg soft spongy ground.
  """
  cfg = unitree_go2_hetero_journal_env_cfg(play=play)
  contact_cmd = cfg.commands[COMMAND_NAME]
  assert isinstance(contact_cmd, mdp.ContactGoalCommandCfg)
  contact_cmd.sink_mode = "none"

  new_sensors = []
  for s_cfg in cfg.scene.sensors or ():
    if s_cfg.name == ILLEGAL_CONTACT_SENSOR_NAME:
      s_cfg = replace(
        s_cfg,
        primary=ContactMatch(mode="geom", pattern=_ILLEGAL_GEOMS, entity="robot"),
      )
    new_sensors.append(s_cfg)
  cfg.scene.sensors = tuple(new_sensors)

  if "base_height_below" in cfg.rewards:
    cfg.rewards["base_height_below"].params["allow_soft_sink"] = False
  if "knee_height" in cfg.rewards:
    cfg.rewards["knee_height"].params["allow_soft_sink"] = False

  return cfg
