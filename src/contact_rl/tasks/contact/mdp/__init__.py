"""MDP terms for the contact-explicit task.

Re-exports the generic mjlab MDP terms and adds the contact-explicit command,
planner, rewards, observations, terrains, curriculums, and startup/reset events.
"""

from mjlab.envs.mdp import *  # noqa: F401, F403

from .contact_command import (  # noqa: F401
  GAITS,
  ContactGoalCommand,
  ContactGoalCommandCfg,
)
from .curriculums import (  # noqa: F401
  terrain_levels_contact,
)
from .events import (  # noqa: F401
  check_foot_ordering,
  randomize_ground_compliance,
  reset_joints_on_terrain,
  reset_root_state_on_terrain,
)
from .observations import (  # noqa: F401
  estimator_target_privileged,
  feet_to_goal_distance,
  foot_contact_state,
  terrain_and_compliance_privileged,
)
from .planning import (  # noqa: F401
  GAIT_PATTERNS,
  GaitPlanner,
  phase_masks,
  proximity_kernel,
)
from .rewards import (  # noqa: F401
  base_angular_velocity_l2,
  base_height_below,
  base_tilt_l2,
  base_velocity_tracking,
  base_yaw_tracking,
  contact_detach,
  contact_foot_clearance,
  contact_foot_slip,
  contact_hold,
  contact_reach,
  goal_discovery_bonus,
  joint_deviation_l2,
  knee_height_below,
  paper_contact_detach,
  paper_contact_hold,
  paper_contact_reach,
  premature_swing_contact,
  undesired_contact_count,
)
from .terrains import (  # noqa: F401
  SLOPE_SOFT_TERRAINS_CFG,
  BoxSlopedTerrainCfg,
)
