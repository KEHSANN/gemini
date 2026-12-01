"""Registration of the Unitree Go2 contact-explicit tasks.

* ``Mjlab-Contact-Flat-Unitree-Go2``          -- runs/go2_contact (default flat).
* ``Mjlab-Contact-Flat-Unitree-Go2-Improved`` -- runs/go2_contact_improved.
* ``Mjlab-Contact-SlopeSoft-Unitree-Go2``     -- runs/go2_contact (0-20 deg slopes
  + soft compliant ground + privileged Critic softness/slope obs).
"""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import unitree_go2_flat_env_cfg, unitree_go2_slope_soft_env_cfg
from .rl_cfg import unitree_go2_ppo_runner_cfg
from .runner import ContactOnPolicyRunner

register_mjlab_task(
  task_id="Mjlab-Contact-Flat-Unitree-Go2",
  env_cfg=unitree_go2_flat_env_cfg(),
  play_env_cfg=unitree_go2_flat_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=ContactOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Contact-Flat-Unitree-Go2-Improved",
  env_cfg=unitree_go2_flat_env_cfg(improved=True),
  play_env_cfg=unitree_go2_flat_env_cfg(play=True, improved=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(improved=True),
  runner_cls=ContactOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Contact-SlopeSoft-Unitree-Go2",
  env_cfg=unitree_go2_slope_soft_env_cfg(),
  play_env_cfg=unitree_go2_slope_soft_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=ContactOnPolicyRunner,
)
