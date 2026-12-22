"""Registration of the Unitree Go2 contact-explicit tasks (v13 + v14 Journal Suite).

* ``Mjlab-Contact-Flat-Unitree-Go2``                -- flat ground baseline.
* ``Mjlab-Contact-Flat-Unitree-Go2-Improved``       -- flat + IMU + obs norm.
* ``Mjlab-Contact-SlopeSoft-Unitree-Go2``           -- v13 SlopeSoft baseline (model_28100).
* ``Mjlab-Contact-SlopeSoft-Journal-Unitree-Go2``   -- Phases 1+3 (Online Estimator + Dynamic d_sink + S in [0.25, 0.55]).
* ``Mjlab-Contact-Hetero-Journal-Unitree-Go2``      -- Full Phases 1+2+3 (Undulating + Split-Stiffness + Step-Change + Estimator + Dynamic d_sink).
* ``Mjlab-Contact-Ablation-PaperRewards-Unitree-Go2`` -- Phase 4 Baseline 1 (Paper Rewards + Our Curriculum & Critic).
* ``Mjlab-Contact-Ablation-NoSinkForgive-Unitree-Go2`` -- Phase 4 Baseline 2 (w/o d_sink & calf2 exemption).
* ``Mjlab-Contact-Ablation-NoEstimator-Unitree-Go2``   -- Phase 4 Baseline 3 (Heterogeneous w/o Online Estimator).
* ``Mjlab-Contact-Ablation-5DEstimator-Unitree-Go2``   -- Phase 4 Baseline 4 (Heterogeneous w/ 5D scalar-mean Estimator vs 8D per-foot).
"""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import (
  unitree_go2_ablation_no_sink_forgive_env_cfg,
  unitree_go2_ablation_paper_rewards_env_cfg,
  unitree_go2_flat_env_cfg,
  unitree_go2_hetero_journal_env_cfg,
  unitree_go2_slope_soft_env_cfg,
  unitree_go2_slope_soft_journal_env_cfg,
)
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

register_mjlab_task(
  task_id="Mjlab-Contact-SlopeSoft-Journal-Unitree-Go2",
  env_cfg=unitree_go2_slope_soft_journal_env_cfg(),
  play_env_cfg=unitree_go2_slope_soft_journal_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(
    use_estimator=True,
    inject_estimate_into_actor=True,
    estimator_loss_coef=0.75,
    experiment_name="go2_contact_journal",
  ),
  runner_cls=ContactOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Contact-Hetero-Journal-Unitree-Go2",
  env_cfg=unitree_go2_hetero_journal_env_cfg(),
  play_env_cfg=unitree_go2_hetero_journal_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(
    use_estimator=True,
    estimator_dim=8,
    inject_estimate_into_actor=True,
    estimator_loss_coef=0.75,
    estimator_tc_diff_loss_weight=0.0,
    experiment_name="go2_contact_hetero_journal",
  ),
  runner_cls=ContactOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Contact-Ablation-PaperRewards-Unitree-Go2",
  env_cfg=unitree_go2_ablation_paper_rewards_env_cfg(),
  play_env_cfg=unitree_go2_ablation_paper_rewards_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(experiment_name="go2_ablation_paper_rewards"),
  runner_cls=ContactOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Contact-Ablation-NoSinkForgive-Unitree-Go2",
  env_cfg=unitree_go2_ablation_no_sink_forgive_env_cfg(),
  play_env_cfg=unitree_go2_ablation_no_sink_forgive_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(
    use_estimator=True,
    estimator_dim=8,
    inject_estimate_into_actor=True,
    estimator_loss_coef=0.75,
    estimator_tc_diff_loss_weight=0.0,
    experiment_name="go2_ablation_no_sink_forgive",
  ),
  runner_cls=ContactOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Contact-Ablation-NoEstimator-Unitree-Go2",
  env_cfg=unitree_go2_hetero_journal_env_cfg(),
  play_env_cfg=unitree_go2_hetero_journal_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(
    use_estimator=False,
    experiment_name="go2_ablation_no_estimator",
  ),
  runner_cls=ContactOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Contact-Ablation-5DEstimator-Unitree-Go2",
  env_cfg=unitree_go2_hetero_journal_env_cfg(),
  play_env_cfg=unitree_go2_hetero_journal_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(
    use_estimator=True,
    estimator_dim=5,
    inject_estimate_into_actor=True,
    estimator_loss_coef=0.75,
    estimator_tc_diff_loss_weight=0.0,
    experiment_name="go2_ablation_5d_estimator",
  ),
  runner_cls=ContactOnPolicyRunner,
)
