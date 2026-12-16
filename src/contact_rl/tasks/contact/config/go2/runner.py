"""On-policy runner for the contact-explicit task.

Extends mjlab's :class:`MjlabOnPolicyRunner` with:
* the paper's **entropy decay** (Section 4, "Training"),
* **Actor-only resume with Critic warmup** when transferring from Flat (94 Critic
  dims) to SlopeSoft (99 Critic dims),
* **Curriculum level persistence across resumes**: saves and restores
  ``terrain_levels`` and ``terrain_types`` in checkpoints (and when resuming a
  mature SlopeSoft checkpoint such as ``model_20000.pt`` that predates level
  saving, automatically seeds ``terrain_levels`` across the mature 0..7
  distribution instead of resetting all 8,192 environments back to Level 0-1!),
* **TF32 fast matmul** enabled on CUDA GPUs,
* **non-blocking ONNX export** on new best checkpoints or stop.
"""

from __future__ import annotations

import os
import statistics
import time
from pathlib import Path

import torch

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.rl.runner import MjlabOnPolicyRunner

from contact_rl.utils import checkpoints as ckpt
from contact_rl.utils.onnx_compat import export_policy_onnx
from contact_rl.utils.onnx_export import export_onnx_with_metadata, wandb_run_name
from contact_rl.utils.runtime import gpu_memory_stats, now_iso, update_run_info
from contact_rl.utils.train_stats import explained_variance

from .rl_cfg import (
  ENTROPY_DECAY_ITERS,
  ENTROPY_END,
  ENTROPY_START,
)

BEST_METRIC = "mean_episode_reward"
CRITIC_WARMUP_ITERS = 40


class TrainingStopped(Exception):
  """Raised after a graceful stop request once the checkpoint is written."""


def entropy_at(iteration: int) -> float:
  """Linear entropy schedule, clamped to ``ENTROPY_END`` after decay."""
  frac = min(max(iteration / float(max(ENTROPY_DECAY_ITERS, 1)), 0.0), 1.0)
  return ENTROPY_START + frac * (ENTROPY_END - ENTROPY_START)


class ContactOnPolicyRunner(MjlabOnPolicyRunner):
  env: RslRlVecEnvWrapper

  def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
    super().__init__(env, train_cfg, log_dir, device)
    self.run_dir: Path | None = Path(log_dir) if log_dir else None
    self.retention = ckpt.RetentionPolicy()
    self.export_onnx = True
    self._resume_source: Path | None = None
    self._stop_reason: str | None = None
    self._last_ev = float("nan")
    self._last_saved_it: int | None = None
    self._critic_warmup_remaining: int = 0
    self._wrap_logger()

  # ----------------------------------------------------------- configuration

  def configure_run(
    self,
    run_dir: Path,
    retention: ckpt.RetentionPolicy | None = None,
    export_onnx: bool = True,
  ) -> None:
    self.run_dir = Path(run_dir)
    if retention is not None:
      self.retention = retention
    self.export_onnx = export_onnx

  def request_stop(self, reason: str) -> None:
    if self._stop_reason is None:
      print(f"\n[INFO] {reason} received: stopping after the current iteration (Ctrl-C again to abort).", flush=True)
    self._stop_reason = reason

  # ----------------------------------------------------------------- resume

  def _set_actor_trainable(self, trainable: bool) -> None:
    actor = getattr(self.alg, "actor", None) or getattr(self.alg, "actor_critic", None)
    if actor is not None:
      for name, p in actor.named_parameters():
        # During Critic warmup (trainable=False), keep the online terrain/compliance
        # estimator head trainable so it warms up alongside Critic without perturbing
        # the pretrained GRU + action MLP weights.
        if not trainable and name.startswith("estimator."):
          p.requires_grad_(True)
        else:
          p.requires_grad_(trainable)

  def _restore_curriculum_state(self, raw_ckpt: dict, loaded_it: int) -> None:
    """Restore ``terrain_levels`` and ``terrain_types`` when resuming a same-task
    SlopeSoft checkpoint so all 8,192 environments do not reset back to Level 0-1."""
    unwrapped = getattr(self.env, "unwrapped", None)
    terrain = getattr(getattr(unwrapped, "scene", None), "terrain", None)
    if terrain is None or getattr(terrain, "terrain_origins", None) is None:
      return
    num_rows, num_cols = terrain.terrain_origins.shape[:2]
    dev = unwrapped.device
    n = unwrapped.num_envs
    env_state = (raw_ckpt.get("infos") or {}).get("env_state") or {}

    if "terrain_levels" in env_state and len(env_state["terrain_levels"]) == n:
      terrain.terrain_levels[:] = (
        env_state["terrain_levels"]
        .to(device=dev, dtype=terrain.terrain_levels.dtype)
        .clamp(0, max(num_rows - 1, 0))
      )
      if "terrain_types" in env_state and len(env_state["terrain_types"]) == n:
        saved_types = env_state["terrain_types"].to(
          device=dev, dtype=terrain.terrain_types.dtype
        )
        max_saved = int(saved_types.max().item()) if n > 0 else 0
        min_saved = int(saved_types.min().item()) if n > 0 else 0
        if (
          min_saved >= 0
          and max_saved < num_cols
          and int(saved_types.unique().numel()) >= num_cols
        ):
          terrain.terrain_types[:] = saved_types
        else:
          terrain.terrain_types[:] = torch.randint(
            0, num_cols, (n,), device=dev, dtype=terrain.terrain_types.dtype
          )
      else:
        terrain.terrain_types[:] = torch.randint(
          0, num_cols, (n,), device=dev, dtype=terrain.terrain_types.dtype
        )
      print(
        f"[INFO] Restored saved curriculum terrain_levels (mean={terrain.terrain_levels.float().mean().item():.2f}, num_cols={num_cols}).",
        flush=True,
      )
    elif loaded_it >= 1000:
      # Legacy SlopeSoft checkpoint (e.g. model_20000.pt from v6) that did not
      # save terrain_levels: initialize using the stationary P(j) = (j+1)/36
      # distribution (mean ~ 4.67) instead of resetting all envs back to Level 0-1!
      probs = torch.arange(1, num_rows + 1, device=dev, dtype=torch.float32)
      probs = probs / probs.sum()
      terrain.terrain_levels[:] = torch.multinomial(probs, n, replacement=True).to(dtype=terrain.terrain_levels.dtype)
      terrain.terrain_types[:] = torch.randint(0, num_cols, (n,), device=dev, dtype=terrain.terrain_types.dtype)
      print(
        f"[INFO] Seeded curriculum terrain_levels for mature SlopeSoft resume (mean={terrain.terrain_levels.float().mean().item():.2f}).",
        flush=True,
      )

    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    cm = getattr(unwrapped, "command_manager", None)
    if cm is not None and "contact" in getattr(cm, "active_terms", ()):
      term = cm.get_term("contact")
      if hasattr(term, "refresh_env_origins"):
        term.refresh_env_origins(torch.arange(n, device=dev, dtype=torch.long))

    # Physically respawn all robots onto their restored terrain patches,
    # re-apply level-scaled ground compliance, and re-sample footholds BEFORE
    # iteration 1 starts (zero episode_length_buf so terrain_levels_contact's
    # ep_len > 0 guard preserves restored levels/types verbatim).
    if hasattr(unwrapped, "episode_length_buf") and unwrapped.episode_length_buf is not None:
      unwrapped.episode_length_buf.zero_()
    self.env.reset()
    for net in (
      getattr(self.alg, "actor", None),
      getattr(self.alg, "critic", None),
      getattr(self.alg, "actor_critic", None),
    ):
      if net is not None and hasattr(net, "reset"):
        net.reset()

  def load_for_resume(self, path: str | Path, map_location: str | None = None) -> int:
    """Load full training state if shapes & optimizer match; if transferring from
    a legacy checkpoint (e.g. Flat 94-dim Critic ``model_7800.pt`` or SlopeSoft
    256-dim Actor ``model_28100.pt`` into Phase 1 ``EstimatorRNNModel``), load
    100% of compatible weights and run Critic/Estimator warmup."""
    path = Path(path).resolve()
    ckpt.validate_checkpoint(path)
    loc = map_location or self.device
    raw = torch.load(str(path), map_location=loc, weights_only=False)
    try:
      self.load(str(path), load_cfg=None, strict=True, map_location=loc)
      loaded_it = int(raw.get("iter", self.current_learning_iteration))
      self.current_learning_iteration = loaded_it + 1
      self._resume_source = path
      self._restore_curriculum_state(raw, loaded_it)
      if getattr(self.alg, "_last_load_adapted", False) or getattr(
        self.alg, "_last_load_optimizer_reset", False
      ):
        self._critic_warmup_remaining = max(CRITIC_WARMUP_ITERS // 2, 20)
        print(
          f"[INFO] Loaded adapted Actor + Critic weights with fresh optimizer; "
          f"warming up Estimator head for {self._critic_warmup_remaining} iterations...",
          flush=True,
        )
      return loaded_it
    except (RuntimeError, ValueError) as err:
      # Try preserving BOTH Actor and Critic when only optimizer param groups changed
      # (e.g. upgrading SlopeSoft model_28100.pt -> EstimatorRNNModel).
      try:
        self.load(str(path), load_cfg={"actor": True, "critic": True}, strict=True, map_location=loc)
        loaded_it = int(raw.get("iter", 0))
        self.current_learning_iteration = loaded_it + 1
        self._resume_source = path
        self._restore_curriculum_state(raw, loaded_it)
        self._critic_warmup_remaining = max(CRITIC_WARMUP_ITERS // 2, 20)
        print(
          f"[INFO] Loaded Actor + Critic weights with fresh optimizer ({err}); "
          f"warming up Estimator head for {self._critic_warmup_remaining} iterations...",
          flush=True,
        )
        return loaded_it
      except (RuntimeError, ValueError):
        pass

      print(
        f"[INFO] Full-state load reported shape mismatch ({err}). "
        f"Loading trained Actor weights only (strict=True) and training Critic from scratch "
        f"with {CRITIC_WARMUP_ITERS} warmup iterations...",
        flush=True,
      )
      self.load(str(path), load_cfg={"actor": True}, strict=True, map_location=loc)
      loaded_it = int(raw.get("iter", 0))
      self.current_learning_iteration = loaded_it + 1
      self._resume_source = path
      self._critic_warmup_remaining = CRITIC_WARMUP_ITERS
      return loaded_it

  # --------------------------------------------------------------- logging

  def _writer(self):
    return getattr(self.logger, "writer", None)

  def _wrap_logger(self) -> None:
    orig_log = self.logger.log

    def log(**kw):
      orig_log(**kw)
      self._log_extra(kw)

    self.logger.log = log  # type: ignore[method-assign]

  def _mean_reward(self) -> float | None:
    buf = getattr(self.logger, "rewbuffer", None)
    return float(statistics.mean(buf)) if buf else None

  def _log_extra(self, kw: dict) -> None:
    it = int(kw["it"])
    ct, lt = float(kw["collect_time"]), float(kw["learn_time"])
    loss = kw.get("loss_dict") or {}
    writer = self._writer()
    steps = self.cfg["num_steps_per_env"] * self.env.num_envs
    scalars: dict[str, float] = {
      "training/iteration_time": ct + lt,
      "training/collection_time": ct,
      "training/learning_time": lt,
      "training/fps": steps / max(ct + lt, 1e-9),
      "training/explained_variance": self._last_ev,
      "training/entropy": float(loss.get("entropy", float("nan"))),
      "training/entropy_coef": float(getattr(self.alg, "entropy_coef", float("nan"))),
      "training/learning_rate": float(kw.get("learning_rate", float("nan"))),
      "training/value_loss": float(loss.get("value", float("nan"))),
      "training/surrogate_loss": float(loss.get("surrogate", float("nan"))),
      "training/estimator_loss": float(loss.get("estimator", float("nan"))),
      "training/estimator_tc_diff_loss": float(loss.get("estimator_tc_diff", float("nan"))),
      "training/estimator_slope_rmse_deg": float(
        loss.get("estimator_slope_rmse_deg", float("nan"))
      ),
      "training/estimator_tc_rmse_ms": float(
        loss.get("estimator_tc_rmse_ms", float("nan"))
      ),
      "training/estimator_tc_mean_rmse_ms": float(
        loss.get("estimator_tc_mean_rmse_ms", float("nan"))
      ),
      "training/estimator_tc_spread_ms": float(
        loss.get("estimator_tc_spread_ms", float("nan"))
      ),
    }
    r = self._mean_reward()
    if r is not None:
      scalars["training/reward"] = r
      scalars["training/episode_length"] = float(statistics.mean(self.logger.lenbuffer))
    mem = gpu_memory_stats(str(self.device))
    for k, v in mem.items():
      scalars[f"system/gpu_memory_{k}"] = v
    if mem:
      scalars["system/gpu_memory"] = mem["allocated_gib"]
    if writer is not None:
      for k, v in scalars.items():
        if v == v:  # skip NaN
          writer.add_scalar(k, v, it)
      print(
        f"[iter {it}] reward={scalars.get('training/reward', float('nan')):.3f} "
        f"ev={self._last_ev:.3f} ent_coef={scalars['training/entropy_coef']:.5f} "
        f"t={ct + lt:.2f}s fps={scalars['training/fps']:.0f} "
        f"gpu={mem.get('allocated_gib', 0.0):.2f}/{mem.get('reserved_gib', 0.0):.2f}GiB",
        flush=True,
      )
    if self._stop_reason is not None:
      log_dir = getattr(self.logger, "log_dir", None) or (str(self.run_dir) if self.run_dir else ".")
      self.save(os.path.join(log_dir, f"model_{it}.pt"))
      if writer is not None:
        writer.flush()
        try:
          self.logger.stop_logging_writer()
        except Exception as e:  # noqa: BLE001
          print(f"[WARN] closing the logger failed: {type(e).__name__}: {e}")
      raise TrainingStopped(self._stop_reason)

  # ------------------------------------------------------------------ save

  def _target_path(self, path: str) -> Path:
    it = ckpt.iteration_of(path)
    it = int(self.current_learning_iteration) if it is None else it
    base = self.run_dir if self.run_dir is not None else Path(path).parent
    return ckpt.checkpoint_dir(base) / ckpt.checkpoint_name(it)

  def save(self, path: str, infos=None) -> None:
    target = self._target_path(path)
    it = ckpt.iteration_of(target)
    assert it is not None
    if self._resume_source is not None and target.resolve() == self._resume_source:
      raise RuntimeError(f"Refusing to overwrite the resume source checkpoint {target}.")
    unwrapped = self.env.unwrapped
    env_state: dict = {"common_step_counter": unwrapped.common_step_counter}
    terrain = getattr(getattr(unwrapped, "scene", None), "terrain", None)
    if terrain is not None and hasattr(terrain, "terrain_levels"):
      env_state["terrain_levels"] = terrain.terrain_levels.detach().cpu()
      env_state["terrain_types"] = terrain.terrain_types.detach().cpu()
    infos = {**(infos or {}), "env_state": env_state}
    saved = self.alg.save()
    saved["iter"] = self.current_learning_iteration
    saved["infos"] = infos
    saved["contact_rl"] = {
      "iteration": it,
      "time": now_iso(),
      "resumed_from": str(self._resume_source) if self._resume_source else None,
      "mean_episode_reward": self._mean_reward(),
    }
    ckpt.atomic_torch_save(saved, target)
    run_dir = target.parent.parent
    protect = {ckpt.iteration_of(self._resume_source)} if self._resume_source and ckpt.run_dir_of_checkpoint(self._resume_source) == run_dir else set()
    res = ckpt.CheckpointIndex(run_dir).record(
      target, it, BEST_METRIC, self._mean_reward(), self.retention, protect={p for p in protect if p is not None}
    )
    self._last_saved_it = it
    writer = self._writer()
    if writer is not None:
      writer.add_scalar("checkpoint/iteration", it, it)
      if res["is_best"]:
        writer.add_scalar("checkpoint/best_reward", float(self._mean_reward() or 0.0), it)
    if (run_dir / "run_info.json").exists():
      update_run_info(run_dir, last_checkpoint=target.name, last_iteration=it, updated=now_iso())
    if self.cfg.get("upload_model"):
      self.logger.save_model(str(target), it)
    if self.export_onnx and (res["is_best"] or self._stop_reason is not None or not (run_dir / "exported" / "policy.onnx").exists()):
      self._export_onnx(run_dir)

  def _export_onnx(self, run_dir: Path) -> None:
    out_dir = run_dir / "exported"
    run_name = wandb_run_name(getattr(self.logger, "logger_type", None))
    res = export_onnx_with_metadata(
      lambda: export_policy_onnx(self.alg.get_policy(), str(out_dir), "policy.onnx"),
      lambda p: attach_metadata_to_onnx(str(p), get_base_metadata(self.env.unwrapped, run_name)),
    )
    if res["status"] == "failed":
      print(f"[ERROR] ONNX export failed (training continues): {res['error']}")
    elif res["status"] == "ok_without_metadata":
      print(f"[WARN] wrote {res['path']} but could not attach metadata: {res['metadata']}")
    if (run_dir / "run_info.json").exists():
      update_run_info(run_dir, onnx_export=res, onnx_export_error=res["error"])

  def export_policy_to_onnx(self, path: str, filename: str = "policy.onnx", verbose: bool = False) -> None:
    export_policy_onnx(self.alg.get_policy(), path, filename, verbose)

  # --------------------------------------------------- PPO update wrapping

  def _install_update_hooks(self) -> None:
    if getattr(self, "_update_hooks_installed", False):
      return
    if not hasattr(self.alg, "entropy_coef"):
      raise AttributeError("PPO algorithm has no 'entropy_coef'; cannot decay it.")
    original_update = self.alg.update
    self._entropy_updates = 0

    def update_with_hooks(*args, **kwargs):
      it = self._entropy_it0 + self._entropy_updates
      self.alg.entropy_coef = entropy_at(it)
      self._entropy_updates += 1
      st = self.alg.storage
      try:
        self._last_ev = explained_variance(st.values, st.returns)
      except Exception:
        self._last_ev = float("nan")

      if self._critic_warmup_remaining > 0:
        self._critic_warmup_remaining -= 1
        self._set_actor_trainable(False)
        try:
          out = original_update(*args, **kwargs)
        finally:
          self._set_actor_trainable(True)
        if self._critic_warmup_remaining == 0:
          print("[INFO] Critic warmup complete: Actor unfrozen for joint PPO updates.", flush=True)
        return out

      return original_update(*args, **kwargs)

    self.alg.update = update_with_hooks  # type: ignore[method-assign]
    self._update_hooks_installed = True

  _install_entropy_schedule = _install_update_hooks

  def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
    if torch.cuda.is_available():
      torch.backends.cuda.matmul.allow_tf32 = True
      torch.backends.cudnn.allow_tf32 = True
      if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    self._entropy_it0 = int(self.current_learning_iteration)
    self._install_update_hooks()
    self._entropy_updates = 0
    t0 = time.time()
    try:
      return super().learn(num_learning_iterations, init_at_random_ep_len)
    finally:
      if self.run_dir is not None and (self.run_dir / "run_info.json").exists():
        update_run_info(
          self.run_dir, wall_time_s=round(time.time() - t0, 1), stopped=self._stop_reason, updated=now_iso()
        )
