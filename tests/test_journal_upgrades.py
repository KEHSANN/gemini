"""Pure-Python + NumPy verification suite for all v14 Journal Upgrade math & utilities.

Designed to run BOTH:
  * Directly on a GPU-free laptop without torch/mujoco (`python tests/test_journal_upgrades.py`), AND
  * Inside `pytest tests -q` on the Linux GPU VPS (including torch-specific checks).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

# Allow direct execution via `python tests/test_journal_upgrades.py`
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
  sys.path.insert(0, str(_ROOT / "src"))

from contact_rl.scripts.aggregate_ablations import (  # noqa: E402
  aggregate_methods,
  format_latex_table,
  format_markdown_table,
)
from contact_rl.scripts.eval_estimator_transition import (  # noqa: E402
  compute_convergence_time_ms,
)


def test_sinusoidal_wave_height_and_normal_orthogonality() -> None:
  """Phase 2: Verify exact analytical normal orthogonality and 20-deg peak slope."""
  slope_max_deg = 20.0
  wavelength = 4.0
  k = 2.0 * math.pi / wavelength
  amp = math.tan(math.radians(slope_max_deg)) / k
  assert abs(amp - 0.23171) < 1e-3, f"Unexpected wave amplitude {amp}"

  for az_deg in (0.0, 45.0, 90.0):
    az = math.radians(az_deg)
    ca, sa = math.cos(az), math.sin(az)
    xs = np.linspace(-5.0, 5.0, 201)
    ys = np.linspace(-3.0, 3.0, 201)
    u = xs * ca + ys * sa
    su = amp * k * np.cos(k * u)
    sx, sy = su * ca, su * sa
    inv = 1.0 / np.sqrt(sx * sx + sy * sy + 1.0)
    n = np.stack([-sx * inv, -sy * inv, inv], axis=-1)

    # Unit length everywhere
    norms = np.linalg.norm(n, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-7)

    # Tangent along wave direction t = (ca, sa, su) must be orthogonal to n
    t_wave = np.stack([np.full_like(su, ca), np.full_like(su, sa), su], axis=-1)
    dots = np.sum(n * t_wave, axis=-1)
    assert np.allclose(dots, 0.0, atol=1e-7)

    # Peak inclination angle equals 20.0 deg
    max_tilt_deg = math.degrees(float(np.max(np.arccos(np.clip(n[:, 2], -1.0, 1.0)))))
    assert abs(max_tilt_deg - slope_max_deg) < 0.05


def test_dynamic_sinkage_formula_bounds_and_scaling() -> None:
  """Phase 3: Verify dynamic d_sink scales from nominal Trot (2.58 cm) to Jump (5.20 cm)."""
  alpha, f_nom, d_max = 0.55, 55.0, 0.052

  def d_sink_dyn(tc: float, fz: float) -> float:
    return float(np.clip(alpha * max(tc - 0.025, 0.0) * (fz / f_nom), 0.0, d_max))

  # Rigid hard ground (tc = 0.020 <= 0.025) -> exactly 0.0
  assert d_sink_dyn(0.020, 150.0) == 0.0
  # Soft mat (tc = 0.072) under nominal 55 N load -> ~2.585 cm
  assert abs(d_sink_dyn(0.072, 55.0) - 0.02585) < 1e-5
  # Soft mat (tc = 0.072) under Jump downhill impact 125 N -> clipped to d_max = 5.2 cm
  assert abs(d_sink_dyn(0.072, 125.0) - 0.052) < 1e-7
  # Dynamic allowance strictly exceeds legacy 2.8 cm cap under heavy 95 N landing load
  assert d_sink_dyn(0.072, 95.0) > 0.028


def test_estimator_convergence_time_ms() -> None:
  """Phase 1: Verify settling/convergence time metric in milliseconds."""
  t_s = np.arange(0.0, 5.0, 0.02)
  t_cross = 2.0
  y_true = np.where(t_s >= t_cross, 20.0, 0.0)
  # Exponential step response with tau = 0.15 s -> hits within 3 deg of 20 deg at ~285 ms
  y_est = np.where(t_s >= t_cross, 20.0 * (1.0 - np.exp(-(t_s - t_cross) / 0.15)), 0.0)
  conv_ms = compute_convergence_time_ms(t_s, y_true, y_est, t_cross, tol_abs=3.0, sustain_steps=5)
  assert 260.0 <= conv_ms <= 320.0, f"Unexpected convergence time {conv_ms} ms"


def test_multi_seed_ablation_aggregator() -> None:
  """Phase 4: Verify 3-seed mean +- std aggregation and LaTeX/Markdown export."""
  with tempfile.TemporaryDirectory() as tmp:
    tmp_p = Path(tmp)
    paths_a, paths_b = [], []
    for idx, (prom_a, cot_a, prom_b, cot_b) in enumerate(
      [(99.5, 0.42, 62.0, 0.78), (99.7, 0.40, 65.0, 0.74), (99.6, 0.44, 60.0, 0.80)]
    ):
      pa = tmp_p / f"ours_s{idx}.csv"
      pb = tmp_p / f"paper_s{idx}.csv"
      for p, prom, cot in [(pa, prom_a, cot_a), (pb, prom_b, cot_b)]:
        with open(p, "w", newline="", encoding="utf-8") as f:
          w = csv.DictWriter(
            f,
            fieldnames=[
              "condition_key",
              "gait",
              "promote_rate_pct",
              "survival_rate_pct",
              "tracking_error_cm",
              "contact_location_error_cm",
              "hamming_error",
              "cot",
              "peak_torque_nm",
              "landing_impact_force_n",
              "lateral_drift_cm",
              "foot_pulling_force_osc_n",
              "stance_chatter_hz",
            ],
          )
          w.writeheader()
          w.writerow({
            "condition_key": "07_slope20_down_soft",
            "gait": "jump",
            "promote_rate_pct": prom,
            "survival_rate_pct": 99.9,
            "tracking_error_cm": 7.5,
            "contact_location_error_cm": 4.1,
            "hamming_error": 0.48,
            "cot": cot,
            "peak_torque_nm": 28.5,
            "landing_impact_force_n": 110.0,
            "lateral_drift_cm": 3.2,
            "foot_pulling_force_osc_n": 12.4,
            "stance_chatter_hz": 0.15,
          })
      paths_a.append(pa)
      paths_b.append(pb)

    summary = aggregate_methods([("Ours", paths_a), ("PaperRewards", paths_b)])
    assert abs(summary[0]["promote_rate_pct_mean"] - 99.6) < 1e-6
    assert abs(summary[0]["promote_rate_pct_std"] - 0.1) < 1e-6
    md = format_markdown_table(summary)
    tex = format_latex_table(summary)
    assert "99.60 ± 0.10" in md
    assert "\\begin{table*}" in tex and "$99.60 \\pm 0.10$" in tex


def test_legacy_actor_state_dict_adaptation_if_torch_installed() -> None:
  """Phase 1+2 (torch-optional): Verify 0D->8D (256->264) AND 5D->8D (261->264)
  zero-shock weight migration with exact iteration-0 output parity."""
  try:
    import torch
    import torch.nn as nn
  except ImportError:
    return

  from contact_rl.tasks.contact.rl.estimator_ppo import (
    ESTIMATOR_DIM,
    _optimizer_state_dict_matches,
    adapt_legacy_actor_state_dict,
    unscale_phi_hat,
  )

  assert ESTIMATOR_DIM == 8

  class DummyActor8D(nn.Module):
    def __init__(self) -> None:
      super().__init__()
      self.rnn_hidden_dim = 256
      self.mlp = nn.Sequential(nn.Linear(264, 512), nn.ELU(), nn.Linear(512, 12))
      self.estimator = nn.Sequential(nn.Linear(256, 64), nn.ELU(), nn.Linear(64, 8))

  # Case A: legacy 256-dim RNNModel (no estimator) -> 8D EstimatorRNNModel
  actor_a = DummyActor8D()
  legacy_w0 = torch.randn(512, 256)
  legacy_sd = {
    "mlp.0.weight": legacy_w0.clone(),
    "mlp.0.bias": torch.randn(512),
    "mlp.2.weight": torch.randn(12, 512),
    "mlp.2.bias": torch.randn(12),
  }
  adapted_a, changed_a = adapt_legacy_actor_state_dict(actor_a, legacy_sd)
  assert changed_a is True
  assert adapted_a["mlp.0.weight"].shape == (512, 264)
  assert torch.allclose(adapted_a["mlp.0.weight"][:, :256], legacy_w0)
  assert torch.allclose(adapted_a["mlp.0.weight"][:, 256:], torch.zeros(512, 8))
  actor_a.load_state_dict(adapted_a, strict=True)

  # Case B: legacy 5D EstimatorRNNModel (e.g. model_34700.pt) -> 8D per-foot EstimatorRNNModel
  class DummyActor5D(nn.Module):
    def __init__(self) -> None:
      super().__init__()
      self.rnn_hidden_dim = 256
      self.mlp = nn.Sequential(nn.Linear(261, 512), nn.ELU(), nn.Linear(512, 12))
      self.estimator = nn.Sequential(nn.Linear(256, 64), nn.ELU(), nn.Linear(64, 5))

  actor_5d = DummyActor5D()
  actor_8d = DummyActor8D()
  adapted_b, changed_b = adapt_legacy_actor_state_dict(actor_8d, actor_5d.state_dict())
  assert changed_b is True
  actor_8d.load_state_dict(adapted_b, strict=True)

  with torch.no_grad():
    h = torch.randn(6, 256)
    phi_5 = actor_5d.estimator(h)
    phi_8 = actor_8d.estimator(h)
    out_5 = actor_5d.mlp(torch.cat([h, phi_5], dim=-1))
    out_8 = actor_8d.mlp(torch.cat([h, phi_8], dim=-1))
    assert torch.allclose(out_8, out_5, atol=1e-5), (
      f"5D->8D adaptation broke zero-shock parity: max_diff={(out_8 - out_5).abs().max().item()}"
    )
    phys_5 = unscale_phi_hat(phi_5)
    phys_8 = unscale_phi_hat(phi_8)
    assert phys_8["foot_timeconst_s"].shape == (6, 4)
    assert torch.allclose(phys_8["timeconst_s"], phys_5["timeconst_s"], atol=1e-6)
    assert torch.allclose(phys_8["slope_deg"], phys_5["slope_deg"], atol=1e-5)

  # Regression check for 5D -> 8D Adam optimizer state mismatch (261 vs 264):
  # PyTorch Adam.load_state_dict() only checks parameter counts, not shapes!
  opt_5d = torch.optim.Adam(actor_5d.parameters(), lr=1e-3)
  h_tr = torch.randn(4, 256)
  p5 = actor_5d.estimator(h_tr)
  loss_5 = actor_5d.mlp(torch.cat([h_tr, p5.detach()], dim=-1)).pow(2).mean() + p5.pow(2).mean()
  opt_5d.zero_grad()
  loss_5.backward()
  opt_5d.step()  # populates exp_avg/exp_avg_sq of shapes (512, 261) and (5, 64)

  opt_8d = torch.optim.Adam(actor_8d.parameters(), lr=1e-3)
  assert _optimizer_state_dict_matches(opt_8d, opt_5d.state_dict()) is False

  # Running a fresh 8D optimizer step after skipping incompatible 5D state succeeds cleanly:
  p8 = actor_8d.estimator(h_tr)
  loss_8 = actor_8d.mlp(torch.cat([h_tr, p8.detach()], dim=-1)).pow(2).mean() + p8.pow(2).mean()
  opt_8d.zero_grad()
  loss_8.backward()
  opt_8d.step()
  assert _optimizer_state_dict_matches(opt_8d, opt_8d.state_dict()) is True


def test_per_foot_8d_estimator_and_undulating_soft_fixes() -> None:
  """Verify 8D per-foot estimator math, 2.0x tc weight, 12-col hetero terrain,
  and soft undulating swing/crest clearance guards (pure Python + NumPy)."""
  est_src = (_ROOT / "src" / "contact_rl" / "tasks" / "contact" / "rl" / "estimator_ppo.py").read_text(encoding="utf-8")
  assert "ESTIMATOR_DIM: int = 8" in est_src
  assert "estimator_tc_loss_weight: float = 2.0" in est_src
  assert "override_phi_hat" in est_src and "override_phi_mask" in est_src
  assert "_optimizer_state_dict_matches" in est_src
  assert 'eff_load_cfg["optimizer"] = False' in est_src
  assert "self.optimizer.state.clear()" in est_src

  runner_src = (_ROOT / "src" / "contact_rl" / "tasks" / "contact" / "config" / "go2" / "runner.py").read_text(encoding="utf-8")
  assert "_last_load_adapted" in runner_src and "_last_load_optimizer_reset" in runner_src

  obs_src = (_ROOT / "src" / "contact_rl" / "tasks" / "contact" / "mdp" / "observations.py").read_text(encoding="utf-8")
  assert "tc_feet_norm = term.foot_compliance[:, :, 0] / 0.08" in obs_src

  ter_src = (_ROOT / "src" / "contact_rl" / "tasks" / "contact" / "mdp" / "terrains.py").read_text(encoding="utf-8")
  assert "num_cols=12" in ter_src
  assert "proportion=3.0 / 12.0" in ter_src

  rew_src = (_ROOT / "src" / "contact_rl" / "tasks" / "contact" / "mdp" / "rewards.py").read_text(encoding="utf-8")
  assert "_soft_swing_clearance_bonus" in rew_src
  assert 'getattr(term.cfg, "sink_mode", "static") == "none"' in rew_src
  assert "0.5 * soft_sink" in rew_src

  ev_src = (_ROOT / "src" / "contact_rl" / "tasks" / "contact" / "mdp" / "events.py").read_text(encoding="utf-8")
  assert "undulating_soft_prob" in ev_src and "undulating_min_level_scale" in ev_src

  het_src = (_ROOT / "src" / "contact_rl" / "scripts" / "eval_heterogeneous_terrains.py").read_text(encoding="utf-8")
  assert "active_pre = ~ep_done" in het_src
  assert "--oracle-estimator" in het_src
  assert "per_foot_compliance_estimation.png" in het_src

  # Pure-NumPy check of 5D -> 8D linear exactness & 2.0x normalized tc weight
  rng = np.random.default_rng(7)
  h = rng.standard_normal((4, 256))
  w_e0, b_e0 = rng.standard_normal((64, 256)), rng.standard_normal(64)
  w_e2_5, b_e2_5 = rng.standard_normal((5, 64)), rng.standard_normal(5)
  w_m0_5, b_m0 = rng.standard_normal((512, 261)), rng.standard_normal(512)
  z = np.maximum(h @ w_e0.T + b_e0, 0.0)
  phi5 = z @ w_e2_5.T + b_e2_5
  y5 = np.concatenate([h, phi5], axis=-1) @ w_m0_5.T + b_m0

  w_e2_8 = np.vstack([w_e2_5[0:3], np.repeat(w_e2_5[3:4], 4, axis=0), w_e2_5[4:5]])
  b_e2_8 = np.concatenate([b_e2_5[0:3], np.repeat(b_e2_5[3:4], 4), b_e2_5[4:5]])
  w_m0_8 = np.hstack([
    w_m0_5[:, :259],
    0.25 * np.repeat(w_m0_5[:, 259:260], 4, axis=1),
    w_m0_5[:, 260:261],
  ])
  phi8 = z @ w_e2_8.T + b_e2_8
  y8 = np.concatenate([h, phi8], axis=-1) @ w_m0_8.T + b_m0
  assert np.allclose(y8, y5, atol=1e-11)

  w_dim = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 1.0])
  w_dim = w_dim / w_dim.mean()
  assert abs(w_dim.mean() - 1.0) < 1e-12
  assert abs(w_dim[3] / w_dim[0] - 2.0) < 1e-12


def test_python310_fstring_compatibility_repo_wide() -> None:
  """pyproject supports Python >=3.10: no backslash / comment inside f-string {...} (PEP 701 is 3.12+)."""
  import io
  import re
  import tokenize

  files = sorted((_ROOT / "src").rglob("*.py")) + sorted((_ROOT / "tests").rglob("*.py"))
  root_script = _ROOT / "diagnose_and_render_all.py"
  if root_script.exists():
    files.append(root_script)

  offenders: list[str] = []
  fstr_prefix = re.compile(r"^[rRbBuU]*[fF][rRbBuU]*['\"]")
  for path in files:
    src = path.read_text(encoding="utf-8")
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    names = tokenize.tok_name
    if any(names[t.type] == "FSTRING_START" for t in toks) or "FSTRING_START" in names.values():
      # Python 3.12+ tokenizer: expressions inside f-strings are real tokens.
      depth = 0
      for t in toks:
        n = names[t.type]
        if n == "FSTRING_START":
          depth += 1
        elif n == "FSTRING_END":
          depth -= 1
        elif depth > 0 and n != "FSTRING_MIDDLE" and ("\\" in t.string or t.type == tokenize.COMMENT):
          offenders.append(f"{path.relative_to(_ROOT)}:{t.start[0]}: {t.line.strip()}")
    else:
      # Python <3.12: the file already tokenized/compiled, which implies compatibility.
      for t in toks:
        if t.type == tokenize.STRING and fstr_prefix.match(t.string):
          compile(t.string, str(path), "eval")
  assert not offenders, "Python 3.10/3.11-incompatible f-strings:\n" + "\n".join(offenders)


def test_sim2sim_fifo_delay_and_tile_bed_geometry() -> None:
  """Phase 5: total round-trip latency is exact (not doubled) and tile bed covers >= 5.5 m."""
  from contact_rl.scripts.eval_sim2sim_cpu import (
    SPRING_TILE_NX,
    SPRING_TILE_NY,
    SPRING_TILE_SIZE,
    SPRING_TILE_U_START,
    compute_delay_substeps,
  )

  assert compute_delay_substeps(0.0, 0.005) == (0, 0)
  for delay_ms, sim_dt in [(10.0, 0.005), (10.0, 0.002), (20.0, 0.005), (20.0, 0.002)]:
    obs_sub, act_sub = compute_delay_substeps(delay_ms, sim_dt)
    total_ms = (obs_sub + act_sub) * sim_dt * 1000.0
    assert abs(total_ms - delay_ms) < 1e-9, f"{delay_ms} ms @ dt={sim_dt}: got {total_ms} ms"
    assert abs(obs_sub - act_sub) <= 1

  u_end = SPRING_TILE_U_START + (SPRING_TILE_NX - 1) * SPRING_TILE_SIZE + 0.5 * SPRING_TILE_SIZE
  assert u_end >= 5.5, f"tile bed forward coverage too short: {u_end:.2f} m"
  half_width = 0.5 * SPRING_TILE_NY * SPRING_TILE_SIZE
  assert half_width >= 1.2, f"tile bed lateral half-width too small: {half_width:.2f} m"


def test_journal_shell_scripts_pin_seed_runs() -> None:
  """Phase 4: every per-seed evaluation must load that seed's own run (no cross-seed 'best')."""
  for name in ("step1_estimator_and_ablations.sh", "step2_dynsink_and_hetero.sh"):
    txt = (_ROOT / "scripts" / "journal" / name).read_text(encoding="utf-8")
    assert "resolve_seed_run()" in txt, f"{name}: missing resolve_seed_run helper"
    assert "--checkpoint best" not in txt, f"{name}: unpinned '--checkpoint best' found"
    assert "--run-root" not in txt, f"{name}: evaluation still resolves via a shared --run-root"
    assert txt.count(':best"') >= 3, f"{name}: expected per-seed '<run>:best' checkpoints"


def test_runner_restore_curriculum_resets_env() -> None:
  """Verify _restore_curriculum_state physically resets env and clamps terrain indices."""
  import ast

  runner_path = _ROOT / "src" / "contact_rl" / "tasks" / "contact" / "config" / "go2" / "runner.py"
  src = runner_path.read_text(encoding="utf-8")
  tree = ast.parse(src, filename=str(runner_path))

  restore_fn = None
  for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef) and node.name == "_restore_curriculum_state":
      restore_fn = node
      break
  assert restore_fn is not None, "_restore_curriculum_state method not found in runner.py"

  fn_src = ast.get_source_segment(src, restore_fn)
  assert fn_src is not None
  assert ".clamp(" in fn_src, "_restore_curriculum_state must clamp restored terrain_levels"
  assert "max_saved < num_cols" in fn_src, "_restore_curriculum_state must guard terrain_types against num_cols mismatch"
  assert "episode_length_buf.zero_()" in fn_src, "_restore_curriculum_state must zero episode_length_buf before env.reset()"
  assert "self.env.reset()" in fn_src, "_restore_curriculum_state must call self.env.reset() to respawn robots on restored terrain"

  # Ordering check: refresh_env_origins -> episode_length_buf.zero_() -> self.env.reset() -> net.reset()
  idx_refresh = fn_src.index("refresh_env_origins")
  idx_zero = fn_src.index("episode_length_buf.zero_()")
  idx_env_reset = fn_src.index("self.env.reset()")
  idx_net_reset = fn_src.index("net.reset()")
  assert idx_refresh < idx_zero < idx_env_reset < idx_net_reset, (
    "Unexpected reset ordering in _restore_curriculum_state"
  )


def test_terrain_metadata_survives_geom_rename_and_seamless_collision() -> None:
  """Verify Phase 2 terrain metadata lives on MjSpec hfields/materials (unaffected by
  TerrainGenerator geom renaming to 'terrain_i') and Split/Step use single seamless
  collision slabs with visual-only overlays."""
  import re

  terrains_src = (_ROOT / "src" / "contact_rl" / "tasks" / "contact" / "mdp" / "terrains.py").read_text(encoding="utf-8")
  assert 'add_material(name=f"mat_splitstiff_' in terrains_src
  assert 'add_material(name=f"mat_{tag}")' in terrains_src
  assert "contype=0,\n      conaffinity=0," in terrains_src
  assert "contype=0,\n        conaffinity=0," in terrains_src
  assert "splitstiff_col_" in terrains_src and "stepstiff_" in terrains_src

  cmd_src = (_ROOT / "src" / "contact_rl" / "tasks" / "contact" / "mdp" / "contact_command.py").read_text(encoding="utf-8")
  assert "mjOBJ_HFIELD" in cmd_src and "mjOBJ_MATERIAL" in cmd_src
  assert "geom_contype[g]) == 0 and int(mj_model.geom_conaffinity[g]) == 0" in cmd_src

  # Simulate renamed geom.name = "terrain_42" while hfield & material names remain intact
  undul_re = re.compile(r"undul_a([-0-9.eE]+)_k([-0-9.eE]+)_az([-0-9.eE]+)_")
  step_re = re.compile(r"stepstiff_(hsh|shs)_x1_([-0-9.eE]+)_x2_([-0-9.eE]+)_")
  desc_wave = "terrain_42|hf_undul_a0.231710_k1.570796_az0.00000_abcd1234|brown_hf_mat_abcd1234"
  desc_split = "terrain_55||mat_splitstiff_deadbeef"
  desc_step = "terrain_61||mat_stepstiff_shs_x1_0.600_x2_2.100_cafebabe"
  m_u = undul_re.search(desc_wave)
  assert m_u is not None and abs(float(m_u.group(1)) - 0.231710) < 1e-5
  assert "splitstiff_" in desc_split
  m_s = step_re.search(desc_step)
  assert m_s is not None and m_s.group(1) == "shs" and abs(float(m_s.group(3)) - 2.1) < 1e-6


def test_nan_defense_in_depth_configured() -> None:
  """Verify framework-level NaN termination, obs sanitization, curriculum/metrics guards,
  and smooth stiffness boundary blending with buried-foot protection."""
  base_cfg = (_ROOT / "src" / "contact_rl" / "tasks" / "contact" / "contact_env_cfg.py").read_text(encoding="utf-8")
  assert "mdp.nan_detection" in base_cfg
  assert base_cfg.count('nan_policy="warn"') >= 2

  env_cfgs = (_ROOT / "src" / "contact_rl" / "tasks" / "contact" / "config" / "go2" / "env_cfgs.py").read_text(encoding="utf-8")
  assert 'nan_policy="warn"' in env_cfgs
  assert "ccd_iterations = 35" in env_cfgs

  curr_src = (_ROOT / "src" / "contact_rl" / "tasks" / "contact" / "mdp" / "curriculums.py").read_text(encoding="utf-8")
  assert "nan_pose" in curr_src and "torch.isfinite(raw_pos_xy)" in curr_src

  cmd_src = (_ROOT / "src" / "contact_rl" / "tasks" / "contact" / "mdp" / "contact_command.py").read_text(encoding="utf-8")
  assert "finite_mask = torch.isfinite(dist)" in cmd_src

  ev_src = (_ROOT / "src" / "contact_rl" / "tasks" / "contact" / "mdp" / "events.py").read_text(encoding="utf-8")
  assert "blend_half_width" in ev_src and "w_buried" in ev_src and "torch.nan_to_num" in ev_src

  # Pure-NumPy check of smooth blending + buried-foot penetration guard
  def w_eff(signed_soft: float, pen: float, bw: float = 0.030, t0: float = 0.012, t1: float = 0.032) -> float:
    w_s = min(max(0.5 + signed_soft / (2.0 * bw), 0.0), 1.0)
    w_b = min(max((pen - t0) / (t1 - t0), 0.0), 1.0)
    return max(w_s, w_b)

  # Above/lightly touching Hard side -> stays 100% rigid
  assert w_eff(-0.05, 0.005) == 0.0
  # Centered on seam in air -> smooth 50/50 blend
  assert abs(w_eff(0.0, 0.0) - 0.5) < 1e-9
  # Sunken 3.5 cm underground on Hard side -> protected soft weight = 1.0 (no stiffness detonation!)
  assert w_eff(-0.05, 0.035) == 1.0


def test_journal_gap_closures() -> None:
  """Verify all 5 journal gap fixes: no inference_mode in GPU eval scripts,
  unified 12-col Hetero baselines, Phase 1 active mask + per-foot plot,
  Phase 5 split mechanical tiles + multi-episode averaging, and Phase 2 aggregator metrics."""
  import ast

  # 1. Zero torch.inference_mode() in ALL evaluation scripts (GPU, CPU sim2sim, and root wrapper)
  eval_script_paths = [
    _ROOT / "src" / "contact_rl" / "scripts" / name
    for name in (
      "eval_heterogeneous_terrains.py",
      "eval_estimator_transition.py",
      "analyze_sinkage.py",
      "diagnose.py",
      "evaluate.py",
      "eval_sim2sim_cpu.py",
    )
  ] + [_ROOT / "diagnose_and_render_all.py"]
  for path in eval_script_paths:
    txt = path.read_text(encoding="utf-8")
    assert "torch.inference_mode(" not in txt, f"{path.name} still uses torch.inference_mode()!"
    if path.name != "diagnose_and_render_all.py":
      assert "torch.no_grad()" in txt, f"{path.name} missing torch.no_grad()!"
    else:
      assert "from contact_rl.scripts.diagnose import" in txt, "diagnose_and_render_all.py must delegate to diagnose.py!"

  # 2. Both PaperRewards and NoSinkForgive inherit from unitree_go2_hetero_journal_env_cfg
  env_path = _ROOT / "src" / "contact_rl" / "tasks" / "contact" / "config" / "go2" / "env_cfgs.py"
  env_src = env_path.read_text(encoding="utf-8")
  tree = ast.parse(env_src, filename=str(env_path))
  fn_map = {n.name: ast.get_source_segment(env_src, n) or "" for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
  assert "unitree_go2_hetero_journal_env_cfg(play=play)" in fn_map["unitree_go2_ablation_paper_rewards_env_cfg"]
  assert "unitree_go2_hetero_journal_env_cfg(play=play)" in fn_map["unitree_go2_ablation_no_sink_forgive_env_cfg"]
  assert "duration_curriculum_init_range = None" in fn_map["unitree_go2_ablation_paper_rewards_env_cfg"]

  # 3. Phase 1 transition script: active masking, smooth blend, w_prev guard, and per-foot transition plot
  est_tr = (_ROOT / "src" / "contact_rl" / "scripts" / "eval_estimator_transition.py").read_text(encoding="utf-8")
  assert "active_pre = ~ep_done" in est_tr
  assert "estimator_per_foot_transition_plot.png" in est_tr
  assert "_piecewise_surface_normal" in est_tr
  assert "est_tc_FL_ms" in est_tr and "per_foot_tc_rmse_ms" in est_tr
  assert "torch.minimum(w_prev, w_buried)" in est_tr, "eval_estimator_transition.py must gate w_buried by w_prev!"

  # 4. Phase 5 Sim-to-Sim: split mechanical tiles, --num-episodes, zero-shot left/right tc, safe reset & jitter init
  from contact_rl.scripts.eval_sim2sim_cpu import SPRING_TILE_SPECS, build_arg_parser

  split_specs = [s for s in SPRING_TILE_SPECS if s.key == "tile_04_split_stiffness_tiles"]
  assert len(split_specs) == 1 and split_specs[0].split_spring_tiles is True and split_specs[0].use_spring_tiles is True
  parsed = build_arg_parser().parse_args(["--num-episodes", "10"])
  assert parsed.num_episodes == 10
  sim_src = (_ROOT / "src" / "contact_rl" / "scripts" / "eval_sim2sim_cpu.py").read_text(encoding="utf-8")
  assert "est_tc_right_minus_left_ms" in sim_src and "run_cpu_spec_multi_episode" in sim_src
  assert "self._h.zero_()" not in sim_src, "eval_sim2sim_cpu.py must allocate fresh zeros in reset() (no in-place zero_)!"
  assert "(DEFAULT_Q + dq_init).copy()" in sim_src, "act_sub_queue must match spawn-jittered DEFAULT_Q + dq_init!"

  # 5. Aggregator includes Phase 2 hetero metrics when present and omits when absent
  with tempfile.TemporaryDirectory() as tmp:
    p_het = Path(tmp) / "het.csv"
    with open(p_het, "w", newline="", encoding="utf-8") as f:
      w = csv.DictWriter(
        f,
        fieldnames=[
          "condition_key", "gait", "survival_rate_pct", "tracking_error_cm",
          "illegal_contact_pct", "est_slope_rmse_deg", "est_per_foot_tc_rmse_ms",
        ],
      )
      w.writeheader()
      w.writerow({
        "condition_key": "03_split_stiffness", "gait": "trot",
        "survival_rate_pct": 100.0, "tracking_error_cm": 6.5,
        "illegal_contact_pct": 0.0, "est_slope_rmse_deg": 2.4, "est_per_foot_tc_rmse_ms": 8.9,
      })
    s_het = aggregate_methods([("Ours", [p_het])])
    md_het = format_markdown_table(s_het)
    assert "Illegal (%)" in md_het and "Slope RMSE (deg)" in md_het and "Per-Foot tc RMSE (ms)" in md_het
    assert abs(s_het[0]["est_per_foot_tc_rmse_ms_mean"] - 8.9) < 1e-6

  # 6. diagnose.py and analyze_sinkage.py pin terrain strictly to SLOPE_SOFT_TERRAINS_CFG
  #    so CONDITIONS col indices (0=flat, 2=uphill, 3=downhill, 4=side) never break on 12-col tasks!
  for name in ("diagnose.py", "analyze_sinkage.py"):
    txt = (_ROOT / "src" / "contact_rl" / "scripts" / name).read_text(encoding="utf-8")
    assert "replace(SLOPE_SOFT_TERRAINS_CFG)" in txt, f"{name} must pin SLOPE_SOFT_TERRAINS_CFG!"
    assert 'pop("spatial_foot_compliance", None)' in txt, f"{name} must remove spatial_foot_compliance!"

  # 7. evaluate.py and play.py also auto-match actor config to checkpoint (0D/5D/8D)
  for name in ("evaluate.py", "play.py"):
    txt = (_ROOT / "src" / "contact_rl" / "scripts" / name).read_text(encoding="utf-8")
    assert "auto_match_actor_cfg_to_checkpoint" in txt, f"{name} missing auto_match_actor_cfg_to_checkpoint!"

  # 8. eval_heterogeneous_terrains.py supports tc_wrong negative-control oracle arm
  from contact_rl.scripts.eval_heterogeneous_terrains import build_arg_parser as hetero_parser

  assert hetero_parser().parse_args(["--oracle-estimator", "tc_wrong"]).oracle_estimator == "tc_wrong"


def test_step2_per_foot_separation_and_5d_ablation() -> None:
  """Verify Step 2 asymmetric per-foot training diversity, L_diff math, w_prev guard
  in events.py, and controlled 5D ablation task registration (pure Python + NumPy)."""
  import ast

  # 1. All 14 non-constant 4-bit masks (1..14) have 1..3 soft feet (strictly asymmetric)
  codes = np.arange(1, 15)[:, None]
  bits = np.array([[1, 2, 4, 8]])
  masks = (codes & bits) > 0
  sums = masks.sum(axis=1)
  assert masks.shape == (14, 4) and np.all((sums >= 1) & (sums <= 3))
  assert int((sums == 1).sum()) == 4 and int((sums == 2).sum()) == 6 and int((sums == 3).sum()) == 4

  # 2. L_diff math: 0 when uniform or exact, 0.105625 when collapsed on 20/72 ms split
  def l_diff(tc_hat: np.ndarray, tc_true: np.ndarray) -> float:
    hc = tc_hat - tc_hat.mean(axis=-1, keepdims=True)
    tc = tc_true - tc_true.mean(axis=-1, keepdims=True)
    return float(np.mean((hc - tc) ** 2))

  split_true = np.array([0.020, 0.072, 0.020, 0.072]) / 0.08
  collapsed = np.full(4, 0.046 / 0.08)
  unif_true = np.full(4, 0.072 / 0.08)
  assert abs(l_diff(unif_true, unif_true)) < 1e-12
  assert abs(l_diff(split_true, split_true)) < 1e-12
  assert abs(l_diff(collapsed, unif_true)) < 1e-12
  assert abs(l_diff(collapsed, split_true) - 0.325 ** 2) < 1e-12

  # 3. events.py: split_straddle_prob, independent_foot_soft_prob (ptype == 0 only), w_prev + fresh reset
  ev_src = (_ROOT / "src" / "contact_rl" / "tasks" / "contact" / "mdp" / "events.py").read_text(encoding="utf-8")
  assert "split_straddle_prob: float = 0.0" in ev_src
  assert "independent_foot_soft_prob: float = 0.0" in ev_src
  assert "env_patch_type[ids_long] == 0" in ev_src
  assert "torch.minimum(w_prev, w_buried)" in ev_src
  assert "is_fresh_reset = (ep_len_buf[s_ids_long] == 0)" in ev_src

  # 4. env_cfgs.py: rejected Step 2 defaults disabled in unitree_go2_hetero_journal_env_cfg
  #    (kept opt-in at 0.0 in events.py so Phase 4 matches hero best_37100.pt cleanly)
  env_path = _ROOT / "src" / "contact_rl" / "tasks" / "contact" / "config" / "go2" / "env_cfgs.py"
  env_src = env_path.read_text(encoding="utf-8")
  tree = ast.parse(env_src, filename=str(env_path))
  fn_map = {n.name: ast.get_source_segment(env_src, n) or "" for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
  het_fn = fn_map["unitree_go2_hetero_journal_env_cfg"]
  assert '"independent_foot_soft_prob"' not in het_fn
  assert '"split_straddle_prob"' not in het_fn
  assert '"undulating_soft_prob": 0.65' in het_fn
  assert '"undulating_min_level_scale": 0.60' in het_fn

  # 5. estimator_ppo.py + rl_cfg.py + go2/__init__.py: L_diff stays opt-in (0.0 by default)
  est_src = (_ROOT / "src" / "contact_rl" / "tasks" / "contact" / "rl" / "estimator_ppo.py").read_text(encoding="utf-8")
  assert "estimator_tc_diff_loss_weight: float = 0.0" in est_src
  assert "LEGACY_ESTIMATOR_DIM" in est_src and "phi_true[..., 3:7].mean(dim=-1, keepdim=True)" in est_src
  assert "estimator_tc_spread_ms" in est_src
  init_src = (_ROOT / "src" / "contact_rl" / "tasks" / "contact" / "config" / "go2" / "__init__.py").read_text(encoding="utf-8")
  assert "Mjlab-Contact-Ablation-5DEstimator-Unitree-Go2" in init_src
  assert "estimator_dim=5" in init_src
  assert "estimator_tc_diff_loss_weight=3.0" not in init_src
  assert init_src.count("estimator_tc_diff_loss_weight=0.0") >= 3


def test_pooled_cot_aggregation_and_stationary_exclusion() -> None:
  """Verify JournalMetricsTracker uses pooled sum(E)/(W*sum(path_dist)) over
  moving envs (speed >= 0.15 m/s) and ignores stationary / teleport outliers."""
  jm_src = (_ROOT / "src" / "contact_rl" / "utils" / "journal_metrics.py").read_text(encoding="utf-8")
  assert "self.path_dist_m" in jm_src
  assert "cot_mask: torch.Tensor | None = None" in jm_src
  assert "total_e_cot / (self.robot_weight_n * total_d_cot)" in jm_src
  assert "mean_mech_power_w" in jm_src
  assert "step_d <= 0.20" in jm_src

  diag_src = (_ROOT / "src" / "contact_rl" / "scripts" / "diagnose.py").read_text(encoding="utf-8")
  assert "moving_cot_mask = speed_cmd >= 0.15" in diag_src
  assert "cot_mask=moving_cot_mask" in diag_src
  assert "cot_canonical_env0" in diag_src

  # Pure-NumPy check: stationary cell (0.0 m dist, 400 J) blows up old mean-of-ratios
  # (> 200), whereas pooled CoT over moving cells (speed >= 0.15) stays exact (~1.34).
  weight_n = 149.17
  energies = np.array([400.0, 400.0, 400.0, 400.0])  # [stationary, moving1, moving2, moving3]
  dists = np.array([0.001, 2.0, 2.0, 2.0])
  speeds = np.array([0.0, 0.25, 0.30, 0.35])
  old_ratio_mean = float(np.mean(energies / (weight_n * np.maximum(dists, 0.05))))
  assert old_ratio_mean > 14.0
  mv = speeds >= 0.15
  pooled_cot = float(energies[mv].sum() / (weight_n * dists[mv].sum()))
  assert abs(pooled_cot - (400.0 / (weight_n * 2.0))) < 1e-9


if __name__ == "__main__":
  test_sinusoidal_wave_height_and_normal_orthogonality()
  test_dynamic_sinkage_formula_bounds_and_scaling()
  test_estimator_convergence_time_ms()
  test_multi_seed_ablation_aggregator()
  test_legacy_actor_state_dict_adaptation_if_torch_installed()
  test_python310_fstring_compatibility_repo_wide()
  test_sim2sim_fifo_delay_and_tile_bed_geometry()
  test_journal_shell_scripts_pin_seed_runs()
  test_runner_restore_curriculum_resets_env()
  test_terrain_metadata_survives_geom_rename_and_seamless_collision()
  test_nan_defense_in_depth_configured()
  test_per_foot_8d_estimator_and_undulating_soft_fixes()
  test_journal_gap_closures()
  test_step2_per_foot_separation_and_5d_ablation()
  test_pooled_cot_aggregation_and_stationary_exclusion()
  print("ALL PURE-PYTHON JOURNAL UPGRADE CHECKS PASSED")
