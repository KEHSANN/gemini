"""Sloped, compliant (soft), undulating, split-stiffness, and step-change terrains
for Unitree Go2.

Provides:
  * ``BoxSlopedTerrainCfg``            : 0-20 deg planar sloped ramps (v13 baseline)
  * ``HfUndulatingSinusoidalTerrainCfg`` : Phase 2.1 smooth sinusoidal hills/valleys
      ``z(u) = A * sin(k * u)`` up to 20 deg max slope (exact MuJoCo C hfield mapping)
  * ``SplitStiffnessTerrainCfg``       : Phase 2.2 dual-lane terrain (left Hard, right Soft)
  * ``StepChangeStiffnessTerrainCfg``  : Phase 2.3 sequential Hard->Soft->Hard and
      Soft->Hard->Soft stiffness step-change corridors
  * ``SLOPE_SOFT_TERRAINS_CFG``        : original 8x8 planar slope curriculum
  * ``HETEROGENEOUS_SLOPE_SOFT_TERRAINS_CFG`` : Phase 2 8x10 mixed planar + undulating
      + split-stiffness + step-change training curriculum
  * ``HETEROGENEOUS_EVAL_TERRAINS_CFG`` : Phase 2 dedicated 4-regime evaluation suite
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import uuid

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeneratorCfg,
  TerrainGeometry,
  TerrainOutput,
)

# Natural brown palette: dark rich brown for hard ground, light sandy tan for soft ground.
HARD_DARK_BROWN_RGBA = (0.34, 0.20, 0.10, 1.0)
MEDIUM_SOFT_BROWN_RGBA = (0.64, 0.46, 0.28, 1.0)
SOFT_LIGHT_BROWN_RGBA = (0.88, 0.75, 0.58, 1.0)


def _quat_from_normal(nx: float, ny: float, nz: float) -> tuple[float, float, float, float]:
  """Unit quaternion ``(w, x, y, z)`` rotating ``[0, 0, 1]`` to ``[nx, ny, nz]``."""
  w = 1.0 + nz
  vx, vy, vz = -ny, nx, 0.0
  norm = math.sqrt(w * w + vx * vx + vy * vy + vz * vz)
  if norm < 1e-8:
    return (0.0, 1.0, 0.0, 0.0)
  return (w / norm, vx / norm, vy / norm, vz / norm)


def _brown_texture_by_height(
  spec: mujoco.MjSpec,
  normalized_elevation: np.ndarray,
  unique_id: str,
  texture_size: int = 128,
) -> str:
  """Attach a warm brown elevation-shaded 2D texture for MuJoCo heightfields."""
  from scipy import ndimage

  tex_name = f"brown_hf_tex_{unique_id}"
  texture = spec.add_texture(
    name=tex_name,
    type=mujoco.mjtTexture.mjTEXTURE_2D,
    width=texture_size,
    height=texture_size,
  )
  zoom_y = texture_size / max(normalized_elevation.shape[0], 1)
  zoom_x = texture_size / max(normalized_elevation.shape[1], 1)
  elev = np.clip(np.asarray(ndimage.zoom(normalized_elevation, (zoom_y, zoom_x), order=1)), 0.0, 1.0)

  # Trough (0.0) -> Medium warm brown; Crest (1.0) -> Light sandy brown
  lo = np.array(MEDIUM_SOFT_BROWN_RGBA[:3], dtype=np.float32)
  hi = np.array(SOFT_LIGHT_BROWN_RGBA[:3], dtype=np.float32)
  rgb = lo[None, None, :] + elev[:, :, None] * (hi - lo)[None, None, :]
  rgb_u8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
  texture.data = np.flipud(rgb_u8).tobytes()

  mat_name = f"brown_hf_mat_{unique_id}"
  mat = spec.add_material(name=mat_name)
  mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex_name
  return mat_name


@dataclass(kw_only=True)
class BoxSlopedTerrainCfg(SubTerrainCfg):
  """A single large tilted box ramp whose top surface center sits at z = 0."""

  slope_deg_range: tuple[float, float] = (0.0, 20.0)
  """Min and max slope angle in degrees, interpolated by row ``difficulty``."""
  azimuth_deg: float = 0.0
  """Direction of steepest ascent in degrees (0 = +X, 90 = +Y, 180 = -X, 270 = -Y)."""
  thickness: float = 0.60
  """Thickness of the box slab in meters."""
  rgba: tuple[float, float, float, float] = SOFT_LIGHT_BROWN_RGBA

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    slope_deg = self.slope_deg_range[0] + float(difficulty) * (
      self.slope_deg_range[1] - self.slope_deg_range[0]
    )
    slope_rad = math.radians(slope_deg)
    az_rad = math.radians(self.azimuth_deg)

    nx = -math.sin(slope_rad) * math.cos(az_rad)
    ny = -math.sin(slope_rad) * math.sin(az_rad)
    nz = math.cos(slope_rad)
    quat = _quat_from_normal(nx, ny, nz)

    hz = 0.5 * self.thickness
    cx, cy = 0.5 * self.size[0], 0.5 * self.size[1]
    box_pos = (cx - hz * nx, cy - hz * ny, -hz * nz)
    box = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(cx, cy, hz),
      pos=box_pos,
      quat=quat,
      rgba=self.rgba,
    )
    t = min(max(slope_deg / 20.0, 0.0), 1.0)
    color = tuple(
      (1.0 - 0.30 * t) * SOFT_LIGHT_BROWN_RGBA[k] + (0.30 * t) * MEDIUM_SOFT_BROWN_RGBA[k]
      for k in range(4)
    )
    origin = np.array([cx, cy, 0.0], dtype=np.float64)
    return TerrainOutput(
      origin=origin,
      geometries=[TerrainGeometry(geom=box, color=color)],  # type: ignore[arg-type]
    )


@dataclass(kw_only=True)
class HfUndulatingSinusoidalTerrainCfg(SubTerrainCfg):
  """Phase 2.1: Continuous sinusoidal undulating hills & valleys with exact
  peak slope ``slope_deg_range`` (up to 20 degrees):

      z(dx, dy) = A * sin(k * (dx * cos(az) + dy * sin(az)))
      k = 2 * pi / wavelength_m,   A = tan(slope_max) / k

  At the patch center ``(dx=0, dy=0)``, ``z = 0`` and slope is ``+slope_max``
  uphill, transitioning smoothly over a crest (front feet downhill while hind
  feet are still uphill) into ``-slope_max`` downhill and through the trough.
  """

  slope_deg_range: tuple[float, float] = (2.0, 20.0)
  wavelength_m: float = 4.0
  azimuth_deg: float = 0.0
  horizontal_scale: float = 0.08
  base_thickness: float = 0.50

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    slope_deg = self.slope_deg_range[0] + float(difficulty) * (
      self.slope_deg_range[1] - self.slope_deg_range[0]
    )
    slope_rad = math.radians(slope_deg)
    az_rad = math.radians(self.azimuth_deg)
    k = 2.0 * math.pi / max(float(self.wavelength_m), 0.5)
    amp = math.tan(slope_rad) / k

    lx, ly = float(self.size[0]), float(self.size[1])
    ncol = max(int(round(lx / self.horizontal_scale)) + 1, 16)
    nrow = max(int(round(ly / self.horizontal_scale)) + 1, 16)

    # MuJoCo C convention (engine_ray.c): columns c map to X, rows r map to Y!
    x_coords = np.linspace(-0.5 * lx, 0.5 * lx, ncol, dtype=np.float64)
    y_coords = np.linspace(-0.5 * ly, 0.5 * ly, nrow, dtype=np.float64)
    xx, yy = np.meshgrid(x_coords, y_coords, indexing="xy")  # shape (nrow, ncol)
    u = xx * math.cos(az_rad) + yy * math.sin(az_rad)
    heights = amp * np.sin(k * u)

    z_span = max(2.0 * amp, 1e-3)
    z_offset = -amp
    norm_elev = np.clip((heights - z_offset) / z_span, 0.0, 1.0).astype(np.float32)

    uid = uuid.uuid4().hex[:8]
    tag = f"undul_a{amp:.6f}_k{k:.6f}_az{az_rad:.5f}_{uid}"
    field = spec.add_hfield(
      name=f"hf_{tag}",
      size=[0.5 * lx, 0.5 * ly, z_span, self.base_thickness],
      nrow=nrow,
      ncol=ncol,
      userdata=norm_elev.flatten().tolist(),
    )
    mat_name = _brown_texture_by_height(spec, norm_elev, uid)
    cx, cy = 0.5 * lx, 0.5 * ly
    hfield_geom = body.add_geom(
      name=tag,
      type=mujoco.mjtGeom.mjGEOM_HFIELD,
      hfieldname=field.name,
      pos=[cx, cy, z_offset],
      material=mat_name,
    )
    origin = np.array([cx, cy, 0.0], dtype=np.float64)
    return TerrainOutput(
      origin=origin,
      geometries=[TerrainGeometry(geom=hfield_geom, hfield=field)],
    )


@dataclass(kw_only=True)
class SplitStiffnessTerrainCfg(SubTerrainCfg):
  """Phase 2.2: Asymmetric split-stiffness corridor where left lane (``y_local >= 0``)
  is Hard Dark Brown and right lane (``y_local < 0``) is Soft Light Brown.

  Left feet (FL, RL) experience rigid ground while right feet (FR, RR) sink into
  spongy ground simultaneously (updated live per foot by ``update_spatial_foot_compliance``).
  """

  slope_deg_range: tuple[float, float] = (0.0, 15.0)
  thickness: float = 0.60

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    slope_deg = self.slope_deg_range[0] + float(difficulty) * (
      self.slope_deg_range[1] - self.slope_deg_range[0]
    )
    slope_rad = math.radians(slope_deg)
    nx, ny, nz = -math.sin(slope_rad), 0.0, math.cos(slope_rad)
    quat = _quat_from_normal(nx, ny, nz)

    hz = 0.5 * self.thickness
    cx, cy = 0.5 * self.size[0], 0.5 * self.size[1]
    qy = 0.25 * self.size[1]
    uid = uuid.uuid4().hex[:8]

    # Bind patch metadata onto an MjSpec material name because mjlab's
    # TerrainGenerator.compile() renames every geom in body("terrain") to "terrain_i",
    # whereas material names remain intact on mj_model.
    mat = spec.add_material(name=f"mat_splitstiff_{uid}")
    mat.rgba = SOFT_LIGHT_BROWN_RGBA

    # Single seamless collision slab across the entire patch (zero internal seam at y = 0).
    col_box = body.add_geom(
      name=f"splitstiff_col_{uid}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(cx, cy, hz),
      pos=(cx - hz * nx, cy - hz * ny, -hz * nz),
      quat=quat,
      material=mat.name,
      rgba=SOFT_LIGHT_BROWN_RGBA,
      contype=1,
      conaffinity=1,
    )
    # Visual-only Dark Brown overlay on left lane (y_local >= 0); contype=conaffinity=0
    # guarantees zero phantom collision edges at y_local = 0.
    vis_eps = 0.0005
    left_vis = body.add_geom(
      name=f"splitstiff_vis_hard_{uid}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(cx, qy, 0.001),
      pos=(cx + vis_eps * nx, cy + qy + vis_eps * ny, vis_eps * nz),
      quat=quat,
      rgba=HARD_DARK_BROWN_RGBA,
      contype=0,
      conaffinity=0,
    )
    origin = np.array([cx, cy, 0.0], dtype=np.float64)
    return TerrainOutput(
      origin=origin,
      geometries=[
        TerrainGeometry(geom=col_box, color=SOFT_LIGHT_BROWN_RGBA),  # type: ignore[arg-type]
        TerrainGeometry(geom=left_vis, color=HARD_DARK_BROWN_RGBA),  # type: ignore[arg-type]
      ],
    )


@dataclass(kw_only=True)
class StepChangeStiffnessTerrainCfg(SubTerrainCfg):
  """Phase 2.3: Sudden stiffness step-change corridor along ``+X``:
    * ``mode="hsh"``: Hard (dx < x1) -> Soft Spongy (x1 <= dx < x2) -> Hard (dx >= x2)
    * ``mode="shs"``: Soft Spongy (dx < x1) -> Hard (x1 <= dx < x2) -> Soft (dx >= x2)

  Uses a single seamless collision slab (with a named MjSpec material carrying the
  corridor metadata) plus non-colliding visual overlays so feet never snag on
  internal vertical seams at ``x1`` and ``x2``.
  """

  slope_deg_range: tuple[float, float] = (0.0, 15.0)
  mode: str = "hsh"  # "hsh" (Hard->Soft->Hard) or "shs" (Soft->Hard->Soft)
  x1: float = 0.60
  x2: float = 2.10
  thickness: float = 0.60

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    slope_deg = self.slope_deg_range[0] + float(difficulty) * (
      self.slope_deg_range[1] - self.slope_deg_range[0]
    )
    slope_rad = math.radians(slope_deg)
    nx, ny, nz = -math.sin(slope_rad), 0.0, math.cos(slope_rad)
    tan_s = math.tan(slope_rad)
    quat = _quat_from_normal(nx, ny, nz)

    hz = 0.5 * self.thickness
    cx, cy = 0.5 * self.size[0], 0.5 * self.size[1]
    uid = uuid.uuid4().hex[:8]
    mode = self.mode if self.mode in ("hsh", "shs") else "hsh"

    tag = f"stepstiff_{mode}_x1_{self.x1:.3f}_x2_{self.x2:.3f}_{uid}"
    mat = spec.add_material(name=f"mat_{tag}")
    mat.rgba = SOFT_LIGHT_BROWN_RGBA

    # Single seamless full-patch collision slab (no internal box seams at x1 / x2).
    col_box = body.add_geom(
      name=f"{tag}_col",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(cx, cy, hz),
      pos=(cx - hz * nx, cy - hz * ny, -hz * nz),
      quat=quat,
      material=mat.name,
      rgba=SOFT_LIGHT_BROWN_RGBA,
      contype=1,
      conaffinity=1,
    )
    geoms: list[TerrainGeometry] = [
      TerrainGeometry(geom=col_box, color=SOFT_LIGHT_BROWN_RGBA),  # type: ignore[arg-type]
    ]

    segments = [
      (-cx, self.x1, HARD_DARK_BROWN_RGBA if mode == "hsh" else SOFT_LIGHT_BROWN_RGBA),
      (self.x1, self.x2, SOFT_LIGHT_BROWN_RGBA if mode == "hsh" else HARD_DARK_BROWN_RGBA),
      (self.x2, cx, HARD_DARK_BROWN_RGBA if mode == "hsh" else SOFT_LIGHT_BROWN_RGBA),
    ]
    vis_eps = 0.0005
    for z_idx, (a, b, rgba) in enumerate(segments):
      if rgba != HARD_DARK_BROWN_RGBA:
        continue
      dx_mid = 0.5 * (a + b)
      seg_len = (b - a) / max(math.cos(slope_rad), 0.5)
      z_mid = dx_mid * tan_s
      vis_box = body.add_geom(
        name=f"{tag}_vis_{z_idx}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.5 * seg_len, cy, 0.001),
        pos=(cx + dx_mid + vis_eps * nx, cy + vis_eps * ny, z_mid + vis_eps * nz),
        quat=quat,
        rgba=rgba,
        contype=0,
        conaffinity=0,
      )
      geoms.append(TerrainGeometry(geom=vis_box, color=rgba))  # type: ignore[arg-type]

    origin = np.array([cx, cy, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geoms)


SLOPE_SOFT_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(20.0, 20.0),
  border_width=0.0,
  num_rows=8,
  num_cols=8,
  curriculum=True,
  difficulty_range=(0.0, 1.0),
  color_scheme="height",
  sub_terrains={
    "flat_mat": BoxSlopedTerrainCfg(
      proportion=0.25,
      size=(20.0, 20.0),
      slope_deg_range=(0.0, 0.0),
      azimuth_deg=0.0,
    ),
    "slope_px": BoxSlopedTerrainCfg(
      proportion=0.125,
      size=(20.0, 20.0),
      slope_deg_range=(2.0, 20.0),
      azimuth_deg=0.0,
    ),
    "slope_nx": BoxSlopedTerrainCfg(
      proportion=0.125,
      size=(20.0, 20.0),
      slope_deg_range=(2.0, 20.0),
      azimuth_deg=180.0,
    ),
    "slope_py": BoxSlopedTerrainCfg(
      proportion=0.125,
      size=(20.0, 20.0),
      slope_deg_range=(2.0, 20.0),
      azimuth_deg=90.0,
    ),
    "slope_ny": BoxSlopedTerrainCfg(
      proportion=0.125,
      size=(20.0, 20.0),
      slope_deg_range=(2.0, 20.0),
      azimuth_deg=270.0,
    ),
    "slope_diag1": BoxSlopedTerrainCfg(
      proportion=0.125,
      size=(20.0, 20.0),
      slope_deg_range=(2.0, 20.0),
      azimuth_deg=45.0,
    ),
    "slope_diag2": BoxSlopedTerrainCfg(
      proportion=0.125,
      size=(20.0, 20.0),
      slope_deg_range=(2.0, 20.0),
      azimuth_deg=135.0,
    ),
  },
  add_lights=True,
)


HETEROGENEOUS_SLOPE_SOFT_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(20.0, 20.0),
  border_width=0.0,
  num_rows=8,
  num_cols=12,
  curriculum=True,
  difficulty_range=(0.0, 1.0),
  color_scheme="height",
  sub_terrains={
    "flat_mat": BoxSlopedTerrainCfg(
      proportion=1.0 / 12.0,
      size=(20.0, 20.0),
      slope_deg_range=(0.0, 0.0),
      azimuth_deg=0.0,
    ),
    "slope_px": BoxSlopedTerrainCfg(
      proportion=1.0 / 12.0,
      size=(20.0, 20.0),
      slope_deg_range=(2.0, 20.0),
      azimuth_deg=0.0,
    ),
    "slope_nx": BoxSlopedTerrainCfg(
      proportion=1.0 / 12.0,
      size=(20.0, 20.0),
      slope_deg_range=(2.0, 20.0),
      azimuth_deg=180.0,
    ),
    "slope_py": BoxSlopedTerrainCfg(
      proportion=1.0 / 12.0,
      size=(20.0, 20.0),
      slope_deg_range=(2.0, 20.0),
      azimuth_deg=90.0,
    ),
    "slope_ny": BoxSlopedTerrainCfg(
      proportion=1.0 / 12.0,
      size=(20.0, 20.0),
      slope_deg_range=(2.0, 20.0),
      azimuth_deg=270.0,
    ),
    # 3 longitudinal + 1 lateral undulating columns (33.3% total, 3x more
    # longitudinal 20-deg wave exposure so Undulating 20° Soft converges fast).
    "undulating_px": HfUndulatingSinusoidalTerrainCfg(
      proportion=3.0 / 12.0,
      size=(20.0, 20.0),
      slope_deg_range=(2.0, 20.0),
      wavelength_m=4.0,
      azimuth_deg=0.0,
    ),
    "undulating_py": HfUndulatingSinusoidalTerrainCfg(
      proportion=1.0 / 12.0,
      size=(20.0, 20.0),
      slope_deg_range=(2.0, 20.0),
      wavelength_m=4.0,
      azimuth_deg=90.0,
    ),
    "split_stiffness": SplitStiffnessTerrainCfg(
      proportion=1.0 / 12.0,
      size=(20.0, 20.0),
      slope_deg_range=(0.0, 15.0),
    ),
    "step_change_hsh": StepChangeStiffnessTerrainCfg(
      proportion=1.0 / 12.0,
      size=(20.0, 20.0),
      slope_deg_range=(0.0, 15.0),
      mode="hsh",
      x1=0.60,
      x2=2.10,
    ),
    "step_change_shs": StepChangeStiffnessTerrainCfg(
      proportion=1.0 / 12.0,
      size=(20.0, 20.0),
      slope_deg_range=(0.0, 15.0),
      mode="shs",
      x1=0.60,
      x2=2.10,
    ),
  },
  add_lights=True,
)


HETEROGENEOUS_EVAL_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(20.0, 20.0),
  border_width=0.0,
  num_rows=1,
  num_cols=4,
  curriculum=True,
  difficulty_range=(1.0, 1.0),
  color_scheme="height",
  sub_terrains={
    "undulating_20deg": HfUndulatingSinusoidalTerrainCfg(
      proportion=0.25,
      size=(20.0, 20.0),
      slope_deg_range=(20.0, 20.0),
      wavelength_m=4.0,
      azimuth_deg=0.0,
    ),
    "split_stiffness_flat": SplitStiffnessTerrainCfg(
      proportion=0.25,
      size=(20.0, 20.0),
      slope_deg_range=(0.0, 0.0),
    ),
    "step_change_hsh": StepChangeStiffnessTerrainCfg(
      proportion=0.25,
      size=(20.0, 20.0),
      slope_deg_range=(0.0, 0.0),
      mode="hsh",
      x1=0.60,
      x2=2.10,
    ),
    "step_change_shs": StepChangeStiffnessTerrainCfg(
      proportion=0.25,
      size=(20.0, 20.0),
      slope_deg_range=(0.0, 0.0),
      mode="shs",
      x1=0.60,
      x2=2.10,
    ),
  },
  add_lights=True,
)
