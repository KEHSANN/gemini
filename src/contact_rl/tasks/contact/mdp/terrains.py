"""Sloped and compliant (soft) terrain configurations for Unitree Go2.

Builds a grid of large single-box sloped sub-terrains (``BoxSlopedTerrainCfg``)
with slopes ranging from 0 degrees (flat) up to 20 degrees across multiple
azimuth directions. Colored in a warm natural brown palette (dark chocolate
brown for hard ground, light sandy tan brown for soft compliant ground).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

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
