from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Material:
    """Isotropic linear elastic material in consistent SI units."""

    youngs_modulus: float = 1.0  # E0 (Pa, or dimensionless 1.0)
    poissons_ratio: float = 0.3  # nu in (-1, 0.5)
    e_min_ratio: float = 1.0e-9  # E_min / E0

    def __post_init__(self) -> None:
        if self.youngs_modulus <= 0.0:
            raise ValueError("youngs_modulus must be > 0.")
        if not (-1.0 < self.poissons_ratio < 0.5):
            raise ValueError("poissons_ratio must satisfy -1 < nu < 0.5.")
        if not (0.0 < self.e_min_ratio < 1.0):
            raise ValueError("e_min_ratio must satisfy 0 < e_min_ratio < 1.")

    @property
    def e_min(self) -> float:
        return self.youngs_modulus * self.e_min_ratio


@dataclass(frozen=True)
class Domain:
    """Structured 3D hexahedral voxel domain with physical cell sizes (hx, hy, hz)."""

    nx: int
    ny: int
    nz: int
    hx: float = 1.0
    hy: float = 1.0
    hz: float = 1.0

    def __post_init__(self) -> None:
        if self.nx <= 0 or self.ny <= 0 or self.nz <= 0:
            raise ValueError("Domain dimensions (nx, ny, nz) must be positive integers.")
        if self.hx <= 0.0 or self.hy <= 0.0 or self.hz <= 0.0:
            raise ValueError("Voxel sizes (hx, hy, hz) must be > 0.")

    @property
    def num_elements(self) -> int:
        return self.nx * self.ny * self.nz

    @property
    def num_nodes(self) -> int:
        return (self.nx + 1) * (self.ny + 1) * (self.nz + 1)

    @property
    def num_dofs(self) -> int:
        return self.num_nodes * 3

    @property
    def element_volume(self) -> float:
        return self.hx * self.hy * self.hz

    @property
    def shape_zyx(self) -> tuple[int, int, int]:
        return (self.nz, self.ny, self.nx)

    def node_index(self, ix: int, iy: int, iz: int) -> int:
        return ix * (self.ny + 1) * (self.nz + 1) + iy * (self.nz + 1) + iz

    def element_index(self, ex: int, ey: int, ez: int) -> int:
        return ez * self.ny * self.nx + ey * self.nx + ex


@dataclass(frozen=True)
class SolverConfig:
    """SIMP optimization, filtering, projection, and linear solver configuration."""

    volfrac: float = 0.4
    penal: float = 3.0
    rmin: float = 1.5  # Physical radius (same units as hx, hy, hz)
    filter_mode: Literal["density", "sensitivity"] = "density"
    use_heaviside: bool = False
    beta_init: float = 1.0
    beta_max: float = 16.0
    beta_update_interval: int = 20
    beta_multiplier: float = 2.0
    eta: float = 0.5
    max_iter: int = 50
    tol_change: float = 1.0e-2
    move_limit: float = 0.2
    oc_damping: float = 0.5
    x_min: float = 1.0e-3
    linear_solver: Literal["direct", "cg_jacobi", "amg"] = "direct"
    cg_rtol: float = 1.0e-6
    cg_maxiter: int = 4000
    cg_fallback_direct: bool = True
    warm_start: bool = True
    solid_threshold: float = 0.5
    stress_relaxation_q: float = 0.5
    record_proof: bool = True
    proof_float_decimals: int = 10

    def __post_init__(self) -> None:
        if not (0.0 < self.volfrac <= 1.0):
            raise ValueError("volfrac must be in (0, 1].")
        if self.penal < 1.0:
            raise ValueError("penal must be >= 1.0.")
        if self.rmin <= 0.0:
            raise ValueError("rmin must be > 0.")
        if self.filter_mode not in ("density", "sensitivity"):
            raise ValueError("filter_mode must be 'density' or 'sensitivity'.")
        if self.use_heaviside and self.filter_mode != "density":
            raise ValueError("Heaviside projection requires filter_mode='density'.")
        if self.linear_solver not in ("direct", "cg_jacobi", "amg"):
            raise ValueError("linear_solver must be 'direct', 'cg_jacobi', or 'amg'.")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be > 0.")
