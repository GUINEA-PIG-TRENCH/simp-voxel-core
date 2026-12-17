from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .config import Domain


@dataclass(frozen=True)
class LoadCase:
    """Single structural load case with nodal force vector (Newtons) and weight."""

    name: str
    forces: np.ndarray  # shape (num_dofs,)
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.weight <= 0.0:
            raise ValueError("LoadCase weight must be > 0.")
        if self.forces.ndim != 1:
            raise ValueError("LoadCase forces must be a 1D array of length num_dofs.")


@dataclass(frozen=True)
class BoundaryConditions:
    """Supports, multi-load cases, and optional passive solid/void element masks."""

    fixed_dofs: np.ndarray  # 1D int array of constrained DOF indices
    load_cases: tuple[LoadCase, ...]
    passive_solid: Optional[np.ndarray] = None  # bool mask shape (nele,) or (nz, ny, nx)
    passive_void: Optional[np.ndarray] = None  # bool mask shape (nele,) or (nz, ny, nx)

    def validate(self, domain: Domain) -> tuple[np.ndarray, np.ndarray]:
        if len(self.load_cases) == 0:
            raise ValueError("At least one LoadCase is required.")
        for lc in self.load_cases:
            if lc.forces.shape != (domain.num_dofs,):
                raise ValueError(
                    f"LoadCase '{lc.name}' forces length {lc.forces.shape} != ({domain.num_dofs},)."
                )
        if self.fixed_dofs.size == 0:
            raise ValueError("fixed_dofs cannot be empty (singular system).")
        if np.any(self.fixed_dofs < 0) or np.any(self.fixed_dofs >= domain.num_dofs):
            raise ValueError("fixed_dofs contains out-of-range DOF indices.")

        solid = (
            np.zeros(domain.num_elements, dtype=bool)
            if self.passive_solid is None
            else np.asarray(self.passive_solid, dtype=bool).reshape(domain.num_elements)
        )
        void = (
            np.zeros(domain.num_elements, dtype=bool)
            if self.passive_void is None
            else np.asarray(self.passive_void, dtype=bool).reshape(domain.num_elements)
        )
        if np.any(solid & void):
            raise ValueError("passive_solid and passive_void masks overlap.")
        return solid, void


def make_cantilever_bcs(
    domain: Domain,
    total_force: float = -1.0,
    distributed_tip: bool = False,
    passive_solid: Optional[np.ndarray] = None,
    passive_void: Optional[np.ndarray] = None,
) -> BoundaryConditions:
    """Classic 3D cantilever: fixed on x=0 face, downward (-Z) load on x=nx face."""
    fixed: list[int] = []
    for iz in range(domain.nz + 1):
        for iy in range(domain.ny + 1):
            node = domain.node_index(0, iy, iz)
            fixed.extend((3 * node, 3 * node + 1, 3 * node + 2))

    f = np.zeros(domain.num_dofs, dtype=np.float64)
    if distributed_tip:
        nodes_w: list[tuple[int, float]] = []
        for iz in range(domain.nz + 1):
            for iy in range(domain.ny + 1):
                wy = 0.5 if iy in (0, domain.ny) else 1.0
                wz = 0.5 if iz in (0, domain.nz) else 1.0
                nodes_w.append((domain.node_index(domain.nx, iy, iz), wy * wz))
        w_sum = sum(w for _, w in nodes_w)
        for node, w in nodes_w:
            f[3 * node + 2] = total_force * (w / w_sum)
    else:
        load_node = domain.node_index(domain.nx, domain.ny // 2, 0)
        f[3 * load_node + 2] = total_force

    return BoundaryConditions(
        fixed_dofs=np.unique(np.asarray(fixed, dtype=np.int64)),
        load_cases=(LoadCase(name="cantilever_tip", forces=f, weight=1.0),),
        passive_solid=passive_solid,
        passive_void=passive_void,
    )


def make_bridge_bcs(
    domain: Domain,
    total_force: float = -1.0,
    passive_solid: Optional[np.ndarray] = None,
    passive_void: Optional[np.ndarray] = None,
) -> BoundaryConditions:
    """3D bridge/arch: fixed at bottom four corners, downward (-Z) deck load along top-middle."""
    corners = [
        domain.node_index(0, 0, 0),
        domain.node_index(0, domain.ny, 0),
        domain.node_index(domain.nx, 0, 0),
        domain.node_index(domain.nx, domain.ny, 0),
    ]
    fixed: list[int] = []
    for c in corners:
        fixed.extend((3 * c, 3 * c + 1, 3 * c + 2))

    f = np.zeros(domain.num_dofs, dtype=np.float64)
    deck_x = range(1, domain.nx) if domain.nx > 1 else [0]
    per_node = total_force / len(deck_x)
    for ix in deck_x:
        node = domain.node_index(ix, domain.ny // 2, domain.nz)
        f[3 * node + 2] = per_node

    return BoundaryConditions(
        fixed_dofs=np.unique(np.asarray(fixed, dtype=np.int64)),
        load_cases=(LoadCase(name="bridge_deck", forces=f, weight=1.0),),
        passive_solid=passive_solid,
        passive_void=passive_void,
    )
