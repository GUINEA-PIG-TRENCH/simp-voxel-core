from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt

from .config import Domain, Material
from .fem import Hex8Assembler, elasticity_matrix, strain_displacement_matrix_at


@dataclass
class PhysicalFields:
    """Physical SI post-processed fields shaped (nz, ny, nx)."""

    density: np.ndarray  # dimensionless [0, 1]
    strain_energy_density: np.ndarray  # J/m^3 = 0.5 * E(x) * (u_e^T K0 u_e) / V_e
    von_mises_stress: np.ndarray  # Pa (q-relaxed and solid-masked)
    von_mises_stress_relaxed: np.ndarray  # Pa (q-relaxed across all elements)


def compute_physical_fields(
    assembler: Hex8Assembler,
    domain: Domain,
    material: Material,
    x_phys: np.ndarray,
    displacements: list[np.ndarray],
    penal: float = 3.0,
    stress_relaxation_q: float = 0.5,
    solid_threshold: float = 0.5,
) -> PhysicalFields:
    """Compute SI strain energy density (J/m^3) and q-relaxed / solid-masked von Mises stress (Pa).

    For multiple load cases, reports the envelope (element-wise max) of strain energy density and stress.
    """
    nele = domain.num_elements
    elem_vol = domain.element_volume
    e_eff = material.e_min + (x_phys ** penal) * (material.youngs_modulus - material.e_min)

    B0 = strain_displacement_matrix_at(0.0, 0.0, 0.0, hx=domain.hx, hy=domain.hy, hz=domain.hz)
    C_unit = elasticity_matrix(1.0, material.poissons_ratio)
    CB0 = C_unit @ B0  # (6, 24)

    # q-relaxed effective modulus prevents void elements from blowing up stress
    e_stress = material.youngs_modulus * (np.clip(x_phys, 0.0, 1.0) ** stress_relaxation_q)

    sed_env = np.zeros(nele, dtype=np.float64)
    vm_relaxed_env = np.zeros(nele, dtype=np.float64)

    for u in displacements:
        ce_unit = assembler.element_strain_energies(u)
        sed = 0.5 * e_eff * ce_unit / elem_vol
        sed_env = np.maximum(sed_env, sed)

        u_e = u[assembler.edof_mat]  # (nele, 24)
        stress_unit = u_e @ CB0.T  # (nele, 6)
        stress = stress_unit * e_stress[:, None]
        sxx, syy, szz, txy, tyz, tzx = stress.T
        vm = np.sqrt(
            0.5
            * (
                (sxx - syy) ** 2
                + (syy - szz) ** 2
                + (szz - sxx) ** 2
                + 6.0 * (txy**2 + tyz**2 + tzx**2)
            )
        )
        vm_relaxed_env = np.maximum(vm_relaxed_env, vm)

    solid_mask = x_phys >= solid_threshold
    vm_masked = np.where(solid_mask, vm_relaxed_env, 0.0)

    shape = domain.shape_zyx
    return PhysicalFields(
        density=x_phys.reshape(shape).copy(),
        strain_energy_density=sed_env.reshape(shape),
        von_mises_stress=vm_masked.reshape(shape),
        von_mises_stress_relaxed=vm_relaxed_env.reshape(shape),
    )


def derive_six_channel_manifest(
    fields: PhysicalFields,
    domain: Domain,
    solid_threshold: float = 0.5,
) -> dict[str, list]:
    """Derive backward-compatible 6-channel [0, 1] visualization manifest from physical SI fields.

    Uses solid-masked physical maxima so void elements never compress solid dynamic range.
    """
    density = fields.density
    solid_mask = density >= solid_threshold

    # 1. density
    density_ch = np.clip(density, 0.0, 1.0)

    # 2. cohesion: normalized solid-masked von Mises stress scaled by density
    max_vm = float(np.max(fields.von_mises_stress)) if np.any(solid_mask) else 0.0
    if max_vm > 0.0:
        cohesion_ch = np.clip((fields.von_mises_stress / max_vm) * density_ch, 0.0, 1.0)
    else:
        cohesion_ch = np.zeros_like(density_ch)

    # 3. permeability: void paths
    permeability_ch = 1.0 - density_ch

    # 4. water: physical Euclidean distance transform to solid boundary
    water_raw = distance_transform_edt(
        (~solid_mask).astype(np.uint8),
        sampling=(domain.hz, domain.hy, domain.hx),
    )
    max_water = float(np.max(water_raw))
    water_ch = water_raw / max_water if max_water > 0.0 else np.zeros_like(water_raw)

    # 5. sediment: overhang risk against -Z gravity
    sediment_ch = np.zeros_like(density_ch)
    if domain.nz > 1:
        sediment_ch[1:, :, :] = np.maximum(0.0, density_ch[1:, :, :] - density_ch[:-1, :, :])
    sediment_ch[0, :, :] = density_ch[0, :, :] * (density_ch[0, :, :] < 0.5)

    # 6. oxidation: normalized physical strain energy density (penalized E(x) * ce / 2V)
    max_sed = float(np.max(fields.strain_energy_density))
    if max_sed > 0.0:
        oxidation_ch = np.clip(fields.strain_energy_density / max_sed, 0.0, 1.0)
    else:
        oxidation_ch = np.zeros_like(density_ch)

    return {
        "density": density_ch.tolist(),
        "cohesion": cohesion_ch.tolist(),
        "permeability": permeability_ch.tolist(),
        "water": water_ch.tolist(),
        "sediment": sediment_ch.tolist(),
        "oxidation": oxidation_ch.tolist(),
    }


def build_legacy_manifest_json(
    fields: PhysicalFields,
    domain: Domain,
    metadata: dict[str, Any],
    solid_threshold: float = 0.5,
) -> dict[str, Any]:
    """Return full JSON dict backward-compatible with trench-builder/simp_voxel_solver.py."""
    return {
        "metadata": metadata,
        "channels": derive_six_channel_manifest(fields, domain, solid_threshold=solid_threshold),
    }
