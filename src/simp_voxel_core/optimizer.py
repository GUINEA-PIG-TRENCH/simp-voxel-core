from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Optional

import numpy as np

from .bcs import BoundaryConditions
from .config import Domain, Material, SolverConfig
from .fem import Hex8Assembler
from .filters import SpatialFilter
from .postprocess import PhysicalFields, build_legacy_manifest_json, compute_physical_fields
from .proof import IterationProofEntry, OptimizationProofRecord, ProofRecorder, digest_array


@dataclass
class OptimizationResult:
    x_design: np.ndarray  # (nele,)
    x_phys: np.ndarray  # (nele,)
    displacements: list[np.ndarray]  # list of (num_dofs,) solved on final x_phys
    compliance_history: list[float]
    volume_history: list[float]
    change_history: list[float]
    residual_history: list[float]
    energy_error_history: list[float]
    converged: bool
    iterations: int
    final_grayness_mnd_pct: float
    fields: PhysicalFields
    proof: Optional[OptimizationProofRecord]
    domain: Domain
    material: Material
    config: SolverConfig

    def to_legacy_manifest(self, load_case_name: str = "custom") -> dict:
        metadata = {
            "grid_dimensions": [self.domain.nx, self.domain.ny, self.domain.nz],
            "voxel_size_m": [self.domain.hx, self.domain.hy, self.domain.hz],
            "load_case": load_case_name,
            "volume_fraction": self.config.volfrac,
            "penalty": self.config.penal,
            "filter_radius": self.config.rmin,
            "filter_mode": self.config.filter_mode,
            "use_heaviside": self.config.use_heaviside,
        }
        return build_legacy_manifest_json(
            self.fields, self.domain, metadata=metadata, solid_threshold=self.config.solid_threshold
        )


class SimpOptimizer:
    """3D SIMP topology optimizer with exact adjoint filtering, passive masks, multi-load, and proofs."""

    def __init__(
        self,
        domain: Domain,
        material: Material,
        bcs: BoundaryConditions,
        config: SolverConfig,
        proof_sink: Optional[Callable[[IterationProofEntry], None]] = None,
    ) -> None:
        self.domain = domain
        self.material = material
        self.bcs = bcs
        self.config = config
        self.proof_sink = proof_sink

        self.passive_solid, self.passive_void = bcs.validate(domain)
        self.active_mask = ~(self.passive_solid | self.passive_void)

        nele = domain.num_elements
        solid_frac = float(np.sum(self.passive_solid)) / nele
        void_frac = float(np.sum(self.passive_void)) / nele
        if config.volfrac < solid_frac - 1.0e-12:
            raise ValueError(
                f"Infeasible volfrac={config.volfrac}: passive_solid already occupies {solid_frac:.4f}."
            )
        if config.volfrac > 1.0 - void_frac + 1.0e-12:
            raise ValueError(
                f"Infeasible volfrac={config.volfrac}: passive_void leaves max {1.0 - void_frac:.4f}."
            )

        self.assembler = Hex8Assembler(domain, material, bcs.fixed_dofs)
        self.spatial_filter = SpatialFilter(
            domain,
            rmin=config.rmin,
            mode=config.filter_mode,
            use_heaviside=config.use_heaviside,
            eta=config.eta,
        )

    def _apply_passive_masks(self, arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        out[self.passive_solid] = 1.0
        out[self.passive_void] = self.config.x_min
        return out

    def _solve_state(
        self,
        x_phys: np.ndarray,
        u_prev_list: Optional[list[Optional[np.ndarray]]] = None,
    ) -> tuple[np.ndarray, list[np.ndarray], float, float]:
        e0 = self.material.youngs_modulus
        emin = self.material.e_min
        p = self.config.penal
        elem_moduli = emin + (x_phys ** p) * (e0 - emin)
        K_free = self.assembler.assemble_free(elem_moduli)

        displacements: list[np.ndarray] = []
        max_res = 0.0
        max_eerr = 0.0
        for idx, lc in enumerate(self.bcs.load_cases):
            x0 = None if (u_prev_list is None or not self.config.warm_start) else u_prev_list[idx]
            u, res, eerr = self.assembler.solve(
                K_free,
                lc.forces,
                backend=self.config.linear_solver,
                x0_full=x0,
                rtol=self.config.cg_rtol,
                maxiter=self.config.cg_maxiter,
                cg_fallback_direct=self.config.cg_fallback_direct,
            )
            displacements.append(u)
            max_res = max(max_res, res)
            max_eerr = max(max_eerr, eerr)
        return elem_moduli, displacements, max_res, max_eerr

    def evaluate_objective_and_gradient(
        self,
        x_design: np.ndarray,
        beta: float = 1.0,
        u_prev_list: Optional[list[Optional[np.ndarray]]] = None,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], float, float]:
        """Evaluate weighted compliance c(x) and exact adjoint dc/dx.

        Returns (total_c, dc_dx, x_tilde, x_phys, displacements, max_res, max_eerr).
        """
        x_clamped = self._apply_passive_masks(np.clip(x_design, self.config.x_min, 1.0))
        x_tilde, x_phys = self.spatial_filter.forward(x_clamped, beta=beta)
        x_phys = self._apply_passive_masks(x_phys)

        elem_moduli, displacements, max_res, max_eerr = self._solve_state(x_phys, u_prev_list)

        e0 = self.material.youngs_modulus
        emin = self.material.e_min
        p = self.config.penal

        total_c = 0.0
        dc_dxphys = np.zeros(self.domain.num_elements, dtype=np.float64)
        for lc, u in zip(self.bcs.load_cases, displacements):
            ce_unit = self.assembler.element_strain_energies(u)
            total_c += lc.weight * float(np.sum(elem_moduli * ce_unit))
            dc_dxphys += lc.weight * (-p * (x_phys ** (p - 1.0)) * (e0 - emin) * ce_unit)

        dc_dxphys[self.passive_solid | self.passive_void] = 0.0
        dc_dx = self.spatial_filter.chain_rule(
            dc_dxphys, x=x_clamped, x_tilde=x_tilde, beta=beta, is_volume=False
        )
        dc_dx[self.passive_solid | self.passive_void] = 0.0

        return total_c, dc_dx, x_tilde, x_phys, displacements, max_res, max_eerr

    def _oc_update(
        self,
        x: np.ndarray,
        x_tilde: np.ndarray,
        dc_dx: np.ndarray,
        beta: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Passive-mask-aware Optimality Criteria update with volume constraint on physical density."""
        dv_dxphys = np.ones(self.domain.num_elements, dtype=np.float64) / self.domain.num_elements
        dv_dxphys[self.passive_solid | self.passive_void] = 0.0
        dv_dx = self.spatial_filter.chain_rule(
            dv_dxphys, x=x, x_tilde=x_tilde, beta=beta, is_volume=True
        )
        dv_safe = np.maximum(dv_dx, 1.0e-12)

        l1, l2 = 0.0, 1.0e12
        move = self.config.move_limit
        eta = self.config.oc_damping
        x_min = self.config.x_min
        target_vf = self.config.volfrac

        x_new = x.copy()
        x_phys_new = x.copy()

        for _ in range(80):
            if (l2 - l1) / (l1 + l2 + 1.0e-15) < 1.0e-6:
                break
            l_mid = 0.5 * (l1 + l2)
            ratio = np.maximum(0.0, -dc_dx / (dv_safe * l_mid))
            cand = np.maximum(
                x_min,
                np.maximum(
                    x - move,
                    np.minimum(1.0, np.minimum(x + move, x * (ratio ** eta))),
                ),
            )
            x_new = self._apply_passive_masks(cand)
            _, x_phys_cand = self.spatial_filter.forward(x_new, beta=beta)
            x_phys_new = self._apply_passive_masks(x_phys_cand)
            if float(np.mean(x_phys_new)) > target_vf:
                l1 = l_mid
            else:
                l2 = l_mid

        return x_new, x_phys_new

    def run(self) -> OptimizationResult:
        nele = self.domain.num_elements
        x = np.full(nele, self.config.volfrac, dtype=np.float64)
        if np.any(self.passive_solid | self.passive_void) and np.any(self.active_mask):
            solid_cnt = float(np.sum(self.passive_solid))
            void_cnt = float(np.sum(self.passive_void))
            active_cnt = float(np.sum(self.active_mask))
            x_active_init = (
                self.config.volfrac * nele - solid_cnt - void_cnt * self.config.x_min
            ) / active_cnt
            x[self.active_mask] = np.clip(x_active_init, self.config.x_min, 1.0)
        x = self._apply_passive_masks(x)

        beta = self.config.beta_init if self.config.use_heaviside else 1.0

        recorder: Optional[ProofRecorder] = None
        if self.config.record_proof:
            input_payload = {
                "domain": asdict(self.domain),
                "material": asdict(self.material),
                "config": asdict(self.config),
                "fixed_dofs_digest": digest_array(self.bcs.fixed_dofs, decimals=0),
                "load_cases": [
                    {
                        "name": lc.name,
                        "weight": lc.weight,
                        "forces_digest": digest_array(lc.forces, decimals=8),
                    }
                    for lc in self.bcs.load_cases
                ],
                "passive_solid_digest": digest_array(self.passive_solid.astype(np.float64), decimals=0),
                "passive_void_digest": digest_array(self.passive_void.astype(np.float64), decimals=0),
            }
            recorder = ProofRecorder(
                input_payload=input_payload,
                float_decimals=self.config.proof_float_decimals,
                sink=self.proof_sink,
            )

        comp_hist: list[float] = []
        vol_hist: list[float] = []
        chg_hist: list[float] = []
        res_hist: list[float] = []
        eerr_hist: list[float] = []
        u_prev_list: list[Optional[np.ndarray]] = [None] * len(self.bcs.load_cases)

        converged = False
        x_phys = x.copy()
        m_nd = 0.0

        for it in range(1, self.config.max_iter + 1):
            c, dc_dx, x_tilde, _, displacements, max_res, max_eerr = self.evaluate_objective_and_gradient(
                x, beta=beta, u_prev_list=u_prev_list
            )
            u_prev_list = [u.copy() for u in displacements]

            x_new, x_phys_new = self._oc_update(x, x_tilde, dc_dx, beta=beta)
            change = float(np.max(np.abs(x_new - x)))
            vf = float(np.mean(x_phys_new))
            m_nd = 400.0 * float(np.mean(x_phys_new * (1.0 - x_phys_new)))

            comp_hist.append(c)
            vol_hist.append(vf)
            chg_hist.append(change)
            res_hist.append(max_res)
            eerr_hist.append(max_eerr)

            if recorder is not None:
                recorder.append(
                    iteration=it,
                    beta=beta,
                    compliance=c,
                    volume_fraction=vf,
                    grayness_mnd_pct=m_nd,
                    max_design_change=change,
                    rel_residual=max_res,
                    energy_balance_err=max_eerr,
                )

            x = x_new
            x_phys = x_phys_new

            if (
                self.config.use_heaviside
                and beta < self.config.beta_max
                and it % self.config.beta_update_interval == 0
            ):
                beta = min(self.config.beta_max, beta * self.config.beta_multiplier)
                continue

            if change < self.config.tol_change and (
                not self.config.use_heaviside or beta >= self.config.beta_max
            ):
                converged = True
                break

        # Final equilibrium re-solve on the returned x_phys so displacements and PhysicalFields
        # strictly satisfy K(x_phys) * u = f.
        _, final_displacements, _, _ = self._solve_state(x_phys, u_prev_list=u_prev_list)

        fields = compute_physical_fields(
            assembler=self.assembler,
            domain=self.domain,
            material=self.material,
            x_phys=x_phys,
            displacements=final_displacements,
            penal=self.config.penal,
            stress_relaxation_q=self.config.stress_relaxation_q,
            solid_threshold=self.config.solid_threshold,
        )
        proof = recorder.finalize(x_phys) if recorder is not None else None

        return OptimizationResult(
            x_design=x,
            x_phys=x_phys,
            displacements=final_displacements,
            compliance_history=comp_hist,
            volume_history=vol_hist,
            change_history=chg_hist,
            residual_history=res_hist,
            energy_error_history=eerr_hist,
            converged=converged,
            iterations=len(comp_hist),
            final_grayness_mnd_pct=m_nd,
            fields=fields,
            proof=proof,
            domain=self.domain,
            material=self.material,
            config=self.config,
        )
