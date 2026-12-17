from __future__ import annotations

import inspect
import math
import warnings
from typing import Literal, Optional

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, diags
from scipy.sparse.linalg import cg, spsolve

from .config import Domain, Material

_CORNERS = np.array(
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)

_CG_SUPPORTS_RTOL = "rtol" in inspect.signature(cg).parameters


def elasticity_matrix(youngs_modulus: float, poissons_ratio: float) -> np.ndarray:
    """6x6 isotropic 3D elasticity matrix C for [sxx, syy, szz, txy, tyz, tzx]."""
    nu = poissons_ratio
    fact = youngs_modulus / ((1.0 + nu) * (1.0 - 2.0 * nu))
    C = np.zeros((6, 6), dtype=np.float64)
    C[0, 0] = C[1, 1] = C[2, 2] = fact * (1.0 - nu)
    C[0, 1] = C[0, 2] = C[1, 0] = C[1, 2] = C[2, 0] = C[2, 1] = fact * nu
    C[3, 3] = C[4, 4] = C[5, 5] = fact * (0.5 - nu)
    return C


def strain_displacement_matrix_at(
    xi: float,
    eta: float,
    zeta: float,
    hx: float = 1.0,
    hy: float = 1.0,
    hz: float = 1.0,
) -> np.ndarray:
    """6x24 strain-displacement matrix B at natural coordinates (xi, eta, zeta)."""
    inv_j = np.array([2.0 / hx, 2.0 / hy, 2.0 / hz], dtype=np.float64)
    B = np.zeros((6, 24), dtype=np.float64)
    for i in range(8):
        cx, cy, cz = _CORNERS[i]
        dN_dx = 0.125 * cx * (1.0 + cy * eta) * (1.0 + cz * zeta) * inv_j[0]
        dN_dy = 0.125 * cy * (1.0 + cx * xi) * (1.0 + cz * zeta) * inv_j[1]
        dN_dz = 0.125 * cz * (1.0 + cx * xi) * (1.0 + cy * eta) * inv_j[2]
        col = i * 3
        B[0, col] = dN_dx
        B[1, col + 1] = dN_dy
        B[2, col + 2] = dN_dz
        B[3, col] = dN_dy
        B[3, col + 1] = dN_dx
        B[4, col + 1] = dN_dz
        B[4, col + 2] = dN_dy
        B[5, col] = dN_dz
        B[5, col + 2] = dN_dx
    return B


def hex8_element_stiffness(
    nu: float = 0.3,
    hx: float = 1.0,
    hy: float = 1.0,
    hz: float = 1.0,
    youngs_modulus: float = 1.0,
) -> np.ndarray:
    """24x24 Hex8 element stiffness matrix via 2x2x2 Gauss quadrature."""
    C = elasticity_matrix(youngs_modulus, nu)
    gp = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
    det_j = (hx * hy * hz) / 8.0
    k0 = np.zeros((24, 24), dtype=np.float64)
    for xi in gp:
        for eta in gp:
            for zeta in gp:
                B = strain_displacement_matrix_at(xi, eta, zeta, hx=hx, hy=hy, hz=hz)
                k0 += (B.T @ C @ B) * det_j
    return 0.5 * (k0 + k0.T)


class Hex8Assembler:
    """Precomputes Hex8 DOF maps and fixed CSC sparsity scatter for fast in-place assembly."""

    def __init__(self, domain: Domain, material: Material, fixed_dofs: np.ndarray) -> None:
        self.domain = domain
        self.material = material
        self.fixed_dofs = np.unique(np.asarray(fixed_dofs, dtype=np.int64))
        self.free_dofs = np.setdiff1d(
            np.arange(domain.num_dofs, dtype=np.int64), self.fixed_dofs, assume_unique=True
        )
        self.num_free = int(self.free_dofs.size)

        self.k0_unit = hex8_element_stiffness(
            nu=material.poissons_ratio,
            hx=domain.hx,
            hy=domain.hy,
            hz=domain.hz,
            youngs_modulus=1.0,
        )
        self._k0_flat = self.k0_unit.ravel()
        self.edof_mat = self._build_edof_mat()
        self._init_free_csc_pattern()

    def _build_edof_mat(self) -> np.ndarray:
        nx, ny, nz = self.domain.nx, self.domain.ny, self.domain.nz
        ez, ey, ex = np.meshgrid(
            np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij"
        )
        ex = ex.ravel()
        ey = ey.ravel()
        ez = ez.ravel()

        stride_x = (ny + 1) * (nz + 1)
        stride_y = nz + 1
        n0 = ex * stride_x + ey * stride_y + ez
        nodes = np.stack(
            [
                n0,
                n0 + stride_x,
                n0 + stride_x + stride_y,
                n0 + stride_y,
                n0 + 1,
                n0 + stride_x + 1,
                n0 + stride_x + stride_y + 1,
                n0 + stride_y + 1,
            ],
            axis=1,
        )
        edof = np.empty((self.domain.num_elements, 24), dtype=np.int64)
        edof[:, 0::3] = nodes * 3
        edof[:, 1::3] = nodes * 3 + 1
        edof[:, 2::3] = nodes * 3 + 2
        return edof

    def _init_free_csc_pattern(self) -> None:
        dof_to_free = np.full(self.domain.num_dofs, -1, dtype=np.int64)
        dof_to_free[self.free_dofs] = np.arange(self.num_free, dtype=np.int64)

        edof_free = dof_to_free[self.edof_mat]
        rows = np.repeat(edof_free[:, :, None], 24, axis=2)
        cols = np.repeat(edof_free[:, None, :], 24, axis=1)
        valid = (rows >= 0) & (cols >= 0)

        self._valid_el = np.broadcast_to(
            np.arange(self.domain.num_elements, dtype=np.int64)[:, None, None],
            rows.shape,
        )[valid]
        self._valid_k0 = np.broadcast_to(self.k0_unit[None, :, :], rows.shape)[valid]

        r_val = rows[valid]
        c_val = cols[valid]

        keys = c_val * self.num_free + r_val
        order = np.argsort(keys, kind="mergesort")
        keys_sorted = keys[order]

        unique_keys, inv_idx = np.unique(keys_sorted, return_inverse=True)
        scatter_idx = np.empty(keys.size, dtype=np.int64)
        scatter_idx[order] = inv_idx
        self._scatter_idx = scatter_idx
        self._nnz_free = int(unique_keys.size)

        u_cols = (unique_keys // self.num_free).astype(np.int32)
        u_rows = (unique_keys % self.num_free).astype(np.int32)
        indptr = np.zeros(self.num_free + 1, dtype=np.int32)
        np.add.at(indptr, u_cols + 1, 1)
        np.cumsum(indptr, out=indptr)

        self._K_free_template = csc_matrix(
            (np.zeros(self._nnz_free, dtype=np.float64), u_rows, indptr),
            shape=(self.num_free, self.num_free),
        )

    def assemble_free(self, element_moduli: np.ndarray) -> csc_matrix:
        """Assemble K_free in-place using precomputed CSC scatter indices."""
        vals = element_moduli[self._valid_el] * self._valid_k0
        data = np.bincount(self._scatter_idx, weights=vals, minlength=self._nnz_free)
        self._K_free_template.data[:] = data
        return self._K_free_template

    def assemble_full(self, element_moduli: np.ndarray) -> csc_matrix:
        """Assemble full (num_dofs x num_dofs) stiffness matrix."""
        iK = np.repeat(self.edof_mat, 24, axis=1).ravel()
        jK = np.tile(self.edof_mat, (1, 24)).ravel()
        sK = (element_moduli[:, None] * self._k0_flat[None, :]).ravel()
        return coo_matrix(
            (sK, (iK, jK)), shape=(self.domain.num_dofs, self.domain.num_dofs)
        ).tocsc()

    def element_strain_energies(self, u: np.ndarray) -> np.ndarray:
        """Compute u_e^T K0_unit u_e for every element via BLAS dgemm."""
        u_e = u[self.edof_mat]
        return np.sum((u_e @ self.k0_unit) * u_e, axis=1)

    def solve(
        self,
        K_free: csc_matrix,
        f: np.ndarray,
        backend: Literal["direct", "cg_jacobi", "amg"] = "direct",
        x0_full: Optional[np.ndarray] = None,
        rtol: float = 1.0e-6,
        maxiter: int = 4000,
        cg_fallback_direct: bool = True,
    ) -> tuple[np.ndarray, float, float]:
        """Solve K u = f on free DOFs. Returns (u_full, rel_residual, energy_balance_err)."""
        f_free = f[self.free_dofs]
        f_norm = float(np.linalg.norm(f_free))
        u = np.zeros(self.domain.num_dofs, dtype=np.float64)
        if f_norm == 0.0:
            return u, 0.0, 0.0

        x0 = None if x0_full is None else x0_full[self.free_dofs]

        if backend == "direct":
            u_free = spsolve(K_free, f_free)
        elif backend == "cg_jacobi":
            diag = K_free.diagonal().copy()
            diag[diag == 0.0] = 1.0
            M = diags(1.0 / diag, format="csc")
            cg_kwargs = {"M": M, "x0": x0, "maxiter": maxiter}
            if _CG_SUPPORTS_RTOL:
                cg_kwargs["rtol"] = rtol
                cg_kwargs["atol"] = 0.0
            else:
                cg_kwargs["tol"] = rtol
            u_free, info = cg(K_free, f_free, **cg_kwargs)
            if info != 0:
                if cg_fallback_direct:
                    warnings.warn(
                        f"cg_jacobi did not converge (info={info}, maxiter={maxiter}); falling back to direct spsolve.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    u_free = spsolve(K_free, f_free)
                else:
                    raise RuntimeError(
                        f"cg_jacobi failed to converge (info={info}, maxiter={maxiter}, rtol={rtol}) "
                        "and cg_fallback_direct=False."
                    )
        elif backend == "amg":
            try:
                import pyamg  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "AMG backend requires 'pyamg'. Install with: pip install simp-voxel-core[amg]"
                ) from exc
            ml = pyamg.smoothed_aggregation_solver(K_free.tocsr())
            u_free = ml.solve(f_free, x0=x0, tol=rtol, accel="cg", maxiter=maxiter)
        else:
            raise ValueError(f"Unknown linear solver backend: {backend}")

        u[self.free_dofs] = u_free
        Ku = K_free @ u_free
        rel_res = float(np.linalg.norm(Ku - f_free) / f_norm)
        ftu = float(np.dot(f_free, u_free))
        utku = float(np.dot(u_free, Ku))
        energy_err = abs(utku - ftu) / max(abs(ftu), 1.0e-30)
        return u, rel_res, energy_err
