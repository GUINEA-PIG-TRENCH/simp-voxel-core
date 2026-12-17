from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, csr_matrix

from .config import Domain


def build_filter_matrix(domain: Domain, rmin: float) -> tuple[csr_matrix, np.ndarray]:
    """Build sparse conic neighborhood filter H using cKDTree in physical coordinates."""
    nx, ny, nz = domain.nx, domain.ny, domain.nz
    ez, ey, ex = np.meshgrid(
        np.arange(nz, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nx, dtype=np.float64),
        indexing="ij",
    )
    centroids = np.column_stack(
        [
            (ex.ravel() + 0.5) * domain.hx,
            (ey.ravel() + 0.5) * domain.hy,
            (ez.ravel() + 0.5) * domain.hz,
        ]
    )
    tree = cKDTree(centroids)
    dist_mat = tree.sparse_distance_matrix(tree, max_distance=rmin, output_type="coo_matrix")

    # Conic kernel: w_ij = max(0, rmin - d_ij)
    # Include diagonal explicitly since sparse_distance_matrix omits zero-distance pairs in some SciPy versions
    mask = dist_mat.row != dist_mat.col
    rows_off = dist_mat.row[mask]
    cols_off = dist_mat.col[mask]
    vals_off = rmin - dist_mat.data[mask]
    pos = vals_off > 0.0
    rows_off = rows_off[pos]
    cols_off = cols_off[pos]
    vals_off = vals_off[pos]

    nele = domain.num_elements
    diag_idx = np.arange(nele, dtype=np.int32)
    rows = np.concatenate([diag_idx, rows_off])
    cols = np.concatenate([diag_idx, cols_off])
    vals = np.concatenate([np.full(nele, rmin, dtype=np.float64), vals_off])

    H = coo_matrix((vals, (rows, cols)), shape=(nele, nele)).tocsr()
    h_sum = np.asarray(H.sum(axis=1)).ravel()
    return H, h_sum


class SpatialFilter:
    """Density filter + optional Heaviside projection, or selectable Sigmund sensitivity filter."""

    def __init__(
        self,
        domain: Domain,
        rmin: float,
        mode: str = "density",
        use_heaviside: bool = False,
        eta: float = 0.5,
    ) -> None:
        self.mode = mode
        self.use_heaviside = use_heaviside
        self.eta = eta
        self.H, self.h_sum = build_filter_matrix(domain, rmin)
        self.HT = self.H.T.tocsr()

    def filter_density(self, x: np.ndarray) -> np.ndarray:
        """Apply linear density filter: x_tilde = (H @ x) / h_sum."""
        return np.asarray(self.H @ x, dtype=np.float64) / self.h_sum

    def project_heaviside(self, x_tilde: np.ndarray, beta: float) -> np.ndarray:
        """Smooth Heaviside projection mapping x_tilde -> x_bar in [0, 1]."""
        num = np.tanh(beta * self.eta) + np.tanh(beta * (x_tilde - self.eta))
        den = np.tanh(beta * self.eta) + np.tanh(beta * (1.0 - self.eta))
        return num / den

    def heaviside_derivative(self, x_tilde: np.ndarray, beta: float) -> np.ndarray:
        """Exact derivative d(x_bar) / d(x_tilde)."""
        den = np.tanh(beta * self.eta) + np.tanh(beta * (1.0 - self.eta))
        sech2 = 1.0 / (np.cosh(beta * (x_tilde - self.eta)) ** 2)
        return (beta * sech2) / den

    def forward(self, x: np.ndarray, beta: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Map design variables x -> (x_tilde, x_phys)."""
        if self.mode == "sensitivity":
            return x.copy(), x.copy()
        x_tilde = self.filter_density(x)
        if self.use_heaviside:
            x_phys = self.project_heaviside(x_tilde, beta)
        else:
            x_phys = x_tilde
        return x_tilde, x_phys

    def chain_rule(
        self,
        df_dxphys: np.ndarray,
        x: np.ndarray,
        x_tilde: np.ndarray,
        beta: float = 1.0,
        is_volume: bool = False,
    ) -> np.ndarray:
        """Compute exact adjoint gradient df/dx (density mode) or Sigmund filtered sensitivity."""
        if self.mode == "sensitivity":
            if is_volume:
                return df_dxphys.copy()
            return np.asarray(self.H @ (x * df_dxphys), dtype=np.float64) / (
                self.h_sum * np.maximum(1.0e-3, x)
            )

        df_dxtilde = df_dxphys
        if self.use_heaviside:
            df_dxtilde = df_dxphys * self.heaviside_derivative(x_tilde, beta)
        # Exact adjoint of (H @ x) / h_sum is H^T @ (g / h_sum)
        return np.asarray(self.HT @ (df_dxtilde / self.h_sum), dtype=np.float64)
