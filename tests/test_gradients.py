import numpy as np
import pytest

from simp_voxel_core import (
    Domain,
    Material,
    SimpOptimizer,
    SolverConfig,
    make_cantilever_bcs,
)


@pytest.mark.parametrize(
    "rmin,use_heaviside,beta",
    [
        (0.5, False, 1.0),   # Unfiltered (rmin < voxel size -> H = identity)
        (1.6, False, 1.0),   # Density filter only
        (1.6, True, 4.0),    # Density filter + Heaviside projection
    ],
)
def test_adjoint_gradient_matches_central_finite_difference(rmin, use_heaviside, beta):
    """Verify exact analytical dc/dx against central finite differences (< 1e-6 relative error)."""
    domain = Domain(nx=4, ny=3, nz=3, hx=1.0, hy=1.0, hz=1.0)
    mat = Material(youngs_modulus=10.0, poissons_ratio=0.3)
    bcs = make_cantilever_bcs(domain, total_force=-1.0)
    cfg = SolverConfig(
        volfrac=0.5,
        penal=3.0,
        rmin=rmin,
        filter_mode="density",
        use_heaviside=use_heaviside,
        beta_init=beta,
        beta_max=beta,
        linear_solver="direct",
    )
    opt = SimpOptimizer(domain, mat, bcs, cfg)

    rng = np.random.default_rng(7)
    x = rng.uniform(0.2, 0.8, size=domain.num_elements)
    _, dc_ana, _, _, _, _, _ = opt.evaluate_objective_and_gradient(x, beta=beta)

    eps = 1.0e-6
    sample_indices = [0, 5, 13, 22, 31, domain.num_elements - 1]
    for idx in sample_indices:
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[idx] += eps
        x_minus[idx] -= eps
        c_plus, _, _, _, _, _, _ = opt.evaluate_objective_and_gradient(x_plus, beta=beta)
        c_minus, _, _, _, _, _, _ = opt.evaluate_objective_and_gradient(x_minus, beta=beta)
        dc_fd = (c_plus - c_minus) / (2.0 * eps)
        rel_err = abs(dc_ana[idx] - dc_fd) / max(abs(dc_fd), 1e-12)
        assert rel_err < 1.0e-6, f"idx={idx}: ana={dc_ana[idx]} vs fd={dc_fd} (rel_err={rel_err})"


def test_boundary_volume_adjoint_not_uniform():
    """On a bounded domain, exact volume adjoint dv = H^T(v / h_sum) differs at corners vs interior."""
    domain = Domain(nx=5, ny=5, nz=5)
    mat = Material()
    bcs = make_cantilever_bcs(domain)
    cfg = SolverConfig(rmin=1.8, filter_mode="density", use_heaviside=False)
    opt = SimpOptimizer(domain, mat, bcs, cfg)

    x = np.full(domain.num_elements, 0.5)
    x_tilde, _ = opt.spatial_filter.forward(x)
    dv = opt.spatial_filter.chain_rule(
        np.ones(domain.num_elements) / domain.num_elements,
        x=x,
        x_tilde=x_tilde,
        is_volume=True,
    )
    # Sum of dv must still equal 1.0 (total volume conservation), while corner != center
    np.testing.assert_allclose(np.sum(dv), 1.0, atol=1e-12)
    corner_idx = domain.element_index(0, 0, 0)
    center_idx = domain.element_index(2, 2, 2)
    assert not np.isclose(dv[corner_idx], dv[center_idx], rtol=1e-3)
