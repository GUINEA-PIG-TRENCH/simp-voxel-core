import numpy as np

from simp_voxel_core import (
    BoundaryConditions,
    Domain,
    LoadCase,
    Material,
    SimpOptimizer,
    SolverConfig,
    make_cantilever_bcs,
)


def test_direct_vs_cg_jacobi_parity_and_warm_start():
    """CG with Jacobi + warm-start must match direct spsolve compliance and volume fraction."""
    domain = Domain(nx=8, ny=3, nz=3)
    mat = Material(youngs_modulus=1.0, poissons_ratio=0.3)
    bcs = make_cantilever_bcs(domain)

    cfg_dir = SolverConfig(volfrac=0.4, max_iter=10, linear_solver="direct", rmin=1.5)
    cfg_cg = SolverConfig(
        volfrac=0.4, max_iter=10, linear_solver="cg_jacobi", cg_rtol=1e-7, warm_start=True, rmin=1.5
    )

    res_dir = SimpOptimizer(domain, mat, bcs, cfg_dir).run()
    res_cg = SimpOptimizer(domain, mat, bcs, cfg_cg).run()

    np.testing.assert_allclose(res_cg.compliance_history[-1], res_dir.compliance_history[-1], rtol=1e-4)
    assert max(res_cg.residual_history) < 1e-5
    assert abs(res_cg.volume_history[-1] - 0.4) < 1e-3


def test_passive_solid_and_void_masks_enforced():
    """Passive solid elements stay 1.0 and passive void elements stay x_min throughout optimization."""
    domain = Domain(nx=8, ny=4, nz=4)
    mat = Material()
    passive_solid = np.zeros(domain.shape_zyx, dtype=bool)
    passive_void = np.zeros(domain.shape_zyx, dtype=bool)
    passive_solid[:, :, 0] = True     # Fixed root layer forced solid
    passive_void[1:3, 1:3, 3:5] = True  # Interior cutout forced void

    bcs = make_cantilever_bcs(domain, passive_solid=passive_solid, passive_void=passive_void)
    cfg = SolverConfig(volfrac=0.4, max_iter=12, rmin=1.5)
    res = SimpOptimizer(domain, mat, bcs, cfg).run()

    dens = res.fields.density
    assert np.all(dens[passive_solid] == 1.0)
    assert np.allclose(dens[passive_void], cfg.x_min)
    assert abs(float(np.mean(dens)) - 0.4) < 2e-3


def test_multi_load_case_symmetry():
    """Symmetric +Z and -Z tip loads with equal weight must produce Z-symmetric density field."""
    domain = Domain(nx=8, ny=2, nz=4)
    mat = Material()

    fixed = [
        3 * domain.node_index(0, iy, iz) + d
        for iz in range(domain.nz + 1)
        for iy in range(domain.ny + 1)
        for d in range(3)
    ]
    f_down = np.zeros(domain.num_dofs)
    f_up = np.zeros(domain.num_dofs)
    n_mid = domain.node_index(domain.nx, domain.ny // 2, domain.nz // 2)
    f_down[3 * n_mid + 2] = -1.0
    f_up[3 * n_mid + 2] = +1.0

    bcs = BoundaryConditions(
        fixed_dofs=np.unique(np.asarray(fixed, dtype=np.int64)),
        load_cases=(
            LoadCase("down", f_down, weight=1.0),
            LoadCase("up", f_up, weight=1.0),
        ),
    )
    cfg = SolverConfig(volfrac=0.4, max_iter=12, rmin=1.5)
    res = SimpOptimizer(domain, mat, bcs, cfg).run()

    dens = res.fields.density  # (nz, ny, nx)
    np.testing.assert_allclose(dens, dens[::-1, :, :], atol=1e-6)
    assert res.compliance_history[-1] < res.compliance_history[0]


def test_final_displacements_satisfy_equilibrium_on_final_x_phys():
    """Regression: returned displacements must satisfy K(x_phys) u = f even when stopped at max_iter."""
    domain = Domain(nx=6, ny=3, nz=3)
    mat = Material(youngs_modulus=50.0, poissons_ratio=0.3)
    bcs = make_cantilever_bcs(domain, total_force=-10.0)
    cfg = SolverConfig(volfrac=0.4, max_iter=3, rmin=1.5, linear_solver="direct")
    opt = SimpOptimizer(domain, mat, bcs, cfg)
    res = opt.run()

    moduli = mat.e_min + (res.x_phys ** cfg.penal) * (mat.youngs_modulus - mat.e_min)
    K_free = opt.assembler.assemble_free(moduli)
    u_free = res.displacements[0][opt.assembler.free_dofs]
    f_free = bcs.load_cases[0].forces[opt.assembler.free_dofs]
    rel_res = float(np.linalg.norm(K_free @ u_free - f_free) / np.linalg.norm(f_free))
    assert rel_res < 1e-10


def test_cg_fallback_direct_flag_controls_nonconvergence():
    """Regression: cg_fallback_direct=False must raise RuntimeError instead of silently calling spsolve."""
    import pytest

    domain = Domain(nx=8, ny=3, nz=3)
    mat = Material()
    bcs = make_cantilever_bcs(domain)

    cfg_strict = SolverConfig(
        volfrac=0.4, max_iter=2, linear_solver="cg_jacobi", cg_maxiter=1, cg_fallback_direct=False
    )
    with pytest.raises(RuntimeError, match="cg_jacobi failed to converge"):
        SimpOptimizer(domain, mat, bcs, cfg_strict).run()

    cfg_warn = SolverConfig(
        volfrac=0.4, max_iter=1, linear_solver="cg_jacobi", cg_maxiter=1, cg_fallback_direct=True
    )
    with pytest.warns(RuntimeWarning, match="falling back to direct spsolve"):
        SimpOptimizer(domain, mat, bcs, cfg_warn).run()
