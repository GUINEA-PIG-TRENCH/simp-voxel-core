import numpy as np

from simp_voxel_core import (
    Domain,
    Hex8Assembler,
    Material,
    hex8_element_stiffness,
    make_cantilever_bcs,
)


def test_hex8_symmetry_and_six_mode_nullspace():
    """Hex8 K0 must be symmetric PSD with exactly 6 zero eigenvalues (rigid body modes)."""
    k0 = hex8_element_stiffness(nu=0.3, hx=1.5, hy=0.8, hz=1.2, youngs_modulus=2.1e11)
    assert k0.shape == (24, 24)
    np.testing.assert_allclose(k0, k0.T, atol=1e-4)  # scaled by E=2.1e11

    k0_unit = hex8_element_stiffness(nu=0.3, hx=1.5, hy=0.8, hz=1.2, youngs_modulus=1.0)
    np.testing.assert_allclose(k0_unit, k0_unit.T, atol=1e-12)
    eigs = np.sort(np.linalg.eigvalsh(k0_unit))
    np.testing.assert_allclose(eigs[:6], 0.0, atol=1e-10)
    assert np.all(eigs[6:] > 1e-3)


def test_anisotropic_hex8_patch_uniaxial_and_shear():
    """Anisotropic brick (hx, hy, hz) must satisfy exact uniaxial tension and pure shear patch tests."""
    hx, hy, hz = 2.0, 0.5, 1.5
    E, nu = 100.0, 0.25
    k0 = hex8_element_stiffness(nu=nu, hx=hx, hy=hy, hz=hz, youngs_modulus=E)
    coords = np.array(
        [
            [0, 0, 0], [hx, 0, 0], [hx, hy, 0], [0, hy, 0],
            [0, 0, hz], [hx, 0, hz], [hx, hy, hz], [0, hy, hz],
        ],
        dtype=np.float64,
    )

    # Uniaxial tension sigma_xx = 1 -> eps_xx = 1/E, eps_yy = eps_zz = -nu/E
    u = np.zeros(24)
    for i, (x, y, z) in enumerate(coords):
        u[3 * i] = x / E
        u[3 * i + 1] = -nu * y / E
        u[3 * i + 2] = -nu * z / E
    f_int = k0 @ u
    f_exp = np.zeros(24)
    for i, (x, _, _) in enumerate(coords):
        f_exp[3 * i] = (0.25 * hy * hz) if x > 0 else (-0.25 * hy * hz)
    np.testing.assert_allclose(f_int, f_exp, atol=1e-12)

    # Pure shear tau_xy = 1 -> gamma_xy = 2*(1+nu)/E
    gamma = 2.0 * (1.0 + nu) / E
    u_sh = np.zeros(24)
    for i, (_, y, _) in enumerate(coords):
        u_sh[3 * i] = gamma * y
    f_sh = k0 @ u_sh
    f_sh_exp = np.zeros(24)
    for i, (x, y, _) in enumerate(coords):
        f_sh_exp[3 * i] = (0.25 * hx * hz) if y > 0 else (-0.25 * hx * hz)
        f_sh_exp[3 * i + 1] = (0.25 * hy * hz) if x > 0 else (-0.25 * hy * hz)
    np.testing.assert_allclose(f_sh, f_sh_exp, atol=1e-12)


def test_precomputed_csc_assembly_matches_naive():
    """In-place CSC scatter assembly on free DOFs must match naive full assembly to machine precision."""
    domain = Domain(nx=4, ny=3, nz=2, hx=1.2, hy=0.9, hz=1.0)
    mat = Material(youngs_modulus=200.0, poissons_ratio=0.3)
    bcs = make_cantilever_bcs(domain)
    asm = Hex8Assembler(domain, mat, bcs.fixed_dofs)

    rng = np.random.default_rng(123)
    moduli = rng.uniform(1e-3, 200.0, size=domain.num_elements)
    K_free = asm.assemble_free(moduli).toarray()
    K_full = asm.assemble_full(moduli).toarray()
    K_ref = K_full[np.ix_(asm.free_dofs, asm.free_dofs)]
    np.testing.assert_allclose(K_free, K_ref, atol=1e-11)


def test_cantilever_mesh_refinement_converges_to_timoshenko():
    """Solid cantilever tip deflection must converge monotonically toward Timoshenko theory under refinement."""
    ratios = []
    for scale in (1, 2, 3):
        L, b, h = 10 * scale, 1 * scale, 1 * scale
        domain = Domain(nx=L, ny=b, nz=h, hx=1.0, hy=1.0, hz=1.0)
        mat = Material(youngs_modulus=1.0, poissons_ratio=0.3)
        bcs = make_cantilever_bcs(domain, total_force=-1.0, distributed_tip=True)
        asm = Hex8Assembler(domain, mat, bcs.fixed_dofs)
        K_free = asm.assemble_free(np.ones(domain.num_elements))
        u, res, eerr = asm.solve(K_free, bcs.load_cases[0].forces, backend="direct")
        assert res < 1e-10
        assert eerr < 1e-10

        right_z = [
            u[3 * domain.node_index(L, iy, iz) + 2]
            for iz in range(h + 1)
            for iy in range(b + 1)
        ]
        w_fea = float(np.mean(right_z))
        I = b * (h**3) / 12.0
        G = 1.0 / (2.0 * (1.0 + 0.3))
        w_timo = -(L**3) / (3.0 * I) - L / ((5.0 / 6.0) * G * b * h)
        ratios.append(w_fea / w_timo)

    assert ratios[0] < ratios[1] < ratios[2]
    assert ratios[2] > 0.92
