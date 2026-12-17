import numpy as np
import pytest

from simp_voxel_core import (
    Domain,
    Material,
    SimpOptimizer,
    SolverConfig,
    make_cantilever_bcs,
)


def test_void_elements_do_not_pollute_solid_stress_or_oxidation():
    """Negative control: void elements must NOT dominate oxidation or crush solid cohesion."""
    domain = Domain(nx=12, ny=4, nz=4)
    mat = Material(youngs_modulus=2.1e11, poissons_ratio=0.3)
    bcs = make_cantilever_bcs(domain, total_force=-1000.0)
    cfg = SolverConfig(
        volfrac=0.3,
        max_iter=25,
        rmin=1.5,
        filter_mode="density",
        use_heaviside=True,
        beta_init=1.0,
        beta_max=8.0,
        beta_update_interval=8,
    )
    res = SimpOptimizer(domain, mat, bcs, cfg).run()
    manifest = res.to_legacy_manifest("cantilever")
    ch = manifest["channels"]

    dens = res.fields.density
    coh = np.array(ch["cohesion"])
    ox = np.array(ch["oxidation"])
    vm = res.fields.von_mises_stress
    solid_mask = dens >= cfg.solid_threshold
    void_mask = dens < 0.05

    assert np.any(solid_mask)
    assert np.any(void_mask)
    # Exact invariant: peak von Mises stress occurs inside solid domain (zero void-stress compression)
    peak_idx = np.unravel_index(int(np.argmax(vm)), vm.shape)
    assert solid_mask[peak_idx]
    assert coh[peak_idx] == pytest.approx(dens[peak_idx], abs=1e-12)
    assert float(np.max(coh[solid_mask])) >= cfg.solid_threshold
    # Peak solid oxidation must strictly equal 1.0 and void oxidation must remain near zero
    assert float(np.max(ox[solid_mask])) == pytest.approx(1.0, abs=1e-6)
    assert float(np.max(ox[void_mask])) < 0.05
    # Masked physical von Mises stress in void elements must be exactly 0.0 Pa
    assert float(np.max(vm[void_mask])) == 0.0


def test_heaviside_continuation_reduces_grayness():
    """Heaviside projection with beta continuation must produce crisper 0/1 designs than density filter alone."""
    domain = Domain(nx=10, ny=3, nz=3)
    mat = Material()
    bcs = make_cantilever_bcs(domain)

    cfg_lin = SolverConfig(volfrac=0.35, max_iter=24, rmin=1.6, use_heaviside=False)
    cfg_heav = SolverConfig(
        volfrac=0.35,
        max_iter=24,
        rmin=1.6,
        use_heaviside=True,
        beta_init=1.0,
        beta_max=8.0,
        beta_update_interval=8,
    )
    res_lin = SimpOptimizer(domain, mat, bcs, cfg_lin).run()
    res_heav = SimpOptimizer(domain, mat, bcs, cfg_heav).run()

    assert res_heav.final_grayness_mnd_pct < res_lin.final_grayness_mnd_pct


def test_infeasible_passive_mask_raises():
    """Infeasible volfrac vs passive solid/void masks must fail loudly instead of silently stalling."""
    domain = Domain(nx=4, ny=2, nz=2)
    mat = Material()
    passive_solid = np.ones(domain.shape_zyx, dtype=bool)
    bcs = make_cantilever_bcs(domain, passive_solid=passive_solid)
    cfg = SolverConfig(volfrac=0.4)

    with pytest.raises(ValueError, match="Infeasible volfrac"):
        SimpOptimizer(domain, mat, bcs, cfg)
