import copy
import struct
import xml.etree.ElementTree as ET

import numpy as np

from simp_voxel_core import (
    Domain,
    Material,
    SimpOptimizer,
    SolverConfig,
    export_voxel_stl,
    export_vti,
    make_cantilever_bcs,
    verify_proof_chain,
)


def test_proof_chain_determinism_and_tamper_detection():
    """Identical runs must emit identical SHA-256 chains; tampering any field must fail verification."""
    domain = Domain(nx=6, ny=3, nz=3)
    mat = Material(youngs_modulus=1.0, poissons_ratio=0.3)
    bcs = make_cantilever_bcs(domain)
    cfg = SolverConfig(volfrac=0.4, max_iter=6, rmin=1.5, record_proof=True)

    res1 = SimpOptimizer(domain, mat, bcs, cfg).run()
    res2 = SimpOptimizer(domain, mat, bcs, cfg).run()

    assert res1.proof is not None and res2.proof is not None
    assert res1.proof.input_digest == res2.proof.input_digest
    assert res1.proof.chain_head_hash == res2.proof.chain_head_hash
    assert res1.proof.output_digest == res2.proof.output_digest

    ok, msg = verify_proof_chain(res1.proof)
    assert ok, msg

    # Negative control: tamper a single compliance value in the middle of the chain
    tampered = copy.deepcopy(res1.proof)
    orig = tampered.iterations[2]
    tampered.iterations[2] = type(orig)(
        **{**orig.__dict__, "compliance": orig.compliance + 0.001}
    )
    ok_bad, _ = verify_proof_chain(tampered)
    assert not ok_bad


def test_voxel_stl_watertight_and_vti_xml_valid(tmp_path):
    """Voxel STL must have exact watertight Euler/face counts and VTI must parse as valid XML."""
    domain = Domain(nx=4, ny=3, nz=2, hx=0.5, hy=0.5, hz=0.5)
    # Single solid 2x1x1 bar -> 10 boundary quad faces -> 20 triangles
    dens = np.zeros(domain.shape_zyx, dtype=np.float64)
    dens[0, 1, 1:3] = 1.0

    stl_path = tmp_path / "bar.stl"
    n_tris = export_voxel_stl(dens, domain, stl_path, threshold=0.5)
    assert n_tris == 20
    raw = stl_path.read_bytes()
    assert len(raw) == 84 + 50 * n_tris
    header_count = struct.unpack("<I", raw[80:84])[0]
    assert header_count == 20

    # Also test full optimization VTI + legacy 6-channel JSON contract
    mat = Material(youngs_modulus=200e9, poissons_ratio=0.3)
    bcs = make_cantilever_bcs(domain, total_force=-500.0)
    res = SimpOptimizer(domain, mat, bcs, SolverConfig(volfrac=0.5, max_iter=4)).run()
    vti_path = export_vti(res.fields, domain, tmp_path / "cantilever.vti")
    root = ET.fromstring(vti_path.read_text(encoding="utf-8"))
    arrays = [el.attrib["Name"] for el in root.findall(".//DataArray")]
    assert set(arrays) == {
        "density",
        "strain_energy_density_J_m3",
        "von_mises_stress_Pa",
        "von_mises_stress_relaxed_Pa",
    }

    manifest = res.to_legacy_manifest("cantilever")
    assert set(manifest["channels"].keys()) == {
        "density",
        "cohesion",
        "permeability",
        "water",
        "sediment",
        "oxidation",
    }


def test_proof_chain_detects_output_digest_and_x_phys_tampering():
    """Regression: altering output_digest or swapping x_phys must fail verify_proof_chain."""
    domain = Domain(nx=5, ny=3, nz=2)
    mat = Material()
    bcs = make_cantilever_bcs(domain)
    cfg = SolverConfig(volfrac=0.4, max_iter=4, record_proof=True)
    res = SimpOptimizer(domain, mat, bcs, cfg).run()
    assert res.proof is not None

    ok_exact, _ = verify_proof_chain(res.proof, x_phys=res.x_phys)
    assert ok_exact

    # 1. Tamper output_digest without updating sealed chain_head_hash
    bad_digest = copy.deepcopy(res.proof)
    bad_digest.output_digest = "0" * 64
    ok_d, _ = verify_proof_chain(bad_digest)
    assert not ok_d

    # 2. Pass a subtly altered x_phys array against valid proof
    perturbed_x = res.x_phys.copy()
    perturbed_x[0] = 1.0 - perturbed_x[0]
    ok_x, _ = verify_proof_chain(res.proof, x_phys=perturbed_x)
    assert not ok_x
