from __future__ import annotations

import hashlib
import numpy as np

from simp_voxel_core.config import Domain
from simp_voxel_core.filters import SpatialFilter
from simp_voxel_core.proof import (
    ProofRecorder,
    digest_array,
    verify_proof_chain,
)


def _reference_digest_array(arr: np.ndarray, decimals: int = 8) -> str:
    q = np.round(np.asarray(arr, dtype=np.float64), decimals=decimals)
    q = np.where(q == 0.0, 0.0, q)
    h = hashlib.sha256()
    h.update(str(q.shape).encode("utf-8"))
    h.update(q.astype("<f8").tobytes())
    return h.hexdigest()


def test_fuzz_512_proof_chain_and_signed_zero_canonicalization() -> None:
    rng = np.random.default_rng(20261216)

    for iter_idx in range(512):
        n_steps = int(rng.integers(1, 6))
        shape = (int(rng.integers(2, 6)), int(rng.integers(2, 5)))
        x_phys = rng.uniform(0.0, 1.0, size=shape)
        # Inject signed negative zero to enforce canonical +0.0 hashing
        x_phys[0, 0] = -0.0

        rec = ProofRecorder({"seed": 20261216, "iter": iter_idx, "shape": list(shape)})
        for s in range(1, n_steps + 1):
            rec.append(
                iteration=s,
                beta=float(rng.uniform(1.0, 16.0)),
                compliance=float(rng.uniform(1.0, 1000.0)),
                volume_fraction=float(rng.uniform(0.1, 0.9)),
                grayness_mnd_pct=float(rng.uniform(0.0, 100.0)),
                max_design_change=float(rng.uniform(0.0, 0.2)),
                rel_residual=float(rng.uniform(1e-12, 1e-5)),
                energy_balance_err=float(rng.uniform(0.0, 1e-6)),
            )

        record = rec.finalize(x_phys)

        # Positive oracle check: signed -0.0 must hash identically to +0.0
        x_pos_zero = x_phys.copy()
        x_pos_zero[0, 0] = +0.0
        assert digest_array(x_phys) == _reference_digest_array(x_pos_zero)
        assert digest_array(x_phys) == digest_array(x_pos_zero)
        assert record.output_digest == _reference_digest_array(x_pos_zero)

        ok, msg = verify_proof_chain(record, x_phys=x_pos_zero)
        assert ok, msg

        # Negative control every 16th iteration: 1e-3 density tamper must fail closed
        if iter_idx % 16 == 0:
            tampered = x_phys.copy()
            tampered[0, 0] = 0.001
            ok_bad, _ = verify_proof_chain(record, x_phys=tampered)
            assert not ok_bad


def test_fuzz_512_spatial_filter_conservation_and_heaviside_fd_parity() -> None:
    rng = np.random.default_rng(0x517CC1B7)
    domain = Domain(nx=4, ny=3, nz=2, hx=1.0, hy=1.0, hz=1.0)
    sf = SpatialFilter(domain, rmin=1.5, mode="density", use_heaviside=True, eta=0.5)
    nele = domain.num_elements
    eps = 1e-6

    for _ in range(512):
        # 1. Constant-field conservation: filter(c * 1) == c * 1
        c = float(rng.uniform(0.0, 1.0))
        const_field = np.full(nele, c, dtype=np.float64)
        filtered_const = sf.filter_density(const_field)
        assert np.allclose(filtered_const, const_field, atol=1e-12, rtol=0.0)

        # 2. Heaviside derivative vs central finite-difference oracle
        beta = float(rng.uniform(0.5, 12.0))
        x_tilde = rng.uniform(0.05, 0.95, size=nele)
        x_bar = sf.project_heaviside(x_tilde, beta)
        assert np.all((x_bar >= -1e-12) & (x_bar <= 1.0 + 1e-12))

        analytic = sf.heaviside_derivative(x_tilde, beta)
        fd = (
            sf.project_heaviside(x_tilde + eps, beta)
            - sf.project_heaviside(x_tilde - eps, beta)
        ) / (2.0 * eps)
        assert np.allclose(analytic, fd, atol=1e-6, rtol=1e-5)
