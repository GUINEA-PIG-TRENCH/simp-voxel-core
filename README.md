# simp-voxel-core (v0.1.1)

Standalone, verifiable 3D SIMP voxel topology optimization core in pure `numpy` + `scipy` (MIT).

## Verified Baseline (v0.1.1)
- **Test Suite:** **22/22 pytest passing** (exact Hex8 physics, 512-iteration fuzz parity, exact adjoint gradients, negative controls, watertight `.stl`/`.vti` export, SHA-256 tamper-evident proof chain, and CLI benchmark/demo).
- **Zero Non-Scientific Dependencies:** Pure `numpy` + `scipy` core with optional `pyamg` (`[amg]`) and `scikit-image` (`[mesh]`).

## Key Capabilities
- **Anisotropic 3D Hex8 FEA:** Exact 2×2×2 Gauss-integrated stiffness matrix supporting physical $(E, \nu, h_x, h_y, h_z)$ and precomputed in-place CSC scatter assembly.
- **Pluggable Linear Solvers:** `direct` (`spsolve`), warm-started `cg_jacobi` (SciPy `rtol`-compatible), and optional `amg` (`pyamg`).
- **Variationally Consistent Filtering:** `cKDTree` sparse conic density filter with exact adjoint boundary `dv`, optional smooth Heaviside projection + $\beta$-continuation, and selectable Sigmund sensitivity filter.
- **Physical SI Post-Processing & Legacy Compatibility:** Computes strain energy density ($\text{J/m}^3$) and $q$-relaxed / solid-masked von Mises stress ($\text{Pa}$), plus a backward-compatible 6-channel `[0, 1]` manifest.
- **Zero-Dependency Mesh & Field Export:** Watertight pure-NumPy binary `.stl` voxel surface, `.vti` (ParaView), and optional `scikit-image` marching cubes.
- **Tamper-Evident Audit Trail:** Canonical SHA-256 hash-chained `OptimizationProofRecord` logging compliance, volume fraction, grayness $M_{\text{nd}}$, equilibrium residual, and energy balance error per iteration.

## 1-Command CLI Benchmark & Demo

```bash
pip install simp-voxel-core

# 1-command CSC assembly + Direct vs warm-started CG benchmark
simp-voxel-core bench --grids 6x3x3,10x5x5,16x8x8

# 1-command verified cantilever SIMP run with watertight STL, VTI, and SHA-256 proof export
simp-voxel-core demo --nx 10 --ny 5 --nz 5 --max-iter 8 --export-dir ./out
```

## Local Development & Packaging

```bash
pip install -e .[dev]
pytest -v
python benchmarks/bench_scaling.py
```

## License

MIT — see [`LICENSE`](./LICENSE). Commercial B2B CAD/FEA site licensing & integration support available from Guinea Pig Trench LLC.
