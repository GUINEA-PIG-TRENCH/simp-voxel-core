import time

import numpy as np

from simp_voxel_core import Domain, Material, SimpOptimizer, SolverConfig, make_cantilever_bcs


def run_benchmark() -> None:
    print(f"{'Grid':<12} | {'Elems':>6} | {'DOFs':>6} | {'Init(s)':>7} | {'Asm(s)':>7} | {'Direct(s)':>9} | {'CG+WS(s)':>9}")
    print("-" * 74)
    for nx, ny, nz in [(6, 3, 3), (10, 5, 5), (16, 8, 8), (20, 10, 10), (30, 15, 15)]:
        domain = Domain(nx=nx, ny=ny, nz=nz)
        mat = Material()
        bcs = make_cantilever_bcs(domain)

        t0 = time.perf_counter()
        opt = SimpOptimizer(domain, mat, bcs, SolverConfig(volfrac=0.4, max_iter=1, rmin=1.5))
        t_init = time.perf_counter() - t0

        moduli = np.full(domain.num_elements, 0.4**3)
        t1 = time.perf_counter()
        K_free = opt.assembler.assemble_free(moduli)
        t_asm = time.perf_counter() - t1

        t2 = time.perf_counter()
        u_dir, _, _ = opt.assembler.solve(K_free, bcs.load_cases[0].forces, backend="direct")
        t_dir = time.perf_counter() - t2

        # Simulate warm-started CG from a slightly perturbed prior iterate
        x0_warm = u_dir * 0.98
        t3 = time.perf_counter()
        _, res_cg, _ = opt.assembler.solve(
            K_free, bcs.load_cases[0].forces, backend="cg_jacobi", x0_full=x0_warm, rtol=1e-6
        )
        t_cg = time.perf_counter() - t3

        print(
            f"{nx}x{ny}x{nz:<6} | {domain.num_elements:6d} | {domain.num_dofs:6d} | "
            f"{t_init:7.3f} | {t_asm:7.3f} | {t_dir:9.3f} | {t_cg:8.3f}s"
        )


if __name__ == "__main__":
    run_benchmark()
