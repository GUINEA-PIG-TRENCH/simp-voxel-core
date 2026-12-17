#!/usr/bin/env python3
"""
1-Command CLI Benchmark & Verified Cantilever Demo for simp-voxel-core.

Usage:
  simp-voxel-core bench [--grids 6x3x3,10x5x5,16x8x8] [--json]
  simp-voxel-core demo [--nx 10 --ny 5 --nz 5 --max-iter 10 --export-dir ./out] [--json]
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .bcs import make_cantilever_bcs
from .config import Domain, Material, SolverConfig
from .export import export_voxel_stl, export_vti
from .optimizer import SimpOptimizer
from .proof import verify_proof_chain


def _parse_grids(spec: str) -> List[Tuple[int, int, int]]:
    out: List[Tuple[int, int, int]] = []
    for item in spec.split(","):
        parts = [int(p.strip()) for p in item.lower().split("x") if p.strip()]
        if len(parts) != 3 or any(v <= 0 for v in parts):
            raise ValueError(f"Invalid grid specification {item!r}; expected NxNyNz (e.g. 10x5x5).")
        out.append((parts[0], parts[1], parts[2]))
    return out


def _cmd_bench(args: argparse.Namespace) -> int:
    grids = _parse_grids(args.grids)
    rows: List[Dict[str, Any]] = []

    if not args.json:
        print(
            f"{'Grid':<10} | {'Elems':>6} | {'DOFs':>6} | {'Init(s)':>7} | "
            f"{'Asm(s)':>7} | {'Direct(s)':>9} | {'CG+WS(s)':>8} | {'Speedup':>7}"
        )
        print("-" * 80)

    for nx, ny, nz in grids:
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

        x0_warm = u_dir * 0.98
        t3 = time.perf_counter()
        _, res_cg, _ = opt.assembler.solve(
            K_free, bcs.load_cases[0].forces, backend="cg_jacobi", x0_full=x0_warm, rtol=1e-6
        )
        t_cg = time.perf_counter() - t3
        speedup = (t_dir / t_cg) if t_cg > 0 else 0.0

        row = {
            "grid": f"{nx}x{ny}x{nz}",
            "elements": int(domain.num_elements),
            "dofs": int(domain.num_dofs),
            "init_s": round(t_init, 4),
            "asm_s": round(t_asm, 4),
            "direct_s": round(t_dir, 4),
            "cg_warm_s": round(t_cg, 4),
            "cg_residual": float(res_cg),
            "cg_vs_direct_speedup": round(speedup, 2),
        }
        rows.append(row)
        if not args.json:
            print(
                f"{row['grid']:<10} | {row['elements']:6d} | {row['dofs']:6d} | "
                f"{row['init_s']:7.4f} | {row['asm_s']:7.4f} | {row['direct_s']:9.4f} | "
                f"{row['cg_warm_s']:8.4f} | {row['cg_vs_direct_speedup']:6.2f}x"
            )

    if args.json:
        print(json.dumps({"benchmark": "simp-voxel-core", "version": "0.1.1", "rows": rows}, indent=2))
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    domain = Domain(nx=args.nx, ny=args.ny, nz=args.nz)
    mat = Material(youngs_modulus=1.0, poissons_ratio=0.3)
    bcs = make_cantilever_bcs(domain)
    cfg = SolverConfig(volfrac=args.volfrac, max_iter=args.max_iter, rmin=1.5, record_proof=True)

    t0 = time.perf_counter()
    result = SimpOptimizer(domain, mat, bcs, cfg).run()
    elapsed_s = time.perf_counter() - t0

    assert result.proof is not None
    proof_ok, proof_msg = verify_proof_chain(result.proof)

    exports: Dict[str, Any] = {}
    if args.export_dir:
        out_dir = Path(args.export_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stl_path = out_dir / "cantilever.stl"
        vti_path = out_dir / "cantilever.vti"
        proof_path = out_dir / "proof.json"

        x_phys_3d = result.x_phys.reshape(domain.shape_zyx)
        n_tris = export_voxel_stl(x_phys_3d, domain, stl_path, threshold=0.5)
        export_vti(result.fields, domain, vti_path)
        proof_path.write_text(json.dumps(asdict(result.proof), indent=2) + "\n", encoding="utf-8")

        exports = {
            "stl": {"path": str(stl_path), "triangles": int(n_tris), "bytes": stl_path.stat().st_size},
            "vti": {"path": str(vti_path), "bytes": vti_path.stat().st_size},
            "proof": {"path": str(proof_path), "bytes": proof_path.stat().st_size},
        }

    payload = {
        "demo": "cantilever",
        "grid": f"{args.nx}x{args.ny}x{args.nz}",
        "iterations": len(result.proof.iterations),
        "elapsed_s": round(elapsed_s, 4),
        "final_compliance": round(float(result.proof.iterations[-1].compliance), 6),
        "proof_verified": proof_ok,
        "proof_message": proof_msg,
        "chain_head_hash": result.proof.chain_head_hash,
        "output_digest": result.proof.output_digest,
        "exports": exports,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"Cantilever {payload['grid']} | iters={payload['iterations']} | "
            f"compliance={payload['final_compliance']} | proof_verified={proof_ok} | "
            f"head={payload['chain_head_hash'][:16]} | {payload['elapsed_s']}s"
        )
        if exports:
            print(
                f"Exported: STL ({exports['stl']['triangles']} tris, {exports['stl']['bytes']} B), "
                f"VTI ({exports['vti']['bytes']} B), proof.json ({exports['proof']['bytes']} B)"
            )
    return 0 if proof_ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="simp-voxel-core",
        description="Verifiable 3D SIMP voxel topology optimization CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("bench", help="Run CSC assembly and Direct vs warm-started CG benchmark.")
    p_bench.add_argument("--grids", default="6x3x3,10x5x5,16x8x8", help="Comma-separated NxNyNz grids")
    p_bench.add_argument("--json", action="store_true", help="Emit JSON output")
    p_bench.set_defaults(func=_cmd_bench)

    p_demo = sub.add_parser("demo", help="Run a verified cantilever SIMP demo and export STL/VTI/proof.")
    p_demo.add_argument("--nx", type=int, default=10)
    p_demo.add_argument("--ny", type=int, default=5)
    p_demo.add_argument("--nz", type=int, default=5)
    p_demo.add_argument("--volfrac", type=float, default=0.4)
    p_demo.add_argument("--max-iter", type=int, default=8)
    p_demo.add_argument("--export-dir", default="", help="Optional directory for cantilever.stl/.vti/proof.json")
    p_demo.add_argument("--json", action="store_true", help="Emit JSON output")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
