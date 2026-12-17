from __future__ import annotations

import struct
from pathlib import Path
from typing import Optional

import numpy as np

from .config import Domain
from .postprocess import PhysicalFields


def _write_binary_stl(path: Path, triangles: np.ndarray, header_text: str = "simp-voxel-core") -> int:
    """Write binary STL from triangles array of shape (N, 3, 3) float32/64. Returns triangle count."""
    tris = np.asarray(triangles, dtype=np.float32)
    n_tris = int(tris.shape[0])
    if n_tris > 0:
        v0 = tris[:, 0, :]
        v1 = tris[:, 1, :]
        v2 = tris[:, 2, :]
        normals = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.divide(normals, norms, out=np.zeros_like(normals), where=norms > 0)
    else:
        normals = np.zeros((0, 3), dtype=np.float32)

    dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ]
    )
    buf = np.zeros(n_tris, dtype=dtype)
    if n_tris > 0:
        buf["normal"] = normals
        buf["v0"] = tris[:, 0, :]
        buf["v1"] = tris[:, 1, :]
        buf["v2"] = tris[:, 2, :]

    header = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", n_tris))
        f.write(buf.tobytes())
    return n_tris


def export_voxel_stl(
    density_zyx: np.ndarray,
    domain: Domain,
    output_path: str | Path,
    threshold: float = 0.5,
) -> int:
    """Pure-NumPy watertight voxel surface binary STL exporter (emits only solid/void boundary faces)."""
    solid = np.asarray(density_zyx >= threshold, dtype=bool)
    if solid.shape != domain.shape_zyx:
        raise ValueError(f"Expected density shape {domain.shape_zyx}, got {solid.shape}.")

    # Pad with 1 layer of False on all 6 sides to detect boundary faces vectorially
    padded = np.pad(solid, pad_width=1, mode="constant", constant_values=False)
    hx, hy, hz = domain.hx, domain.hy, domain.hz

    # Face definitions: (neighbor_slice, 4 local quad vertices in CCW outward order)
    faces_spec = [
        # -X face (outward normal -1, 0, 0)
        (
            padded[1:-1, 1:-1, :-2],
            [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)],
        ),
        # +X face (outward normal +1, 0, 0)
        (
            padded[1:-1, 1:-1, 2:],
            [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)],
        ),
        # -Y face (outward normal 0, -1, 0)
        (
            padded[1:-1, :-2, 1:-1],
            [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
        ),
        # +Y face (outward normal 0, +1, 0)
        (
            padded[1:-1, 2:, 1:-1],
            [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)],
        ),
        # -Z face (outward normal 0, 0, -1)
        (
            padded[:-2, 1:-1, 1:-1],
            [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)],
        ),
        # +Z face (outward normal 0, 0, +1)
        (
            padded[2:, 1:-1, 1:-1],
            [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
        ),
    ]

    tri_chunks: list[np.ndarray] = []
    for neighbor, quad in faces_spec:
        mask = solid & (~neighbor)
        iz, iy, ix = np.nonzero(mask)
        if ix.size == 0:
            continue
        base = np.stack([ix * hx, iy * hy, iz * hz], axis=1)  # (M, 3)
        offs = np.array([[vx * hx, vy * hy, vz * hz] for vx, vy, vz in quad], dtype=np.float64)
        v0 = base + offs[0]
        v1 = base + offs[1]
        v2 = base + offs[2]
        v3 = base + offs[3]
        t1 = np.stack([v0, v1, v2], axis=1)
        t2 = np.stack([v0, v2, v3], axis=1)
        tri_chunks.append(t1)
        tri_chunks.append(t2)

    triangles = np.concatenate(tri_chunks, axis=0) if tri_chunks else np.zeros((0, 3, 3), dtype=np.float32)
    return _write_binary_stl(Path(output_path), triangles, header_text="simp-voxel-core voxel STL")


def export_marching_cubes_stl(
    density_zyx: np.ndarray,
    domain: Domain,
    output_path: str | Path,
    level: float = 0.5,
) -> int:
    """Optional smooth isosurface STL export using scikit-image marching_cubes."""
    try:
        from skimage.measure import marching_cubes  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Marching cubes STL export requires 'scikit-image'. "
            "Install with: pip install simp-voxel-core[mesh]"
        ) from exc

    padded = np.pad(np.asarray(density_zyx, dtype=np.float64), pad_width=1, mode="constant", constant_values=0.0)
    verts_zyx, faces, _, _ = marching_cubes(
        padded, level=level, spacing=(domain.hz, domain.hy, domain.hx)
    )
    # Shift back by 1 padded cell and reorder (z, y, x) -> (x, y, z)
    verts_xyz = np.column_stack(
        [
            verts_zyx[:, 2] - domain.hx,
            verts_zyx[:, 1] - domain.hy,
            verts_zyx[:, 0] - domain.hz,
        ]
    )
    # Reordering (z, y, x) -> (x, y, z) is a reflection; swap winding to preserve outward normals
    triangles = verts_xyz[faces[:, [0, 2, 1]]]
    return _write_binary_stl(Path(output_path), triangles, header_text="simp-voxel-core marching-cubes STL")


def export_vti(
    fields: PhysicalFields,
    domain: Domain,
    output_path: str | Path,
) -> Path:
    """Pure-NumPy VTK XML ImageData (.vti) exporter for ParaView with SI CellData arrays."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # VTK ImageData CellData ordering: x fastest, then y, then z -> matches C-order of (nz, ny, nx)
    def fmt_arr(arr: np.ndarray) -> str:
        flat = np.asarray(arr, dtype=np.float64).ravel(order="C")
        return " ".join(f"{v:.8g}" for v in flat)

    xml = f"""<?xml version="1.0"?>
<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian">
  <ImageData WholeExtent="0 {domain.nx} 0 {domain.ny} 0 {domain.nz}" Origin="0 0 0" Spacing="{domain.hx} {domain.hy} {domain.hz}">
    <Piece Extent="0 {domain.nx} 0 {domain.ny} 0 {domain.nz}">
      <CellData Scalars="density">
        <DataArray type="Float64" Name="density" format="ascii">
          {fmt_arr(fields.density)}
        </DataArray>
        <DataArray type="Float64" Name="strain_energy_density_J_m3" format="ascii">
          {fmt_arr(fields.strain_energy_density)}
        </DataArray>
        <DataArray type="Float64" Name="von_mises_stress_Pa" format="ascii">
          {fmt_arr(fields.von_mises_stress)}
        </DataArray>
        <DataArray type="Float64" Name="von_mises_stress_relaxed_Pa" format="ascii">
          {fmt_arr(fields.von_mises_stress_relaxed)}
        </DataArray>
      </CellData>
    </Piece>
  </ImageData>
</VTKFile>
"""
    path.write_text(xml, encoding="utf-8")
    return path
