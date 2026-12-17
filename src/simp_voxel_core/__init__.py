from .bcs import BoundaryConditions, LoadCase, make_bridge_bcs, make_cantilever_bcs
from .config import Domain, Material, SolverConfig
from .export import export_marching_cubes_stl, export_voxel_stl, export_vti
from .fem import Hex8Assembler, elasticity_matrix, hex8_element_stiffness
from .filters import SpatialFilter, build_filter_matrix
from .optimizer import OptimizationResult, SimpOptimizer
from .postprocess import (
    PhysicalFields,
    build_legacy_manifest_json,
    compute_physical_fields,
    derive_six_channel_manifest,
)
from .proof import (
    IterationProofEntry,
    OptimizationProofRecord,
    ProofRecorder,
    digest_array,
    verify_proof_chain,
)

__all__ = [
    "BoundaryConditions",
    "Domain",
    "Hex8Assembler",
    "IterationProofEntry",
    "LoadCase",
    "Material",
    "OptimizationProofRecord",
    "OptimizationResult",
    "PhysicalFields",
    "ProofRecorder",
    "SimpOptimizer",
    "SolverConfig",
    "SpatialFilter",
    "build_filter_matrix",
    "build_legacy_manifest_json",
    "compute_physical_fields",
    "derive_six_channel_manifest",
    "digest_array",
    "elasticity_matrix",
    "export_marching_cubes_stl",
    "export_voxel_stl",
    "export_vti",
    "hex8_element_stiffness",
    "make_bridge_bcs",
    "make_cantilever_bcs",
    "verify_proof_chain",
]
