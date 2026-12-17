from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

import numpy as np


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _q(val: float, decimals: int) -> float:
    """Quantize float to fixed decimals for cross-platform deterministic hashing."""
    return round(float(val), decimals)


def digest_array(arr: np.ndarray, decimals: int = 8) -> str:
    """Deterministic SHA-256 digest of a quantized float64 array."""
    quantized = np.round(np.asarray(arr, dtype=np.float64), decimals=decimals)
    quantized[quantized == 0.0] = 0.0
    h = hashlib.sha256()
    h.update(str(quantized.shape).encode("utf-8"))
    h.update(quantized.astype("<f8").tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class IterationProofEntry:
    iteration: int
    beta: float
    compliance: float
    volume_fraction: float
    grayness_mnd_pct: float
    max_design_change: float
    rel_residual: float
    energy_balance_err: float
    prev_hash: str
    iter_hash: str


@dataclass
class OptimizationProofRecord:
    schema_version: str
    input_digest: str
    float_decimals: int
    iterations: list[IterationProofEntry] = field(default_factory=list)
    output_digest: str = ""
    chain_head_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "input_digest": self.input_digest,
            "float_decimals": self.float_decimals,
            "iterations": [asdict(e) for e in self.iterations],
            "output_digest": self.output_digest,
            "chain_head_hash": self.chain_head_hash,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


def _seal_output_hash(last_iter_hash: str, output_digest: str) -> str:
    return _sha256_str(
        _canonical_json({"last_iter_hash": last_iter_hash, "output_digest": output_digest})
    )


class ProofRecorder:
    """Records a SHA-256 hash-chained optimization audit trail (aetherion-proof-core compatible)."""

    def __init__(
        self,
        input_payload: dict[str, Any],
        float_decimals: int = 10,
        sink: Optional[Callable[[IterationProofEntry], None]] = None,
    ) -> None:
        self.float_decimals = float_decimals
        self.sink = sink
        self.input_digest = _sha256_str(_canonical_json(input_payload))
        self._last_iter_hash = self.input_digest
        self.record = OptimizationProofRecord(
            schema_version="simp-proof-v0.1.1",
            input_digest=self.input_digest,
            float_decimals=float_decimals,
            chain_head_hash=self.input_digest,
        )

    def append(
        self,
        iteration: int,
        beta: float,
        compliance: float,
        volume_fraction: float,
        grayness_mnd_pct: float,
        max_design_change: float,
        rel_residual: float,
        energy_balance_err: float,
    ) -> IterationProofEntry:
        d = self.float_decimals
        prev = self._last_iter_hash
        body = {
            "iteration": int(iteration),
            "beta": _q(beta, d),
            "compliance": _q(compliance, d),
            "volume_fraction": _q(volume_fraction, d),
            "grayness_mnd_pct": _q(grayness_mnd_pct, d),
            "max_design_change": _q(max_design_change, d),
            "rel_residual": _q(rel_residual, d),
            "energy_balance_err": _q(energy_balance_err, d),
            "prev_hash": prev,
        }
        iter_hash = _sha256_str(_canonical_json(body))
        entry = IterationProofEntry(iter_hash=iter_hash, **body)
        self.record.iterations.append(entry)
        self._last_iter_hash = iter_hash
        self.record.chain_head_hash = iter_hash
        if self.sink is not None:
            self.sink(entry)
        return entry

    def finalize(self, x_phys: np.ndarray) -> OptimizationProofRecord:
        self.record.output_digest = digest_array(x_phys, decimals=min(self.float_decimals, 8))
        # Cryptographically bind output_digest into chain_head_hash
        self.record.chain_head_hash = _seal_output_hash(
            self._last_iter_hash, self.record.output_digest
        )
        return self.record


def verify_proof_chain(
    record: OptimizationProofRecord,
    x_phys: Optional[np.ndarray] = None,
) -> tuple[bool, str]:
    """Independently verify SHA-256 hash chain integrity, sealed output_digest, and optional x_phys."""
    expected_prev = record.input_digest
    for idx, entry in enumerate(record.iterations):
        if entry.prev_hash != expected_prev:
            return False, f"Chain break at index {idx} (iter {entry.iteration}): prev_hash mismatch."
        body = {
            "iteration": entry.iteration,
            "beta": entry.beta,
            "compliance": entry.compliance,
            "volume_fraction": entry.volume_fraction,
            "grayness_mnd_pct": entry.grayness_mnd_pct,
            "max_design_change": entry.max_design_change,
            "rel_residual": entry.rel_residual,
            "energy_balance_err": entry.energy_balance_err,
            "prev_hash": entry.prev_hash,
        }
        recomputed = _sha256_str(_canonical_json(body))
        if recomputed != entry.iter_hash:
            return False, f"Tampered entry at index {idx} (iter {entry.iteration}): iter_hash mismatch."
        expected_prev = recomputed

    if not record.output_digest:
        return False, "Missing output_digest on finalized proof record."

    expected_head = _seal_output_hash(expected_prev, record.output_digest)
    if record.chain_head_hash != expected_head:
        return False, "chain_head_hash does not match sealed (last_iter_hash, output_digest)."

    if x_phys is not None:
        actual_out = digest_array(x_phys, decimals=min(record.float_decimals, 8))
        if actual_out != record.output_digest:
            return False, "Provided x_phys density array does not match proof output_digest."

    return True, f"Verified {len(record.iterations)} chained iterations and sealed output_digest."
