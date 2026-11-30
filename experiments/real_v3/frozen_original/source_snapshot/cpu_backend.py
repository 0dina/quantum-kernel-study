"""CPU statevector reference implementation.

Reference for parity checks; uses complex128 throughout.
Runtime figures: quantum_kernel_runtime_estimate/microbenchmark.json.
"""

import time

import numpy as np

from kernels.interface import KernelBackend


def zz_constants(d: int):
    basis = np.arange(2 ** d)
    bits = ((basis[:, None] >> np.arange(d)) & 1).astype(float)
    parity = np.stack([bits[:, j] != bits[:, j + 1] for j in range(d - 1)], axis=1).astype(float)
    walsh = (-1.0) ** ((bits @ bits.T).astype(int) % 2) / np.sqrt(2 ** d)
    return bits, parity, walsh


def zz_states(X: np.ndarray, scale: float = 0.5, reps: int = 2) -> np.ndarray:
    """Qiskit zz_feature_map(pi * scale * X), linear edges, exact statevectors.

    Bit-exact port of quantum_kernel_study_v4/research_v4.py:zz_states.
    """
    X = np.asarray(X, dtype=float)
    d = X.shape[1]
    bits, parity, walsh = zz_constants(d)
    angles = np.pi * scale * X
    pairs = (np.pi - angles[:, :-1]) * (np.pi - angles[:, 1:])
    phase = np.exp(2j * (angles @ bits.T + pairs @ parity.T))
    states = np.zeros((len(X), 2 ** d), dtype=complex)
    states[:, 0] = 1.0
    for _ in range(reps):
        states = (states @ walsh) * phase
    return states


class CpuStatevectorBackend(KernelBackend):
    name = "cpu"

    def __init__(self, scale: float = 0.5):
        self.scale = scale

    def statevectors(self, X, reps: int = 2) -> np.ndarray:
        return zz_states(X, self.scale, reps)

    def gram_matrix(self, X, reps: int = 2):
        t0 = time.perf_counter()
        S = self.statevectors(X, reps)
        K = np.clip(np.abs(S.conj() @ S.T) ** 2, 0.0, 1.0)
        elapsed = time.perf_counter() - t0
        meta = {
            "platform": "cpu",
            "compute_dtype": "complex128",
            "scale": self.scale,
            "reps": reps,
            "warmup_seconds": 0.0,
            "steady_seconds": elapsed,
        }
        return K.astype(np.float64), meta
