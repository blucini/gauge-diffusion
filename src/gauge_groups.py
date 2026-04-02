"""Gauge group representations and operations."""

import numpy as np
from typing import Tuple


class GaugeGroup:
    """Base class for gauge groups."""

    def identity(self) -> np.ndarray:
        """Return identity element."""
        raise NotImplementedError

    def multiply(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Multiply group elements: a @ b."""
        raise NotImplementedError

    def inverse(self, a: np.ndarray) -> np.ndarray:
        """Inverse element."""
        raise NotImplementedError

    def adjoint_action(self, g: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Adjoint action: g @ v @ g^dagger."""
        raise NotImplementedError

    def random_element(self) -> np.ndarray:
        """Generate random group element."""
        raise NotImplementedError


class U1(GaugeGroup):
    """U(1) gauge group (Abelian)."""

    def identity(self) -> float:
        return 1.0

    def multiply(self, a: float, b: float) -> float:
        return (a * b) % (2 * np.pi)

    def inverse(self, a: float) -> float:
        return -a

    def adjoint_action(self, g: float, v: float) -> float:
        return v

    def random_element(self) -> float:
        return np.random.uniform(0, 2 * np.pi)


class U2(GaugeGroup):
    """U(2) gauge group - 2x2 unitary matrices."""

    def identity(self) -> np.ndarray:
        return np.eye(2, dtype=complex)

    def multiply(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a @ b

    def inverse(self, a: np.ndarray) -> np.ndarray:
        return a.conj().T

    def adjoint_action(self, g: np.ndarray, v: np.ndarray) -> np.ndarray:
        return g @ v @ g.conj().T

    def random_element(self) -> np.ndarray:
        """Random unitary matrix via QR decomposition."""
        a = np.random.randn(2, 2) + 1j * np.random.randn(2, 2)
        q, r = np.linalg.qr(a)
        d = np.diag(np.sign(np.diag(r)))
        return (q @ d).astype(complex)

    def project_to_group(self, a: np.ndarray) -> np.ndarray:
        """Project matrix to U(2) via polar decomposition."""
        u, _, vh = np.linalg.svd(a)
        return (u @ vh).astype(complex)


class SU2(GaugeGroup):
    """SU(2) gauge group - special unitary 2x2 matrices (det=1)."""

    def identity(self) -> np.ndarray:
        return np.eye(2, dtype=complex)

    def multiply(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a @ b

    def inverse(self, a: np.ndarray) -> np.ndarray:
        return a.conj().T

    def adjoint_action(self, g: np.ndarray, v: np.ndarray) -> np.ndarray:
        return g @ v @ g.conj().T

    def random_element(self) -> np.ndarray:
        """Random SU(2) element using Haar measure parameterization."""
        # Use quaternion representation
        u = np.random.randn(4)
        u = u / np.linalg.norm(u)  # Normalize to unit quaternion

        # Convert quaternion to SU(2) matrix
        a, b, c, d = u
        matrix = np.array(
            [[a + 1j * b, c + 1j * d], [-c + 1j * d, a - 1j * b]], dtype=complex
        )
        return matrix / np.sqrt(np.linalg.det(matrix).real)

    def project_to_group(self, a: np.ndarray) -> np.ndarray:
        """Project matrix to SU(2)."""
        u, _, vh = np.linalg.svd(a)
        su2_matrix = u @ vh
        # Fix determinant if needed
        det = np.linalg.det(su2_matrix)
        if np.abs(det - 1.0) > 1e-6:
            su2_matrix = su2_matrix / np.power(det, 1.0 / 2.0)
        return su2_matrix.astype(complex)


class SU3(GaugeGroup):
    """SU(3) gauge group - special unitary 3x3 matrices."""

    def identity(self) -> np.ndarray:
        return np.eye(3, dtype=complex)

    def multiply(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a @ b

    def inverse(self, a: np.ndarray) -> np.ndarray:
        return a.conj().T

    def adjoint_action(self, g: np.ndarray, v: np.ndarray) -> np.ndarray:
        return g @ v @ g.conj().T

    def random_element(self) -> np.ndarray:
        """Random unitary matrix projected to SU(3)."""
        a = np.random.randn(3, 3) + 1j * np.random.randn(3, 3)
        u, _, vh = np.linalg.svd(a)
        su3_matrix = u @ vh
        det = np.linalg.det(su3_matrix)
        return (su3_matrix / np.power(det, 1.0 / 3.0)).astype(complex)

    def project_to_group(self, a: np.ndarray) -> np.ndarray:
        """Project matrix to SU(3)."""
        u, _, vh = np.linalg.svd(a)
        su3_matrix = u @ vh
        det = np.linalg.det(su3_matrix)
        return (su3_matrix / np.power(det, 1.0 / 3.0)).astype(complex)


def get_gauge_group(group_name: str) -> GaugeGroup:
    """Factory function to get gauge group instance."""
    groups = {"U1": U1, "U2": U2, "SU2": SU2, "SU3": SU3}
    if group_name not in groups:
        raise ValueError(f"Unknown gauge group: {group_name}")
    return groups[group_name]()
