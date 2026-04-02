"""Lattice data structure and gauge field operations."""

import numpy as np
from typing import Tuple, Optional
from gauge_groups import GaugeGroup, SU2


class Lattice:
    """2D square lattice with gauge fields on links."""

    def __init__(
        self,
        size: Tuple[int, int],
        gauge_group: GaugeGroup,
        beta: float = 2.0,
        dtype: type = complex,
    ):
        """
        Initialize lattice with gauge fields.

        Args:
            size: (Lx, Ly) lattice dimensions
            gauge_group: Gauge group instance
            beta: Coupling constant (inverse temperature)
            dtype: Data type for gauge fields
        """
        self.Lx, self.Ly = size
        self.gauge_group = gauge_group
        self.beta = beta
        self.dtype = dtype

        # Initialize gauge fields: U[mu][x,y] for mu=0,1 (time, space)
        # Using link variables where U[mu] at (x,y) points from (x,y) to (x+mu,y)
        dim_matrices = 2  # 2x2 for SU(2)
        self.U = {}
        for mu in range(2):
            self.U[mu] = np.zeros(
                (self.Lx, self.Ly, dim_matrices, dim_matrices), dtype=dtype
            )
            # Initialize with identity
            for x in range(self.Lx):
                for y in range(self.Ly):
                    self.U[mu][x, y] = gauge_group.identity()

    def get_link(self, x: int, y: int, mu: int) -> np.ndarray:
        """Get link variable U_mu(x,y)."""
        x = x % self.Lx  # PBC
        y = y % self.Ly
        return self.U[mu][x, y]

    def set_link(self, x: int, y: int, mu: int, value: np.ndarray):
        """Set link variable U_mu(x,y)."""
        x = x % self.Lx
        y = y % self.Ly
        self.U[mu][x, y] = value

    def plaquette(self, x: int, y: int, mu: int, nu: int) -> np.ndarray:
        """
        Calculate plaquette: U_mu(x) * U_nu(x+mu) * U_mu(x+nu)^dag * U_nu(x)^dag

        Args:
            mu, nu: Direction indices (0=t, 1=x for 2D)

        Returns:
            Plaquette matrix
        """
        x, y = x % self.Lx, y % self.Ly
        dx = 1 if mu == 0 else 0
        dy = 1 if mu == 1 else 0

        u1 = self.get_link(x, y, mu)
        u2 = self.get_link(x + dx, y + dy, nu)
        u3_dag = self.get_link(x, y, nu).conj().T
        u4_dag = self.get_link(x, y, mu).conj().T

        return u1 @ u2 @ u3_dag @ u4_dag

    def wilson_loop(self, x: int, y: int, width: int, height: int) -> complex:
        """
        Calculate Wilson loop of given size.

        Returns trace of product of links around loop.
        """
        # Start at (x,y), go right 'width' steps, up 'height' steps, back, down
        prod = np.eye(2, dtype=complex)

        # Right
        for i in range(width):
            prod = prod @ self.get_link(x + i, y, 1)  # Spatial links
        # Up
        for j in range(height):
            prod = prod @ self.get_link(x + width, y + j, 0)  # Temporal links
        # Left
        for i in range(width):
            prod = prod @ self.get_link(x + width - 1 - i, y + height, 1).conj().T
        # Down
        for j in range(height):
            prod = prod @ self.get_link(x, y + height - 1 - j, 0).conj().T

        return np.trace(prod).real

    def average_plaquette(self) -> float:
        """Calculate average plaquette value (gauge invariant observable)."""
        total = 0
        for x in range(self.Lx):
            for y in range(self.Ly):
                plaq = self.plaquette(x, y, 0, 1)
                total += np.trace(plaq).real

        return total / (self.Lx * self.Ly)

    def topological_charge(self) -> float:
        """
        Estimate topological charge.
        For 2D: Q = (1/2pi) * sum of plaquette phases.
        """
        total = 0
        for x in range(self.Lx):
            for y in range(self.Ly):
                plaq = self.plaquette(x, y, 0, 1)
                # Phase of the plaquette
                trace = np.trace(plaq)
                phase = np.angle(trace)
                total += phase

        return total / (2 * np.pi)

    def to_vector(self) -> np.ndarray:
        """Flatten gauge field to vector (for ML model)."""
        # Real parameterization: SU(2) has 3 parameters (Pauli matrices)
        vectors = []
        for mu in range(2):
            for x in range(self.Lx):
                for y in range(self.Ly):
                    matrix = self.U[mu][x, y]
                    # Decompose as U = a0 * I + ia * sigma, where sigma are Pauli matrices
                    # Extract Pauli components
                    trace = np.trace(matrix).real / 2
                    a1 = np.trace(matrix @ np.array([[0, 1], [1, 0]])).real / 2
                    a2 = np.trace(matrix @ np.array([[0, -1j], [1j, 0]])).real / 2
                    a3 = np.trace(matrix @ np.array([[1, 0], [0, -1]])).real / 2
                    vectors.append([trace, a1, a2, a3])

        return np.array(vectors).flatten()

    def from_vector(self, vec: np.ndarray):
        """Reconstruct gauge field from vector."""
        idx = 0
        for mu in range(2):
            for x in range(self.Lx):
                for y in range(self.Ly):
                    trace, a1, a2, a3 = vec[idx : idx + 4]
                    idx += 4

                    # Reconstruct: U = (trace) * I + i*(a1*sigma1 + a2*sigma2 + a3*sigma3)
                    sigma1 = np.array([[0, 1], [1, 0]], dtype=complex)
                    sigma2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
                    sigma3 = np.array([[1, 0], [0, -1]], dtype=complex)

                    matrix = (
                        trace * np.eye(2, dtype=complex)
                        + 1j * (a1 * sigma1 + a2 * sigma2 + a3 * sigma3)
                    )
                    self.U[mu][x, y] = self.gauge_group.project_to_group(matrix)

    def copy(self) -> "Lattice":
        """Deep copy of lattice."""
        new_lattice = Lattice(
            (self.Lx, self.Ly), self.gauge_group, self.beta, self.dtype
        )
        for mu in range(2):
            new_lattice.U[mu] = self.U[mu].copy()
        return new_lattice

    def metropolis_update(self, x: int, y: int, mu: int, epsilon: float = 0.1):
        """Perform Metropolis update on link variable."""
        old_U = self.get_link(x, y, mu).copy()

        # Propose: add random perturbation
        # For SU(2), perturb in tangent space
        r = np.random.randn(3) * epsilon
        perturbation = (
            1j * r[0] * np.array([[1, 0], [0, -1]], dtype=complex)
            + 1j * r[1] * np.array([[0, 1], [1, 0]], dtype=complex)
            + 1j * r[2] * np.array([[0, -1j], [1j, 0]], dtype=complex)
        )
        exp_pert = np.eye(2, dtype=complex) + perturbation
        exp_pert = self.gauge_group.project_to_group(exp_pert)

        new_U = exp_pert @ old_U

        # Calculate action difference
        dS = self._action_difference(x, y, mu, old_U, new_U)

        # Metropolis step
        if np.log(np.random.uniform()) < -dS:
            self.set_link(x, y, mu, new_U)

    def _action_difference(
        self, x: int, y: int, mu: int, old_U: np.ndarray, new_U: np.ndarray
    ) -> float:
        """Calculate action difference when changing link at (x,y,mu)."""
        dx = 1 if mu == 0 else 0
        dy = 1 if mu == 1 else 0
        nu = 1 - mu  # Other direction

        # Old plaquettes
        plaq_old_1 = self.plaquette(x, y, mu, nu)
        plaq_old_2 = self.plaquette(x - dx, y - dy, mu, nu)

        # Temporarily set new link
        self.set_link(x, y, mu, new_U)

        # New plaquettes
        plaq_new_1 = self.plaquette(x, y, mu, nu)
        plaq_new_2 = self.plaquette(x - dx, y - dy, mu, nu)

        # Restore old link
        self.set_link(x, y, mu, old_U)

        # Action difference: S = -beta * Tr(U_p + U_p^dag) / 2
        dS = -self.beta * (
            np.trace(plaq_new_1 + plaq_new_1.conj().T).real
            - np.trace(plaq_old_1 + plaq_old_1.conj().T).real
            + np.trace(plaq_new_2 + plaq_new_2.conj().T).real
            - np.trace(plaq_old_2 + plaq_old_2.conj().T).real
        ) / 2

        return dS
