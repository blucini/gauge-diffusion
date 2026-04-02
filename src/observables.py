"""Observables measurement for lattice gauge theory."""

import torch
import numpy as np
from typing import List, Tuple, Optional


class Observables:
    """Measure physical observables from gauge field configurations."""

    @staticmethod
    def lattice_to_matrices(
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert flattened gauge field to link matrices.

        Args:
            x: Tensor of shape (batch, 3*2*Lx*Ly) with Pauli parameters

        Returns:
            U0: (batch, Lx, Ly, 2, 2) temporal links
            U1: (batch, Lx, Ly, 2, 2) spatial links
        """
        batch_size = x.shape[0]

        # Infer lattice size from remaining dimensions
        total_params = x.shape[1]
        num_sites = total_params // 6  # 3 params per link, 2 links per site
        Lx = Ly = int(np.sqrt(num_sites))

        # Reshape: (batch, 2*Lx*Ly, 3)
        x = x.reshape(batch_size, 2 * Lx * Ly, 3)

        # Reconstruct SU(2) matrices from Pauli decomposition
        # U = a0 * I + i * (a1*sigma1 + a2*sigma2 + a3*sigma3)
        sigma1 = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex64)
        sigma2 = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex64)
        sigma3 = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex64)

        U = []
        for link_idx in range(2 * Lx * Ly):
            a1, a2, a3 = x[:, link_idx, :].T
            # First param is normalization (implicit a0)
            a0 = torch.sqrt(torch.clamp(1.0 - a1**2 - a2**2 - a3**2, min=0))

            matrix = (
                a0[:, None, None] * torch.eye(2, dtype=torch.complex64)
                + 1j * (a1[:, None, None] * sigma1 + a2[:, None, None] * sigma2 + a3[:, None, None] * sigma3)
            )
            U.append(matrix)

        # Reshape to (batch, 2, Lx, Ly, 2, 2)
        U = torch.stack(U, dim=1)  # (batch, 2*Lx*Ly, 2, 2)
        U = U.reshape(batch_size, 2, Lx, Ly, 2, 2)

        return U[:, 0], U[:, 1]  # U0 (temporal), U1 (spatial)

    @staticmethod
    def plaquette(
        U0: torch.Tensor, U1: torch.Tensor, x: int, y: int
    ) -> torch.Tensor:
        """
        Calculate single plaquette: U0(x,y) @ U1(x+1,y) @ U0(x,y+1)^dag @ U1(x,y)^dag

        Args:
            U0, U1: Link matrices
            x, y: Position

        Returns:
            Plaquette matrix (2, 2)
        """
        Lx, Ly = U0.shape[1], U0.shape[2]
        x, y = x % Lx, y % Ly

        u0 = U0[x, y]
        u1 = U1[(x + 1) % Lx, y]
        u0_dag = U0[x, (y + 1) % Ly].conj().T
        u1_dag = U1[x, y].conj().T

        return u0 @ u1 @ u0_dag @ u1_dag

    @staticmethod
    def wilson_loop(
        U1: torch.Tensor, x: int, y: int, width: int, height: int
    ) -> torch.complex64:
        """
        Calculate Wilson loop (spatial).

        Args:
            U1: Spatial link matrices (Lx, Ly, 2, 2)
            x, y: Starting position
            width, height: Loop dimensions

        Returns:
            Trace of Wilson loop (complex)
        """
        Lx, Ly = U1.shape[0], U1.shape[1]

        # Product around loop
        prod = torch.eye(2, dtype=torch.complex64)

        # Right
        for i in range(width):
            prod = prod @ U1[(x + i) % Lx, y]
        # Up
        for j in range(height):
            prod = prod @ U1[(x + width) % Lx, (y + j) % Ly]
        # Left
        for i in range(width):
            prod = prod @ U1[(x + width - 1 - i) % Lx, (y + height) % Ly].conj().T
        # Down
        for j in range(height):
            prod = prod @ U1[x, (y + height - 1 - j) % Ly].conj().T

        return torch.trace(prod).real

    @staticmethod
    def average_plaquette(U0: torch.Tensor, U1: torch.Tensor) -> torch.Tensor:
        """
        Calculate average plaquette over all sites.

        Args:
            U0, U1: Link matrices (batch, Lx, Ly, 2, 2)

        Returns:
            Average plaquette (batch,)
        """
        batch_size, Lx, Ly = U0.shape[0], U0.shape[1], U0.shape[2]
        total = torch.zeros(batch_size, dtype=torch.float32)

        for x in range(Lx):
            for y in range(Ly):
                u0 = U0[:, x, y]
                u1_right = U1[:, (x + 1) % Lx, y]
                u0_up = U0[:, x, (y + 1) % Ly]
                u1 = U1[:, x, y]

                plaq = u0 @ u1_right @ u0_up.conj().transpose(-2, -1) @ u1.conj().transpose(-2, -1)
                trace = torch.trace(plaq).real
                total += trace / 2.0

        return total / (Lx * Ly)

    @staticmethod
    def wilson_loop_expectation(
        U1: torch.Tensor, widths: List[int], heights: List[int] = None
    ) -> dict:
        """
        Calculate expectation values of Wilson loops.

        Args:
            U1: Spatial link matrices (batch, Lx, Ly, 2, 2)
            widths: List of widths to measure
            heights: List of heights (default: same as widths)

        Returns:
            Dictionary with Wilson loop measurements
        """
        if heights is None:
            heights = widths

        batch_size, Lx, Ly = U1.shape[0], U1.shape[1], U1.shape[2]
        results = {}

        for w, h in zip(widths, heights):
            total = torch.zeros(batch_size)

            for x in range(Lx):
                for y in range(Ly):
                    # Calculate loop
                    prod = torch.eye(2, dtype=torch.complex64)

                    # Right
                    for i in range(min(w, Lx)):
                        prod = prod @ U1[:, (x + i) % Lx, y]
                    # Up
                    for j in range(min(h, Ly)):
                        prod = prod @ U1[:, (x + min(w, Lx)) % Lx, (y + j) % Ly]
                    # Left
                    for i in range(min(w, Lx)):
                        prod = prod @ U1[:, (x + min(w, Lx) - 1 - i) % Lx, (y + min(h, Ly)) % Ly].conj().transpose(-2, -1)
                    # Down
                    for j in range(min(h, Ly)):
                        prod = prod @ U1[:, x, (y + min(h, Ly) - 1 - j) % Ly].conj().transpose(-2, -1)

                    trace = torch.diagonal(prod, dim1=-2, dim2=-1).sum(dim=-1).real
                    total += trace / 2.0

            results[f"W({w},{h})"] = total / (Lx * Ly)

        return results

    @staticmethod
    def topological_susceptibility(U0: torch.Tensor, U1: torch.Tensor) -> torch.Tensor:
        """
        Estimate topological susceptibility from plaquette phases.

        chi_t = <Q^2> where Q = sum of plaquette phases / 2*pi

        Args:
            U0, U1: Link matrices

        Returns:
            Topological susceptibility (batch,)
        """
        batch_size, Lx, Ly = U0.shape[0], U0.shape[1], U0.shape[2]

        charges = torch.zeros(batch_size)

        for x in range(Lx):
            for y in range(Ly):
                u0 = U0[:, x, y]
                u1_right = U1[:, (x + 1) % Lx, y]
                u0_up = U0[:, x, (y + 1) % Ly]
                u1 = U1[:, x, y]

                plaq = u0 @ u1_right @ u0_up.conj().transpose(-2, -1) @ u1.conj().transpose(-2, -1)
                trace = torch.trace(plaq).real
                phase = torch.angle(trace)
                charges += phase / (2 * np.pi)

        # Topological susceptibility
        charge_squared = (charges / (Lx * Ly)) ** 2
        return charge_squared

    @staticmethod
    def action_energy(U0: torch.Tensor, U1: torch.Tensor, beta: float = 2.0) -> torch.Tensor:
        """
        Calculate lattice action S = sum of -beta * Tr(plaquette).

        Args:
            U0, U1: Link matrices
            beta: Coupling constant

        Returns:
            Action per site (batch,)
        """
        batch_size, Lx, Ly = U0.shape[0], U0.shape[1], U0.shape[2]

        action = torch.zeros(batch_size)

        for x in range(Lx):
            for y in range(Ly):
                u0 = U0[:, x, y]
                u1_right = U1[:, (x + 1) % Lx, y]
                u0_up = U0[:, x, (y + 1) % Ly]
                u1 = U1[:, x, y]

                plaq = u0 @ u1_right @ u0_up.conj().transpose(-2, -1) @ u1.conj().transpose(-2, -1)
                trace = torch.trace(plaq).real
                action += -beta * trace

        return action / (Lx * Ly)

    @staticmethod
    def measure_all(
        x: torch.Tensor,
        beta: float = 2.0,
        wilson_widths: List[int] = None,
    ) -> dict:
        """
        Measure all observables from configuration.

        Args:
            x: Configuration tensor
            beta: Coupling constant
            wilson_widths: Wilson loop widths to measure

        Returns:
            Dictionary of all measurements
        """
        if wilson_widths is None:
            wilson_widths = [1, 2, 3]

        U0, U1 = Observables.lattice_to_matrices(x)
        batch_size = U0.shape[0]

        measurements = {
            "plaquette": Observables.average_plaquette(U0, U1),
            "action": Observables.action_energy(U0, U1, beta),
            "topological_charge": Observables.topological_susceptibility(U0, U1),
        }

        # Wilson loops
        wilson_exp = Observables.wilson_loop_expectation(U1, wilson_widths)
        measurements.update(wilson_exp)

        return measurements
