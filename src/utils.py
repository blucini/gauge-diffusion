"""Utility functions."""

import torch
import numpy as np
from typing import Tuple


def lattice_size_from_tensor(x: torch.Tensor) -> Tuple[int, int]:
    """Infer lattice size from flattened configuration tensor."""
    # x shape: (batch, 3*2*Lx*Ly) for SU(2)
    total_params = x.shape[-1]
    num_sites = total_params // 6  # 3 params per link, 2 directions per site
    Lx = Ly = int(np.sqrt(num_sites))
    return Lx, Ly


def tensor_to_field(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert flattened tensor to field matrices."""
    batch_size = x.shape[0] if x.dim() > 1 else 1
    if x.dim() == 1:
        x = x.unsqueeze(0)

    Lx, Ly = lattice_size_from_tensor(x)

    # Reshape to (batch, 2, Lx, Ly, 3)
    x = x.reshape(batch_size, 2, Lx, Ly, 3)

    # Build matrices from Pauli decomposition
    sigma1 = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex64)
    sigma2 = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex64)
    sigma3 = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex64)

    U0 = torch.zeros(batch_size, Lx, Ly, 2, 2, dtype=torch.complex64)
    U1 = torch.zeros(batch_size, Lx, Ly, 2, 2, dtype=torch.complex64)

    for mu, U in enumerate([U0, U1]):
        for i in range(Lx):
            for j in range(Ly):
                a1, a2, a3 = x[:, mu, i, j, :].T
                a0 = torch.sqrt(torch.clamp(1.0 - a1**2 - a2**2 - a3**2, min=0))

                matrix = (
                    a0[:, None, None] * torch.eye(2, dtype=torch.complex64)
                    + 1j
                    * (
                        a1[:, None, None] * sigma1
                        + a2[:, None, None] * sigma2
                        + a3[:, None, None] * sigma3
                    )
                )
                U[:, i, j] = matrix

    return U0, U1


def field_to_tensor(U0: torch.Tensor, U1: torch.Tensor) -> torch.Tensor:
    """Convert field matrices back to flattened tensor."""
    batch_size, Lx, Ly = U0.shape[0], U0.shape[1], U0.shape[2]

    # Extract Pauli decomposition
    x = torch.zeros(batch_size, 2, Lx, Ly, 3)

    sigma1 = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex64)
    sigma2 = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex64)
    sigma3 = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex64)

    for mu, U in enumerate([U0, U1]):
        for i in range(Lx):
            for j in range(Ly):
                matrix = U[:, i, j]
                a1 = (matrix @ sigma1).diagonal().sum(dim=-1).real / 2
                a2 = (matrix @ sigma2).diagonal().sum(dim=-1).real / 2
                a3 = (matrix @ sigma3).diagonal().sum(dim=-1).real / 2
                x[:, mu, i, j, :] = torch.stack([a1, a2, a3], dim=-1)

    return x.reshape(batch_size, -1)


def compute_numerical_gradient(
    fn, x: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    """Compute numerical gradient using finite differences."""
    grad = torch.zeros_like(x)
    for i in range(x.numel()):
        x_plus = x.clone()
        x_plus.view(-1)[i] += eps
        x_minus = x.clone()
        x_minus.view(-1)[i] -= eps
        grad.view(-1)[i] = (fn(x_plus) - fn(x_minus)) / (2 * eps)
    return grad


def acceptance_rate(accepts: int, total: int) -> float:
    """Compute acceptance rate."""
    return accepts / max(total, 1)


def estimate_autocorr(samples: np.ndarray, max_lag: int = 100) -> float:
    """
    Estimate autocorrelation time.

    Args:
        samples: Time series of samples (shape: (num_samples,) or (num_samples, ...))
        max_lag: Maximum lag to check

    Returns:
        Autocorrelation time
    """
    # Flatten to 1D
    samples = samples.reshape(samples.shape[0], -1).mean(axis=1)

    # Normalize
    mean = np.mean(samples)
    var = np.var(samples)
    samples = (samples - mean) / np.sqrt(var + 1e-8)

    # Compute autocorrelation
    acf = np.correlate(samples, samples, mode="full")
    acf = acf[len(acf) // 2 :]
    acf = acf / acf[0]

    # Integrated autocorr time
    tau_int = 0.5
    for lag in range(1, min(max_lag, len(acf))):
        if acf[lag] < 0:
            break
        tau_int += acf[lag]

    return tau_int


def compute_plaquette_density(U0: torch.Tensor, U1: torch.Tensor) -> torch.Tensor:
    """Compute plaquette density (positive = confining)."""
    batch_size, Lx, Ly = U0.shape[0], U0.shape[1], U0.shape[2]
    density = torch.zeros(batch_size)

    for x in range(Lx):
        for y in range(Ly):
            u0 = U0[:, x, y]
            u1_right = U1[:, (x + 1) % Lx, y]
            u0_up = U0[:, x, (y + 1) % Ly]
            u1 = U1[:, x, y]

            plaq = (
                u0
                @ u1_right
                @ u0_up.conj().transpose(-2, -1)
                @ u1.conj().transpose(-2, -1)
            )
            trace = torch.trace(plaq).real / 2
            density += trace

    return density / (Lx * Ly)
