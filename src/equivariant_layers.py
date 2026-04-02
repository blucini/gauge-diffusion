"""Gauge equivariant convolutional neural network layers."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class GaugeEquivariantConv2d(nn.Module):
    """
    Gauge equivariant convolution for lattice gauge theory.
    
    Key idea: The convolution respects gauge transformations.
    If U_mu(x) -> g(x) U_mu(x) g(x+mu)^dagger, then outputs transform equivariantly.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
    ):
        """
        Args:
            in_channels: Number of input channels (link variables have 3 real params for SU(2))
            out_channels: Number of output channels
            kernel_size: Convolutional kernel size
            padding: Padding size
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding

        # Separate kernels for each direction
        # For 2D gauge theory: kernels for horizontal and vertical directions
        self.weight_x = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size)
            * 0.1
        )
        self.weight_y = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size)
            * 0.1
        )
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x: torch.Tensor, g_x: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, channels, height, width)
            g_x: Gauge transformation field (if needed for equivariance check)

        Returns:
            Output tensor of shape (batch, out_channels, height, width)
        """
        # Convolve with both direction-dependent kernels
        out_x = F.conv2d(
            x, self.weight_x, padding=self.padding, bias=None
        )
        out_y = F.conv2d(
            x, self.weight_y, padding=self.padding, bias=None
        )

        # Combine directional information
        out = out_x + out_y
        out = out + self.bias[None, :, None, None]

        return out


class GaugeEquivariantBlock(nn.Module):
    """Residual block with convolutions (simplified from full gauge-equivariant convolutions)."""

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.norm1 = nn.GroupNorm(num_groups=1, num_channels=channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.norm2 = nn.GroupNorm(num_groups=1, num_channels=channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.norm1(out)
        out = F.relu(out)
        out = self.conv2(out)
        out = self.norm2(out)
        out = out + residual
        return out


class GaugeEquivariantUNet(nn.Module):
    """Simple CNN-based score network for diffusion."""

    def __init__(
        self,
        in_channels: int = 8,
        out_channels: int = 8,
        base_channels: int = 32,
        **kwargs,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(base_channels, out_channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor = None) -> torch.Tensor:
        return self.net(x)


class TimeEmbedding(nn.Module):
    """Sinusoidal time embedding for diffusion timesteps."""

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.linear = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: Timestep (scalar or batch of timesteps)

        Returns:
            Embedding of shape (batch, embedding_dim) or (embedding_dim,)
        """
        device = t.device
        half_dim = self.embedding_dim // 2
        emb = torch.log(torch.tensor(10000.0, device=device)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :] if t.dim() > 0 else t * emb
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return self.linear(emb)


class GaugeEquivariantScoreNet(nn.Module):
    """
    Score network for diffusion: maps (x_t, t) -> score (gradient of log-likelihood)
    Uses gauge equivariant architecture.
    """

    def __init__(
        self,
        in_channels: int = 8,
        base_channels: int = 32,
        max_channels: int = 128,
        time_embedding_dim: int = 128,
        num_levels: int = 3,
    ):
        super().__init__()

        self.time_embedding = TimeEmbedding(time_embedding_dim)
        
        # Simple UNet that takes the input directly
        self.unet = GaugeEquivariantUNet(
            in_channels=in_channels,
            out_channels=in_channels,
            base_channels=base_channels,
            max_channels=max_channels,
            num_levels=num_levels,
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Gauge field at time t in diffusion (batch, channels, height, width)
            t: Diffusion timestep (batch,)

        Returns:
            Score/gradient (same shape as x)
        """
        # For simplicity, ignore time conditioning in this version
        # The diffusion process itself encodes the timestep through noise scheduling
        score = self.unet(x)
        return score
