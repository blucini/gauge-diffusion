"""Diffusion model for gauge fields."""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional
from equivariant_layers import GaugeEquivariantScoreNet


class GaugeDiffusion(nn.Module):
    """Score-based diffusion model for gauge field sampling."""

    def __init__(
        self,
        lattice_size: Tuple[int, int],
        in_channels: int = 8,
        num_steps: int = 1000,
        beta_schedule: str = "linear",
        device: str = "cpu",
    ):
        """
        Args:
            lattice_size: (Lx, Ly) lattice dimensions
            in_channels: Number of channels (3 for SU(2) Pauli params)
            num_steps: Number of diffusion steps
            beta_schedule: 'linear' or 'cosine' schedule for variance
            device: 'cpu' or 'cuda'
        """
        super().__init__()
        self.lattice_size = lattice_size
        self.in_channels = in_channels
        self.num_steps = num_steps
        self.device = device

        # Score network
        self.score_net = GaugeEquivariantScoreNet(
            in_channels=in_channels,
            base_channels=32,
            max_channels=128,
            time_embedding_dim=128,
            num_levels=3,
        )

        # Diffusion schedule
        self._setup_schedule(beta_schedule)

    def _setup_schedule(self, schedule_type: str):
        """Setup beta schedule for forward diffusion process."""
        if schedule_type == "linear":
            betas = torch.linspace(1e-4, 2e-2, self.num_steps)
        elif schedule_type == "cosine":
            s = 0.008
            steps = torch.arange(self.num_steps + 1)
            alphas_cumprod = torch.cos(((steps / self.num_steps) + s) / (1 + s) * np.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            betas = torch.clamp(betas, 0.0001, 0.9999)
        else:
            raise ValueError(f"Unknown schedule: {schedule_type}")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])

        # Register as buffers (not learnable parameters)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)

        # Variance schedule
        self.register_buffer(
            "posterior_variance",
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "posterior_log_variance_clipped",
            torch.log(torch.clamp(self.posterior_variance, min=1e-20)),
        )
        self.register_buffer(
            "posterior_mean_coeff1",
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "posterior_mean_coeff2",
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod),
        )

    def q_sample(
        self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward diffusion: add noise to x0 at timestep t.
        q(x_t | x_0) = sqrt(alpha_cumprod_t) * x_0 + sqrt(1 - alpha_cumprod_t) * noise
        """
        if noise is None:
            noise = torch.randn_like(x0)

        sqrt_alphas_cumprod_t = self._extract(self.alphas_cumprod, t, x0.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            1.0 - self.alphas_cumprod, t, x0.shape
        )

        x_t = sqrt_alphas_cumprod_t * x0 + sqrt_one_minus_alphas_cumprod_t * noise
        return x_t, noise

    def predict_start_from_noise(
        self, x_t: torch.Tensor, t: torch.Tensor, noise_pred: torch.Tensor
    ) -> torch.Tensor:
        """Predict x_0 from x_t and noise prediction."""
        sqrt_alphas_cumprod_t = self._extract(self.alphas_cumprod, t, x_t.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            1.0 - self.alphas_cumprod, t, x_t.shape
        )
        return (x_t - sqrt_one_minus_alphas_cumprod_t * noise_pred) / sqrt_alphas_cumprod_t

    def score_to_noise(
        self, x_t: torch.Tensor, t: torch.Tensor, score: torch.Tensor
    ) -> torch.Tensor:
        """Convert score (gradient of log-likelihood) to noise estimate."""
        # score = -noise / sqrt(1 - alpha_cumprod)
        # => noise = -score * sqrt(1 - alpha_cumprod)
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            1.0 - self.alphas_cumprod, t, x_t.shape
        )
        return -score * sqrt_one_minus_alphas_cumprod_t

    def q_posterior(
        self, x_0: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Posterior mean and variance: p(x_{t-1} | x_t, x_0)."""
        mean = (
            self._extract(self.posterior_mean_coeff1, t, x_t.shape) * x_0
            + self._extract(self.posterior_mean_coeff2, t, x_t.shape) * x_t
        )
        var = self._extract(self.posterior_variance, t, x_t.shape)
        log_var = self._extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return mean, var, log_var

    def p_mean_variance(
        self, x_t: torch.Tensor, t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Model prediction of mean and variance for reverse process."""
        score = self.score_net(x_t, t)
        noise_pred = self.score_to_noise(x_t, t, score)

        x_0_pred = self.predict_start_from_noise(x_t, t, noise_pred)
        x_0_pred = torch.clamp(x_0_pred, -1.0, 1.0)  # Clip to valid range

        posterior_mean, posterior_var, posterior_log_var = self.q_posterior(
            x_0_pred, x_t, t
        )

        return posterior_mean, posterior_var, posterior_log_var

    def p_sample(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Single reverse diffusion step."""
        mean, _, log_var = self.p_mean_variance(x_t, t)
        noise = torch.randn_like(x_t)
        if t[0] > 0:
            noise = noise * torch.exp(0.5 * log_var)
        else:
            noise = 0
        return mean + noise

    def p_sample_loop(self, shape: Tuple[int, ...], num_steps: int = None) -> torch.Tensor:
        """Generate samples via reverse diffusion."""
        if num_steps is None:
            num_steps = self.num_steps

        device = self.betas.device
        img = torch.randn(shape, device=device)

        for t_idx in range(num_steps - 1, -1, -1):
            t = torch.full((shape[0],), t_idx, dtype=torch.long, device=device)
            img = self.p_sample(img, t)

        return img

    def loss_simple(
        self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None
    ) -> torch.Tensor:
        """Simple MSE loss between predicted and true noise."""
        if noise is None:
            noise = torch.randn_like(x0)

        # Reshape flattened vector to spatial dimensions
        batch_size = x0.shape[0]
        if x0.dim() == 2:
            # Reshape (batch, 2*Lx*Ly*4) -> (batch, 8, Lx, Ly) for 2 links * 4 params
            config_size = x0.shape[1]
            num_links = config_size // 4  # 4 params per link (Pauli + norm)
            num_sites = num_links // 2  # 2 links per site
            Lx = Ly = int(np.sqrt(num_sites))
            x0_reshaped = x0.reshape(batch_size, 8, Lx, Ly)
            noise = noise.reshape(batch_size, 8, Lx, Ly)
        else:
            x0_reshaped = x0

        x_t, noise_true = self.q_sample(x0_reshaped, t, noise)
        score_pred = self.score_net(x_t, t)
        noise_pred = self.score_to_noise(x_t, t, score_pred)

        loss = torch.mean((noise_pred - noise_true) ** 2)
        return loss

    @staticmethod
    def _extract(
        a: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int, ...]
    ) -> torch.Tensor:
        """Extract value at index t and broadcast to x_shape."""
        batch_size = t.shape[0]
        out = a.gather(-1, t.cpu())
        return out.reshape(batch_size, *([1] * (len(x_shape) - 1))).to(t.device)


class DiffusionTrainer(nn.Module):
    """Trainer for diffusion model."""

    def __init__(self, diffusion: GaugeDiffusion, learning_rate: float = 1e-4):
        super().__init__()
        self.diffusion = diffusion
        self.optimizer = torch.optim.Adam(diffusion.parameters(), lr=learning_rate)
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, step_size=10, gamma=0.9
        )

    def train_step(self, batch: torch.Tensor) -> float:
        """Single training step."""
        batch_size = batch.shape[0]
        t = torch.randint(0, self.diffusion.num_steps, (batch_size,))

        loss = self.diffusion.loss_simple(batch, t)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.diffusion.parameters(), 1.0)
        self.optimizer.step()

        return loss.item()

    def train_epoch(self, dataloader, num_epochs: int = 1):
        """Train for multiple epochs."""
        self.diffusion.train()
        losses = []

        for epoch in range(num_epochs):
            epoch_loss = 0
            for batch_idx, batch in enumerate(dataloader):
                loss = self.train_step(batch)
                epoch_loss += loss
                if batch_idx % 10 == 0:
                    print(f"Epoch {epoch}, Batch {batch_idx}, Loss: {loss:.6f}")

            avg_loss = epoch_loss / len(dataloader)
            losses.append(avg_loss)
            self.scheduler.step()
            print(f"Epoch {epoch} average loss: {avg_loss:.6f}")

        return losses
