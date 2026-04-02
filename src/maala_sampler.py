"""MAALA sampler - Metropolis-adjusted annealed Langevin algorithm."""

import torch
import numpy as np
from typing import List, Tuple, Optional, Callable
from diffusion_model import GaugeDiffusion


class MALASampler:
    """
    Metropolis-Adjusted Langevin Algorithm sampler using diffusion models.

    Combines Langevin dynamics (gradient-based exploration) with Metropolis correction
    (accept/reject step to ensure correct equilibrium distribution).
    """

    def __init__(
        self,
        diffusion: GaugeDiffusion,
        action_fn: Callable[[torch.Tensor], torch.Tensor],
        beta: float = 2.0,
        epsilon: float = 0.1,
        use_annealing: bool = True,
    ):
        """
        Args:
            diffusion: Trained diffusion model for score estimation
            action_fn: Function that computes lattice action S(config)
            beta: Inverse coupling (temperature)
            epsilon: Langevin step size
            use_annealing: Whether to use annealing schedule during sampling
        """
        self.diffusion = diffusion
        self.action_fn = action_fn
        self.beta = beta
        self.epsilon = epsilon
        self.use_annealing = use_annealing

        self.device = next(diffusion.parameters()).device

    def langevin_step(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        step_size: float,
    ) -> torch.Tensor:
        """
        Single Langevin dynamics step.

        x_{t+1} = x_t + (step_size/2) * grad_x log p(x_t|data) + sqrt(step_size) * N(0,1)
                = x_t + (step_size/2) * score(x_t, t) + sqrt(step_size) * N(0,1)
        """
        x_t.requires_grad_(True)

        # Get score from diffusion model
        with torch.enable_grad():
            score = self.diffusion.score_net(x_t, t)

        noise = torch.randn_like(x_t)
        x_next = x_t.detach() + (step_size / 2.0) * score.detach() + np.sqrt(step_size) * noise

        return x_next, score.detach()

    def metropolis_step(
        self,
        x_current: torch.Tensor,
        x_proposed: torch.Tensor,
        score_current: torch.Tensor,
        score_proposed: torch.Tensor,
        step_size: float,
    ) -> Tuple[torch.Tensor, bool]:
        """
        Metropolis acceptance step for MALA.

        Probability of accepting proposal:
        p_accept = min(1, exp(-beta * [S(x_prop) - S(x_curr)] + log_q_ratio))

        where log_q_ratio accounts for asymmetry in proposal distribution.
        """
        # Compute action difference
        S_current = self.action_fn(x_current)
        S_proposed = self.action_fn(x_proposed)
        delta_S = S_proposed - S_current

        # Asymmetry correction (log q ratio)
        # For MALA: this accounts for the drift term in the proposal
        with torch.no_grad():
            drift_current = (step_size / 2.0) * score_current
            drift_proposed = (step_size / 2.0) * score_proposed

            log_q_ratio = (
                -torch.sum((x_proposed - x_current - drift_current) ** 2) / (2 * step_size)
                + torch.sum((x_current - x_proposed - drift_proposed) ** 2) / (2 * step_size)
            )

        # Metropolis criterion
        log_accept_prob = -self.beta * delta_S + log_q_ratio
        accept = torch.log(torch.rand(1, device=self.device)) < log_accept_prob

        return (x_proposed if accept else x_current), accept.item()

    def sample(
        self,
        x_init: torch.Tensor,
        num_steps: int = 100,
        save_interval: int = 1,
        progress_fn: Optional[Callable[[int, float], None]] = None,
    ) -> Tuple[List[torch.Tensor], List[float]]:
        """
        Generate samples using MALA.

        Args:
            x_init: Initial configuration
            num_steps: Number of Langevin steps
            save_interval: Save every nth configuration
            progress_fn: Function to call with (step, acceptance_rate)

        Returns:
            (list of samples, list of acceptance rates)
        """
        samples = [x_init.detach().clone()]
        acceptance_rates = []

        x_current = x_init.detach().clone()
        accepts = 0

        self.diffusion.eval()

        with torch.no_grad():
            for step in range(num_steps):
                # Annealing schedule: temperature increases with step
                if self.use_annealing:
                    annealing_factor = 1.0 + step / (num_steps - 1) * 9.0  # 1 to 10
                else:
                    annealing_factor = 1.0

                # Use diffusion model at intermediate timestep
                t_idx = max(0, int((num_steps - 1 - step) / num_steps * self.diffusion.num_steps))
                t = torch.full((x_current.shape[0],), t_idx, dtype=torch.long, device=self.device)

                # Langevin step with annealed step size
                step_size = self.epsilon / annealing_factor
                x_proposed, score_current = self.langevin_step(x_current, t, step_size)

                # Get score for proposed configuration
                with torch.enable_grad():
                    score_proposed = self.diffusion.score_net(x_proposed, t).detach()

                # Metropolis step
                x_new, accepted = self.metropolis_step(
                    x_current, x_proposed, score_current, score_proposed, step_size
                )

                if accepted:
                    accepts += 1
                    x_current = x_new

                # Track acceptance rate
                acceptance_rate = accepts / (step + 1)

                if (step + 1) % save_interval == 0:
                    samples.append(x_current.detach().clone())
                    acceptance_rates.append(acceptance_rate)

                    if progress_fn is not None:
                        progress_fn(step + 1, acceptance_rate)

        return samples, acceptance_rates

    def sample_batch(
        self,
        batch_size: int,
        spatial_shape: Tuple[int, int],
        num_steps: int = 100,
        num_chains: int = 1,
    ) -> torch.Tensor:
        """
        Sample a batch of independent configurations.

        Args:
            batch_size: Number of samples
            spatial_shape: Lattice shape (Lx, Ly)
            num_steps: Langevin steps per chain
            num_chains: How many independent chains to run

        Returns:
            Tensor of shape (batch_size, 3, Lx, Ly) with gauge field configurations
        """
        samples_batch = []

        for chain_idx in range(num_chains):
            # Initialize with random noise
            x_init = torch.randn(
                batch_size,
                3,
                spatial_shape[0],
                spatial_shape[1],
                device=self.device,
            )

            chain_samples, _ = self.sample(
                x_init, num_steps=num_steps, save_interval=num_steps // 10
            )

            # Keep only the final configuration from each chain
            samples_batch.append(chain_samples[-1])

        # Concatenate samples from all chains
        return torch.cat(samples_batch, dim=0)[:batch_size]


class AnealedLangevinDynamics:
    """Simpler annealed Langevin dynamics without Metropolis correction."""

    def __init__(
        self,
        diffusion: GaugeDiffusion,
        epsilon: float = 0.1,
        num_stages: int = 10,
    ):
        """
        Args:
            diffusion: Trained diffusion model
            epsilon: Initial step size
            num_stages: Number of annealing stages
        """
        self.diffusion = diffusion
        self.epsilon = epsilon
        self.num_stages = num_stages
        self.device = next(diffusion.parameters()).device

    def sample(
        self,
        x_init: torch.Tensor,
        steps_per_stage: int = 100,
    ) -> torch.Tensor:
        """
        Generate samples via annealed Langevin dynamics.

        Each stage uses a different temperature (annealing schedule).
        """
        x = x_init.detach().clone()
        self.diffusion.eval()

        with torch.no_grad():
            for stage in range(self.num_stages):
                # Temperature decreases through stages
                temperature = 1.0 / (stage + 1)
                step_size = self.epsilon * temperature

                # Diffusion timestep: later stages use earlier times (higher noise/temperature)
                t_idx = int((self.num_stages - 1 - stage) / self.num_stages * self.diffusion.num_steps)
                t = torch.full((x.shape[0],), t_idx, dtype=torch.long, device=self.device)

                for _ in range(steps_per_stage):
                    # Score from diffusion model
                    score = self.diffusion.score_net(x, t)

                    # Langevin step
                    noise = torch.randn_like(x)
                    x = x + (step_size / 2.0) * score + np.sqrt(step_size) * noise

        return x
