"""Traditional Monte Carlo sampler for comparison."""

import torch
import numpy as np
from typing import List, Tuple, Optional, Callable


class MonteCarloSampler:
    """Hybrid Monte Carlo and Langevin sampler for gauge fields."""

    def __init__(
        self,
        action_fn: Callable[[torch.Tensor], torch.Tensor],
        beta: float = 2.0,
        epsilon: float = 0.1,
    ):
        """
        Args:
            action_fn: Function S(config) -> scalar
            beta: Inverse coupling
            epsilon: Step size for Langevin
        """
        self.action_fn = action_fn
        self.beta = beta
        self.epsilon = epsilon

    def metropolis_langevin_step(
        self,
        x_current: torch.Tensor,
        gradient_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, bool]:
        """
        Single Metropolis-Langevin step.

        Proposal: x_prop = x_curr + (eps/2) * grad S + sqrt(eps) * N(0,1)
        """
        # Numerically compute gradient if not provided
        if gradient_fn is None:
            delta = 1e-5
            grad = torch.zeros_like(x_current)
            for i in range(x_current.shape[0]):
                for j in range(x_current.shape[1]):
                    x_plus = x_current.clone()
                    x_plus[i, j] += delta
                    x_minus = x_current.clone()
                    x_minus[i, j] -= delta
                    grad[i, j] = (self.action_fn(x_plus) - self.action_fn(x_minus)) / (
                        2 * delta
                    )
        else:
            grad = gradient_fn(x_current)

        # Langevin proposal
        noise = torch.randn_like(x_current)
        x_proposed = (
            x_current + (self.epsilon / 2.0) * grad + np.sqrt(self.epsilon) * noise
        )

        # Metropolis acceptance
        S_current = self.action_fn(x_current)
        S_proposed = self.action_fn(x_proposed)

        log_accept_prob = -self.beta * (S_proposed - S_current)
        accept = np.log(np.random.uniform()) < log_accept_prob

        return (x_proposed if accept else x_current), accept

    def sample(
        self,
        x_init: torch.Tensor,
        num_steps: int = 100,
        save_interval: int = 1,
        gradient_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> Tuple[List[torch.Tensor], List[float]]:
        """
        Generate samples via Metropolis-Langevin.

        Args:
            x_init: Initial configuration
            num_steps: Number of steps
            save_interval: Save every nth step
            gradient_fn: Function to compute gradient

        Returns:
            (list of samples, acceptance rates per interval)
        """
        samples = [x_init.detach().clone()]
        acceptance_rates = []

        x_current = x_init.detach().clone()
        accepts = 0

        for step in range(num_steps):
            x_new, accepted = self.metropolis_langevin_step(x_current, gradient_fn)
            x_current = x_new

            if accepted:
                accepts += 1

            if (step + 1) % save_interval == 0:
                samples.append(x_current.detach().clone())
                acceptance_rate = accepts / (step + 1)
                acceptance_rates.append(acceptance_rate)

        return samples, acceptance_rates


class AnnealedLangevinDynamicsClassical:
    """Classical annealed Langevin dynamics (no Metropolis correction)."""

    def __init__(
        self,
        action_fn: Callable[[torch.Tensor], torch.Tensor],
        epsilon: float = 0.1,
        num_stages: int = 10,
    ):
        """
        Args:
            action_fn: Function S(config) -> scalar
            epsilon: Initial step size
            num_stages: Number of annealing stages
        """
        self.action_fn = action_fn
        self.epsilon = epsilon
        self.num_stages = num_stages

    def _gradient_action(self, x: torch.Tensor) -> torch.Tensor:
        """Numerically compute gradient of action."""
        delta = 1e-5
        grad = torch.zeros_like(x)

        # Only sample a subset of dimensions for efficiency
        sample_dims = min(x.numel(), 100)
        indices = np.random.choice(x.numel(), sample_dims, replace=False)

        for idx in indices:
            x_plus = x.clone()
            x_plus.view(-1)[idx] += delta
            x_minus = x.clone()
            x_minus.view(-1)[idx] -= delta
            grad.view(-1)[idx] = (
                self.action_fn(x_plus) - self.action_fn(x_minus)
            ) / (2 * delta)

        return grad

    def sample(
        self,
        x_init: torch.Tensor,
        steps_per_stage: int = 100,
    ) -> torch.Tensor:
        """
        Sample using annealed Langevin dynamics.

        Args:
            x_init: Initial configuration
            steps_per_stage: Steps per annealing stage

        Returns:
            Final sample
        """
        x = x_init.detach().clone()

        for stage in range(self.num_stages):
            # Temperature schedule: starts high, decreases
            temperature = 1.0 / (stage + 1)
            step_size = self.epsilon * temperature

            print(f"Stage {stage + 1}/{self.num_stages}, temp={temperature:.4f}")

            for step in range(steps_per_stage):
                grad = self._gradient_action(x)
                noise = torch.randn_like(x)
                x = x + (step_size / 2.0) * grad + np.sqrt(step_size) * noise

        return x


class TraditionalMonteCarlo:
    """Traditional single-link/single-site update Monte Carlo."""

    def __init__(
        self,
        action_fn: Callable[[torch.Tensor], torch.Tensor],
        beta: float = 2.0,
        delta_width: float = 0.5,
    ):
        """
        Args:
            action_fn: Function S(config) -> scalar
            beta: Inverse coupling
            delta_width: Width of uniform proposal
        """
        self.action_fn = action_fn
        self.beta = beta
        self.delta_width = delta_width

    def local_update(
        self, x: torch.Tensor, update_fraction: float = 0.1
    ) -> Tuple[torch.Tensor, float]:
        """
        Update a fraction of degrees of freedom locally.

        Args:
            x: Configuration
            update_fraction: Fraction of DOFs to update

        Returns:
            (Updated configuration, acceptance rate)
        """
        x_new = x.clone()
        num_to_update = max(1, int(x.numel() * update_fraction))
        indices = np.random.choice(x.numel(), num_to_update, replace=False)

        accepts = 0
        for idx in indices:
            # Propose random change
            old_val = x_new.view(-1)[idx].item()
            delta = np.random.uniform(-self.delta_width, self.delta_width)
            x_new.view(-1)[idx] = old_val + delta

            # Metropolis step
            dS = self.action_fn(x_new) - self.action_fn(x)
            if np.log(np.random.uniform()) < -self.beta * dS:
                accepts += 1
            else:
                x_new.view(-1)[idx] = old_val

        return x_new, accepts / num_to_update

    def sample(
        self,
        x_init: torch.Tensor,
        num_steps: int = 100,
        update_fraction: float = 0.1,
    ) -> Tuple[List[torch.Tensor], List[float]]:
        """
        Generate samples via local updates.

        Args:
            x_init: Initial configuration
            num_steps: Number of sweeps
            update_fraction: Fraction of DOFs per sweep

        Returns:
            (list of samples, acceptance rates)
        """
        samples = [x_init.detach().clone()]
        acceptance_rates = []

        x_current = x_init.detach().clone()

        for step in range(num_steps):
            x_new, acc_rate = self.local_update(x_current, update_fraction)
            x_current = x_new
            samples.append(x_current.detach().clone())
            acceptance_rates.append(acc_rate)

            if (step + 1) % 10 == 0:
                print(f"Step {step + 1}/{num_steps}, acceptance rate: {acc_rate:.4f}")

        return samples, acceptance_rates
