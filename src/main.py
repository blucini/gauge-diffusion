"""Main entry point for gauge diffusion model."""

import torch
import numpy as np
import argparse
from typing import Tuple
from training import train_diffusion_model, evaluate_model
from observables import Observables
from maala_sampler import MALASampler
from monte_carlo import MonteCarloSampler


def main():
    parser = argparse.ArgumentParser(
        description="Gauge Equivariant Diffusion Models for Lattice Gauge Theory"
    )

    # Model arguments
    parser.add_argument(
        "--lattice-size",
        type=int,
        default=8,
        help="Lattice size (Lx=Ly) [default: 8]",
    )
    parser.add_argument("--beta", type=float, default=2.0, help="Coupling constant [default: 2.0]")

    # Training arguments
    parser.add_argument(
        "--num-training-samples",
        type=int,
        default=100,
        help="Number of training configurations [default: 100]",
    )
    parser.add_argument(
        "--num-epochs", type=int, default=10, help="Training epochs [default: 10]"
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size [default: 16]")
    parser.add_argument(
        "--learning-rate", type=float, default=1e-4, help="Learning rate [default: 1e-4]"
    )

    # Sampling arguments
    parser.add_argument(
        "--num-samples",
        type=int,
        default=50,
        help="Number of samples to generate [default: 50]",
    )
    parser.add_argument(
        "--sampler",
        type=str,
        choices=["mala", "langevin", "mc"],
        default="mala",
        help="Sampler type [default: mala]",
    )
    parser.add_argument(
        "--maala-steps", type=int, default=100, help="MALA/Langevin steps [default: 100]"
    )

    # Hardware arguments
    parser.add_argument(
        "--device", type=str, default="cpu", help="Device: cpu or cuda [default: cpu]"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed [default: 42]")

    args = parser.parse_args()

    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    lattice_size = (args.lattice_size, args.lattice_size)

    print("\n" + "=" * 70)
    print("GAUGE EQUIVARIANT DIFFUSION MODELS FOR LATTICE GAUGE THEORY")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Lattice size: {lattice_size}")
    print(f"  Coupling (beta): {args.beta}")
    print(f"  Device: {args.device}")
    print()

    # Train diffusion model
    diffusion = train_diffusion_model(
        lattice_size=lattice_size,
        beta=args.beta,
        num_training_samples=args.num_training_samples,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=args.device,
    )

    # Evaluate with different samplers
    print("\n" + "=" * 70)
    print("SAMPLING AND EVALUATION")
    print("=" * 70)

    if args.sampler == "mala":
        print(f"\nUsing MALA sampler ({args.maala_steps} steps)...")
        evaluate_mala(diffusion, lattice_size, args.beta, args.maala_steps, args.device)
    elif args.sampler == "langevin":
        print(f"\nUsing Annealed Langevin sampler...")
        evaluate_langevin(diffusion, lattice_size, args.beta, args.maala_steps, args.device)
    elif args.sampler == "mc":
        print(f"\nUsing Traditional Monte Carlo sampler...")
        evaluate_monte_carlo(diffusion, lattice_size, args.beta, args.device)

    print("\n" + "=" * 70)
    print("COMPLETE")
    print("=" * 70)


def evaluate_mala(
    diffusion,
    lattice_size: Tuple[int, int],
    beta: float,
    num_steps: int,
    device: str,
):
    """Evaluate using MALA sampler."""

    def action_fn(x):
        """Compute action for configuration."""
        if x.dim() == 1:
            x = x.unsqueeze(0)
        U0, U1 = Observables.lattice_to_matrices(x)
        return Observables.action_energy(U0, U1, beta=beta)[0]

    sampler = MALASampler(
        diffusion,
        action_fn=action_fn,
        beta=beta,
        epsilon=0.1,
        use_annealing=True,
    )

    # Generate samples
    batch_size = 1
    config_size = 3 * 2 * lattice_size[0] * lattice_size[1]
    x_init = torch.randn(batch_size, config_size, device=device)

    samples, acc_rates = sampler.sample(x_init, num_steps=num_steps, save_interval=5)

    # Measure observables
    print(f"\nFinal acceptance rate: {acc_rates[-1]:.4f}")
    print(f"Generated {len(samples)} configurations")

    # Measure final configs
    final_samples = torch.stack([s.squeeze() for s in samples[-5:]])
    measurements = Observables.measure_all(final_samples, beta=beta)

    print("\nObservables (final 5 configs):")
    for name, value in measurements.items():
        mean_val = value.mean().item() if isinstance(value, torch.Tensor) else value.mean()
        std_val = value.std().item() if isinstance(value, torch.Tensor) else value.std()
        print(f"  {name}: {mean_val:.6f} ± {std_val:.6f}")


def evaluate_langevin(
    diffusion,
    lattice_size: Tuple[int, int],
    beta: float,
    num_steps: int,
    device: str,
):
    """Evaluate using annealed Langevin sampler."""
    from maala_sampler import AnealedLangevinDynamics

    sampler = AnealedLangevinDynamics(
        diffusion,
        epsilon=0.1,
        num_stages=10,
    )

    # Generate sample
    batch_size = 1
    config_size = 3 * 2 * lattice_size[0] * lattice_size[1]
    x_init = torch.randn(batch_size, config_size, device=device)

    sample = sampler.sample(x_init, steps_per_stage=num_steps // 10)

    # Measure observables
    measurements = Observables.measure_all(sample, beta=beta)

    print("\nObservables:")
    for name, value in measurements.items():
        mean_val = value.mean().item() if isinstance(value, torch.Tensor) else value.mean()
        print(f"  {name}: {mean_val:.6f}")


def evaluate_monte_carlo(
    diffusion,
    lattice_size: Tuple[int, int],
    beta: float,
    device: str,
):
    """Evaluate using traditional Monte Carlo (for comparison)."""

    def action_fn(x):
        """Compute action for configuration."""
        if x.dim() == 1:
            x = x.unsqueeze(0)
        U0, U1 = Observables.lattice_to_matrices(x)
        return Observables.action_energy(U0, U1, beta=beta)[0]

    sampler = MonteCarloSampler(
        action_fn=action_fn,
        beta=beta,
        epsilon=0.1,
    )

    # Generate samples
    batch_size = 1
    config_size = 3 * 2 * lattice_size[0] * lattice_size[1]
    x_init = torch.randn(batch_size, config_size, device=device)

    samples, acc_rates = sampler.sample(
        x_init, num_steps=50, gradient_fn=None
    )

    # Measure observables
    final_samples = torch.stack([s.squeeze() for s in samples[-10:]])
    measurements = Observables.measure_all(final_samples, beta=beta)

    print("\nObservables (final 10 configs):")
    for name, value in measurements.items():
        mean_val = value.mean().item() if isinstance(value, torch.Tensor) else value.mean()
        std_val = value.std().item() if isinstance(value, torch.Tensor) else value.std()
        print(f"  {name}: {mean_val:.6f} ± {std_val:.6f}")


if __name__ == "__main__":
    main()
