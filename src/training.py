"""Training script for gauge diffusion model."""

import torch
import torch.utils.data as data_utils
import numpy as np
from typing import List, Tuple, Optional
from diffusion_model import GaugeDiffusion, DiffusionTrainer
from gauge_groups import SU2, get_gauge_group
from lattice import Lattice


class GaugeDataset(data_utils.Dataset):
    """Dataset of gauge field configurations."""

    def __init__(
        self,
        configs: List[np.ndarray],
        normalize: bool = True,
    ):
        """
        Args:
            configs: List of configurations (each shape: (3*2*Lx*Ly,))
            normalize: Whether to normalize to [-1, 1]
        """
        self.configs = []
        for cfg in configs:
            cfg = torch.from_numpy(cfg).float()
            if normalize:
                cfg = cfg / (torch.abs(cfg).max() + 1e-8)
            self.configs.append(cfg)

    def __len__(self):
        return len(self.configs)

    def __getitem__(self, idx):
        return self.configs[idx]


class GaugeFieldGenerator:
    """Generate training data using Monte Carlo."""

    def __init__(self, lattice_size: Tuple[int, int], beta: float = 2.0):
        """
        Args:
            lattice_size: (Lx, Ly)
            beta: Coupling constant
        """
        self.lattice_size = lattice_size
        self.beta = beta
        self.lattice = Lattice(lattice_size, SU2(), beta=beta)

    def thermalize(self, num_sweeps: int = 100):
        """Thermalize the system via Metropolis updates."""
        for sweep in range(num_sweeps):
            for x in range(self.lattice.Lx):
                for y in range(self.lattice.Ly):
                    for mu in range(2):
                        self.lattice.metropolis_update(x, y, mu, epsilon=0.2)

            if (sweep + 1) % 20 == 0:
                print(f"Thermalization sweep {sweep + 1}/{num_sweeps}")

    def generate_samples(
        self,
        num_samples: int = 100,
        skip_steps: int = 10,
    ) -> np.ndarray:
        """
        Generate independent samples via Monte Carlo.

        Args:
            num_samples: Number of independent configurations
            skip_steps: Steps between saved configurations (autocorrelation)

        Returns:
            Array of shape (num_samples, 3*2*Lx*Ly)
        """
        samples = []

        for sample_idx in range(num_samples):
            # Update for skip_steps
            for step in range(skip_steps):
                for x in range(self.lattice.Lx):
                    for y in range(self.lattice.Ly):
                        for mu in range(2):
                            self.lattice.metropolis_update(x, y, mu, epsilon=0.2)

            # Save configuration
            config_vector = self.lattice.to_vector()
            samples.append(config_vector)

            if (sample_idx + 1) % 10 == 0:
                avg_plaq = self.lattice.average_plaquette()
                print(f"Generated {sample_idx + 1}/{num_samples} samples, avg plaquette: {avg_plaq:.6f}")

        return np.array(samples)


def train_diffusion_model(
    lattice_size: Tuple[int, int] = (8, 8),
    beta: float = 2.0,
    num_training_samples: int = 100,
    num_epochs: int = 10,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    device: str = "cpu",
) -> GaugeDiffusion:
    """
    Train a gauge diffusion model.

    Args:
        lattice_size: Lattice dimensions
        beta: Coupling constant
        num_training_samples: Number of training configurations
        num_epochs: Training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        device: 'cpu' or 'cuda'

    Returns:
        Trained diffusion model
    """
    print("=" * 60)
    print("GAUGE DIFFUSION MODEL TRAINING")
    print("=" * 60)

    # Generate training data
    print(f"\nGenerating training data ({num_training_samples} samples)...")
    generator = GaugeFieldGenerator(lattice_size, beta=beta)
    generator.thermalize(num_sweeps=50)
    train_configs = generator.generate_samples(
        num_samples=num_training_samples, skip_steps=5
    )

    # Create dataset and loader
    dataset = GaugeDataset(train_configs)
    dataloader = data_utils.DataLoader(
        dataset, batch_size=batch_size, shuffle=True
    )

    # Initialize diffusion model
    print("\nInitializing diffusion model...")
    diffusion = GaugeDiffusion(
        lattice_size=lattice_size,
        in_channels=8,
        num_steps=1000,
        device=device,
    )
    diffusion = diffusion.to(device)

    # Create trainer
    trainer = DiffusionTrainer(diffusion, learning_rate=learning_rate)

    # Training loop
    print(f"\nTraining for {num_epochs} epochs...")
    trainer.train_epoch(dataloader, num_epochs=num_epochs)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    return diffusion


def evaluate_model(
    diffusion: GaugeDiffusion,
    lattice_size: Tuple[int, int],
    beta: float = 2.0,
    num_samples: int = 50,
    device: str = "cpu",
):
    """
    Evaluate diffusion model on generated samples.

    Args:
        diffusion: Trained diffusion model
        lattice_size: Lattice dimensions
        beta: Coupling constant
        num_samples: Number of samples to generate
        device: Device to use
    """
    from observables import Observables
    from maala_sampler import MALASampler

    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    # Define action function
    def action_fn(x):
        """Action as function of configuration vector."""
        U0, U1 = Observables.lattice_to_matrices(x.unsqueeze(0))
        return Observables.action_energy(U0, U1, beta=beta)[0]

    # Initialize MALA sampler
    sampler = MALASampler(
        diffusion,
        action_fn=action_fn,
        beta=beta,
        epsilon=0.1,
        use_annealing=True,
    )

    # Generate samples
    print(f"\nGenerating {num_samples} samples with MALA...")
    x_init = torch.randn(1, 3 * 2 * lattice_size[0] * lattice_size[1], device=device)
    samples_list, acceptance_rates = sampler.sample(
        x_init, num_steps=50, save_interval=5
    )

    # Measure observables
    print("\nMeasuring observables...")
    samples_tensor = torch.stack([s.squeeze() for s in samples_list[-10:]])
    measurements = Observables.measure_all(samples_tensor, beta=beta)

    print("\nObservables:")
    for name, value in measurements.items():
        mean_val = value.mean().item()
        std_val = value.std().item()
        print(f"  {name}: {mean_val:.6f} ± {std_val:.6f}")

    return samples_list, measurements


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train gauge diffusion model")
    parser.add_argument("--lattice-size", type=int, default=8, help="Lattice size")
    parser.add_argument("--beta", type=float, default=2.0, help="Coupling constant")
    parser.add_argument("--num-samples", type=int, default=100, help="Training samples")
    parser.add_argument("--num-epochs", type=int, default=10, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default="cpu", help="Device")

    args = parser.parse_args()

    lattice_size = (args.lattice_size, args.lattice_size)

    # Train
    diffusion = train_diffusion_model(
        lattice_size=lattice_size,
        beta=args.beta,
        num_training_samples=args.num_samples,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        device=args.device,
    )

    # Evaluate
    samples, measurements = evaluate_model(
        diffusion,
        lattice_size=lattice_size,
        beta=args.beta,
        num_samples=50,
        device=args.device,
    )
