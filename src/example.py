#!/usr/bin/env python3
"""
Simple example of gauge diffusion model usage.
"""

import sys
sys.path.insert(0, '.')

import torch
import numpy as np
from gauge_groups import SU2
from lattice import Lattice
from diffusion_model import GaugeDiffusion
from maala_sampler import MALASampler
from observables import Observables
from training import GaugeFieldGenerator

def main():
    print("=" * 70)
    print("GAUGE DIFFUSION MODEL - QUICK EXAMPLE")
    print("=" * 70)
    
    # Setup
    lattice_size = (4, 4)
    beta = 2.0
    device = 'cpu'
    
    print(f"\nSetup:")
    print(f"  Lattice size: {lattice_size}")
    print(f"  Coupling (beta): {beta}")
    print(f"  Device: {device}\n")
    
    # Step 1: Generate training data
    print("Step 1: Generating training data (10 configs)...")
    generator = GaugeFieldGenerator(lattice_size, beta=beta)
    generator.thermalize(num_sweeps=10)
    train_configs = generator.generate_samples(num_samples=10, skip_steps=2)
    print(f"  Generated {train_configs.shape[0]} configurations")
    print(f"  Config shape: {train_configs.shape}\n")
    
    # Step 2: Initialize and train diffusion model
    print("Step 2: Training diffusion model (2 epochs)...")
    from training import GaugeDataset
    import torch.utils.data as data_utils
    from diffusion_model import DiffusionTrainer
    
    dataset = GaugeDataset(list(train_configs))
    dataloader = data_utils.DataLoader(dataset, batch_size=4, shuffle=True)
    
    diffusion = GaugeDiffusion(
        lattice_size=lattice_size,
        in_channels=3,
        num_steps=100,
        device=device,
    )
    
    trainer = DiffusionTrainer(diffusion, learning_rate=1e-3)
    losses = []
    for epoch in range(2):
        for batch_idx, batch in enumerate(dataloader):
            loss = trainer.train_step(batch)
            losses.append(loss)
            if batch_idx == 0:
                print(f"  Epoch {epoch + 1}, Batch {batch_idx + 1}, Loss: {loss:.6f}")
    print(f"  Training complete. Final loss: {losses[-1]:.6f}\n")
    
    # Step 3: Define action function
    print("Step 3: Setting up MALA sampler...")
    def action_fn(x):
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
    print("  MALA sampler configured\n")
    
    # Step 4: Generate samples
    print("Step 4: Generating samples (30 Langevin steps)...")
    config_size = 3 * 2 * lattice_size[0] * lattice_size[1]
    x_init = torch.randn(1, config_size, device=device)
    
    samples, acc_rates = sampler.sample(
        x_init, num_steps=30, save_interval=5
    )
    print(f"  Generated {len(samples)} configurations")
    print(f"  Acceptance rate: {acc_rates[-1]:.4f}\n")
    
    # Step 5: Measure observables
    print("Step 5: Measuring observables...")
    final_configs = torch.stack([s.squeeze() for s in samples[-3:]])
    measurements = Observables.measure_all(final_configs, beta=beta)
    
    print("  Observables on final configurations:")
    for name, value in measurements.items():
        if isinstance(value, torch.Tensor):
            mean_val = value.mean().item()
            std_val = value.std().item()
            print(f"    {name:15s}: {mean_val:8.6f} ± {std_val:.6f}")
        else:
            print(f"    {name:15s}: {value}")
    
    print("\n" + "=" * 70)
    print("✅ EXAMPLE COMPLETE")
    print("=" * 70)

if __name__ == "__main__":
    main()
