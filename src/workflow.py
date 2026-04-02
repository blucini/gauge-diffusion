#!/usr/bin/env python3
"""
Quick workflow scripts for gauge diffusion model.
Use this for rapid prototyping and testing.
"""

import sys
sys.path.insert(0, '.')

import torch
import numpy as np
from training import GaugeFieldGenerator, train_diffusion_model
from maala_sampler import MALASampler
from observables import Observables
import argparse


def generate_data(lattice_size=(6, 6), beta=2.0, num_samples=100):
    """Generate training data."""
    print(f"\n[STEP 1] Generating {num_samples} training configs...")
    print(f"         Lattice: {lattice_size[0]}×{lattice_size[1]}, β={beta}")
    
    gen = GaugeFieldGenerator(lattice_size, beta=beta)
    gen.thermalize(num_sweeps=30)
    configs = gen.generate_samples(num_samples=num_samples, skip_steps=5)
    
    print(f"✅ Generated {configs.shape[0]} configurations")
    return configs


def train_model(configs, lattice_size=(6, 6), beta=2.0, num_epochs=10):
    """Train diffusion model."""
    print(f"\n[STEP 2] Training diffusion model...")
    print(f"         Epochs: {num_epochs}, Batch size: 16")
    
    from torch.utils.data import DataLoader, TensorDataset
    from diffusion_model import DiffusionTrainer, GaugeDiffusion
    
    # Prepare data
    configs_tensor = torch.from_numpy(configs).float()
    dataset = TensorDataset(configs_tensor)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    # Initialize model
    diffusion = GaugeDiffusion(lattice_size, in_channels=8, num_steps=100)
    trainer = DiffusionTrainer(diffusion, learning_rate=1e-3)
    
    # Train
    for epoch in range(num_epochs):
        epoch_loss = 0
        for batch_idx, (batch,) in enumerate(dataloader):
            loss = trainer.train_step(batch)
            epoch_loss += loss
        avg_loss = epoch_loss / len(dataloader)
        if (epoch + 1) % max(1, num_epochs // 5) == 0:
            print(f"   Epoch {epoch+1}/{num_epochs}: loss = {avg_loss:.6f}")
    
    print(f"✅ Training complete")
    return diffusion


def sample_mala(diffusion, lattice_size=(6, 6), beta=2.0, num_samples=10, num_steps=50):
    """Sample with MALA."""
    print(f"\n[STEP 3] Sampling with MALA...")
    print(f"         Samples: {num_samples}, Steps: {num_steps}, β={beta}")
    
    def action(x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        U0, U1 = Observables.lattice_to_matrices(x)
        return Observables.action_energy(U0, U1, beta=beta)[0]
    
    sampler = MALASampler(diffusion, action_fn=action, beta=beta, epsilon=0.1)
    
    config_size = 2 * lattice_size[0] * lattice_size[1] * 4
    samples_list = []
    acceptance_rates = []
    
    for i in range(num_samples):
        x_init = torch.randn(1, config_size)
        samples, rates = sampler.sample(x_init, num_steps=num_steps, save_interval=max(1, num_steps // 5))
        samples_list.append(samples[-1].squeeze())
        acc_rate = rates[-1]
        acceptance_rates.append(acc_rate)
        
        if (i + 1) % max(1, num_samples // 5) == 0:
            print(f"   Sample {i+1}/{num_samples}: acc rate = {acc_rate:.4f}")
    
    samples = torch.stack(samples_list)
    print(f"✅ Generated {len(samples)} samples (avg acc rate: {np.mean(acceptance_rates):.4f})")
    return samples


def measure_observables(samples, beta=2.0):
    """Measure observables."""
    print(f"\n[STEP 4] Measuring observables...")
    
    measurements = Observables.measure_all(samples, beta=beta, wilson_widths=[1, 2, 3])
    
    print("\n   Results:")
    print("   " + "-" * 50)
    for name, values in measurements.items():
        mean = values.mean().item()
        std = values.std().item()
        print(f"   {name:20s}: {mean:10.6f} ± {std:.6f}")
    
    return measurements


def quick_test():
    """Quick test on small system."""
    print("="*70)
    print("QUICK TEST: 4×4 LATTICE")
    print("="*70)
    
    configs = generate_data(lattice_size=(4, 4), beta=2.0, num_samples=30)
    diffusion = train_model(configs, lattice_size=(4, 4), beta=2.0, num_epochs=3)
    samples = sample_mala(diffusion, lattice_size=(4, 4), beta=2.0, num_samples=5, num_steps=30)
    measurements = measure_observables(samples, beta=2.0)
    
    print("\n" + "="*70)
    print("✅ QUICK TEST COMPLETE")
    print("="*70)


def medium_run():
    """Medium run on 6×6 lattice."""
    print("="*70)
    print("MEDIUM RUN: 6×6 LATTICE")
    print("="*70)
    
    configs = generate_data(lattice_size=(6, 6), beta=2.0, num_samples=100)
    diffusion = train_model(configs, lattice_size=(6, 6), beta=2.0, num_epochs=10)
    samples = sample_mala(diffusion, lattice_size=(6, 6), beta=2.0, num_samples=20, num_steps=100)
    measurements = measure_observables(samples, beta=2.0)
    
    print("\n" + "="*70)
    print("✅ MEDIUM RUN COMPLETE")
    print("="*70)


def full_study():
    """Full study with multiple couplings."""
    print("="*70)
    print("FULL STUDY: 8×8 LATTICE, MULTIPLE β")
    print("="*70)
    
    betas = [1.5, 2.0, 2.5]
    all_results = {}
    
    for beta in betas:
        print(f"\n{'='*70}")
        print(f"Running for β={beta}")
        print(f"{'='*70}")
        
        configs = generate_data(lattice_size=(8, 8), beta=beta, num_samples=150)
        diffusion = train_model(configs, lattice_size=(8, 8), beta=beta, num_epochs=15)
        samples = sample_mala(diffusion, lattice_size=(8, 8), beta=beta, num_samples=50, num_steps=150)
        measurements = measure_observables(samples, beta=beta)
        
        all_results[beta] = measurements
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    for beta in betas:
        print(f"\nβ = {beta}:")
        for name, values in all_results[beta].items():
            mean = values.mean().item()
            print(f"  {name}: {mean:.6f}")
    
    print("\n✅ FULL STUDY COMPLETE")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Gauge diffusion workflow')
    parser.add_argument(
        'mode',
        choices=['quick', 'medium', 'full'],
        help='Workflow mode'
    )
    
    args = parser.parse_args()
    
    if args.mode == 'quick':
        quick_test()
    elif args.mode == 'medium':
        medium_run()
    elif args.mode == 'full':
        full_study()
