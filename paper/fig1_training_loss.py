"""
Figure 1: Training Loss Curves

Reproduces Figure 1 showing loss convergence during training of
gauge equivariant diffusion models.
"""

import sys
import numpy as np
import torch
import torch.utils.data as data_utils
import matplotlib.pyplot as plt
sys.path.insert(0, '../src')

from training import GaugeFieldGenerator
from diffusion_model import GaugeDiffusion, DiffusionTrainer

def main():
    print("=" * 80)
    print("Figure 1: Training Loss Curves")
    print("=" * 80)
    
    # Configuration
    lattice_size = (6, 6)
    beta = 2.0
    num_training_samples = 100
    num_epochs = 20
    batch_size = 16
    device = 'cpu'
    
    print(f"\nConfiguration:")
    print(f"  Lattice size: {lattice_size}")
    print(f"  Coupling (β): {beta}")
    print(f"  Training samples: {num_training_samples}")
    print(f"  Epochs: {num_epochs}")
    print(f"  Device: {device}")
    
    # Generate training data
    print("\nGenerating MC training data...")
    gen = GaugeFieldGenerator(lattice_size, beta=beta)
    gen.thermalize(50)
    train_configs = gen.generate_samples(num_training_samples, skip_steps=5)
    print(f"  ✓ Generated {len(train_configs)} configurations")
    
    # Reshape configs: (100, 288) -> (100, 2, 6, 6, 4) -> (100, 8, 6, 6)
    # Flatten last 2 dims: 4 -> 1 channel in first dim trick: reshape to (100, 2*4, 6, 6)
    train_configs_reshaped = train_configs.reshape(-1, 2, lattice_size[0], lattice_size[1], 4)
    train_configs_reshaped = train_configs_reshaped.reshape(-1, 8, lattice_size[0], lattice_size[1])
    train_configs_reshaped = torch.from_numpy(train_configs_reshaped).float()
    
    # Create dataloader
    dataloader = data_utils.DataLoader(train_configs_reshaped, batch_size=batch_size, shuffle=True)
    
    # Initialize diffusion model and trainer
    print("\nInitializing diffusion model...")
    diffusion = GaugeDiffusion(
        lattice_size=lattice_size,
        in_channels=8,
        num_steps=100,
        device=device,
    )
    trainer = DiffusionTrainer(diffusion, learning_rate=1e-3)
    
    # Train and collect losses
    print("Training diffusion model...")
    losses = []
    for epoch in range(num_epochs):
        epoch_losses = []
        for batch_idx, batch in enumerate(dataloader):
            loss = trainer.train_step(batch)
            epoch_losses.append(loss)
        avg_loss = np.mean(epoch_losses)
        losses.append(avg_loss)
        print(f"  Epoch {epoch+1:2d}/{num_epochs}, Loss: {avg_loss:.4f}")
        trainer.scheduler.step()
    
    # Create figure
    print("\nCreating Figure 1...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot 1: Full loss curve
    ax = axes[0]
    ax.plot(losses, 'b-', linewidth=2)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Loss', fontsize=11)
    ax.set_title('Training Loss Convergence', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Loss with log scale
    ax = axes[1]
    ax.semilogy(losses, 'b-', linewidth=2)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Loss (log scale)', fontsize=11)
    ax.set_title('Training Loss (Log Scale)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    fig.savefig('results/fig1_training_loss.pdf', dpi=300, bbox_inches='tight')
    print("  ✓ Saved: results/fig1_training_loss.pdf")
    
    # Save data
    np.save('results/fig1_losses.npy', np.array(losses))
    print("  ✓ Saved: results/fig1_losses.npy")
    
    print("\n" + "=" * 80)
    print("✅ Figure 1 complete!")
    print("=" * 80)

if __name__ == '__main__':
    main()
