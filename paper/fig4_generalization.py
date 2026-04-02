"""
Figure 4: Lattice Size Scaling

Compares configurations on different lattice sizes.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, '../src')

from training import GaugeFieldGenerator

def main():
    print("=" * 80)
    print("Figure 4: Lattice Size Scaling")
    print("=" * 80)
    
    # Configuration
    lattice_sizes = [(4, 4), (6, 6), (8, 8)]
    beta = 2.0
    num_samples = 60
    
    print(f"\nConfiguration:")
    print(f"  Lattice sizes: {lattice_sizes}")
    print(f"  Coupling: β = {beta}")
    print(f"  Samples per lattice: {num_samples}")
    
    # Generate samples for each lattice
    print("\nGenerating samples...")
    results = {}
    for L in lattice_sizes:
        print(f"  {L[0]}×{L[1]}...", end=' ')
        gen = GaugeFieldGenerator(L, beta=beta)
        gen.thermalize(20)
        configs = gen.generate_samples(num_samples, skip_steps=2)
        results[L] = {
            'configs': configs,
            'norm': np.linalg.norm(configs, axis=1),
        }
        print("✓")
    
    # Create figure
    print("\nCreating Figure 4...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: Norm distributions
    ax = axes[0, 0]
    for L in lattice_sizes:
        ax.hist(results[L]['norm'], bins=15, alpha=0.5, label=f"{L[0]}×{L[1]}", density=True, edgecolor='black')
    ax.set_xlabel('Configuration Norm', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Norm Distributions by Lattice Size', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Mean norm vs lattice size
    ax = axes[0, 1]
    L_vals = [L[0] for L in lattice_sizes]
    norms_mean = [results[L]['norm'].mean() for L in lattice_sizes]
    norms_err = [results[L]['norm'].std() / np.sqrt(len(results[L]['norm'])) for L in lattice_sizes]
    
    ax.errorbar(L_vals, norms_mean, yerr=norms_err, marker='o', color='steelblue',
               markersize=8, capsize=5, linewidth=2)
    ax.set_xlabel('Lattice Size L', fontsize=11)
    ax.set_ylabel('Mean Configuration Norm', fontsize=11)
    ax.set_title('Scaling with Lattice Size', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Volume scaling
    ax = axes[1, 0]
    volumes = [L[0]**2 for L in lattice_sizes]
    ax.plot(volumes, norms_mean, 'o-', color='darkgreen', markersize=8, linewidth=2)
    ax.set_xlabel('Volume V = L²', fontsize=11)
    ax.set_ylabel('Mean Norm', fontsize=11)
    ax.set_title('Norm vs Volume', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Statistics table
    ax = axes[1, 1]
    ax.axis('off')
    stats = [['Lattice', 'Mean Norm', 'Std', 'Volume']]
    for L in lattice_sizes:
        norm = results[L]['norm']
        stats.append([
            f'{L[0]}×{L[1]}',
            f'{norm.mean():.4f}',
            f'{norm.std():.4f}',
            f'{L[0]**2}'
        ])
    
    table = ax.table(cellText=stats, cellLoc='center', loc='center',
                     colWidths=[0.25, 0.25, 0.25, 0.25])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    ax.set_title('Statistics by Lattice Size', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    fig.savefig('results/fig4_lattice_scaling.pdf', dpi=300, bbox_inches='tight')
    print("  ✓ Saved: results/fig4_lattice_scaling.pdf")
    
    # Save data
    for L in lattice_sizes:
        np.save(f'results/fig4_{L[0]}x{L[1]}_norm.npy', results[L]['norm'])
    print("  ✓ Saved: results/fig4_*.npy")
    
    print("\n" + "=" * 80)
    print("✅ Figure 4 complete!")
    print("=" * 80)

if __name__ == '__main__':
    main()
