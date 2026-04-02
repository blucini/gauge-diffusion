"""
Figure 5: Configuration Variance Analysis

Analyzes variance in configurations across couplings.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, '../src')

from training import GaugeFieldGenerator

def main():
    print("=" * 80)
    print("Figure 5: Configuration Variance Analysis")
    print("=" * 80)
    
    # Configuration
    lattice_size = (6, 6)
    betas = [1.0, 1.5, 2.0, 2.5, 3.0]
    num_samples = 70
    
    print(f"\nConfiguration:")
    print(f"  Lattice size: {lattice_size}")
    print(f"  Couplings: {betas}")
    print(f"  Samples per coupling: {num_samples}")
    
    # Generate samples at different couplings
    print("\nGenerating samples...")
    results = {}
    for beta in betas:
        print(f"  β={beta}...", end=' ')
        gen = GaugeFieldGenerator(lattice_size, beta=beta)
        gen.thermalize(20)
        configs = gen.generate_samples(num_samples, skip_steps=2)
        results[beta] = {
            'mean': configs.mean(),
            'std': configs.std(),
            'var': configs.var(),
            'norm': np.linalg.norm(configs, axis=1),
        }
        print("✓")
    
    # Create figure
    print("\nCreating Figure 5...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: Variance vs coupling
    ax = axes[0, 0]
    variances = [results[beta]['var'] for beta in betas]
    ax.plot(betas, variances, 'o-', color='steelblue', markersize=8, linewidth=2)
    ax.set_xlabel('Coupling β', fontsize=11)
    ax.set_ylabel('Field Variance', fontsize=11)
    ax.set_title('Variance vs Coupling', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Std vs coupling
    ax = axes[0, 1]
    stds = [results[beta]['std'] for beta in betas]
    ax.plot(betas, stds, 's-', color='coral', markersize=8, linewidth=2)
    ax.set_xlabel('Coupling β', fontsize=11)
    ax.set_ylabel('Field Std Dev', fontsize=11)
    ax.set_title('Std Dev vs Coupling', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Norm variance vs coupling
    ax = axes[1, 0]
    norm_vars = [results[beta]['norm'].var() for beta in betas]
    ax.plot(betas, norm_vars, '^-', color='darkgreen', markersize=8, linewidth=2)
    ax.set_xlabel('Coupling β', fontsize=11)
    ax.set_ylabel('Norm Variance', fontsize=11)
    ax.set_title('Configuration Norm Variance vs β', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Statistics table
    ax = axes[1, 1]
    ax.axis('off')
    stats = [['β', 'Mean', 'Std', 'Var']]
    for beta in betas:
        stats.append([
            f'{beta:.1f}',
            f'{results[beta]["mean"]:.4f}',
            f'{results[beta]["std"]:.4f}',
            f'{results[beta]["var"]:.4f}'
        ])
    
    table = ax.table(cellText=stats, cellLoc='center', loc='center',
                     colWidths=[0.15, 0.28, 0.28, 0.28])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)
    ax.set_title('Statistics by Coupling', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    fig.savefig('results/fig5_variance.pdf', dpi=300, bbox_inches='tight')
    print("  ✓ Saved: results/fig5_variance.pdf")
    
    # Save data
    np.save('results/fig5_betas.npy', np.array(betas))
    np.save('results/fig5_variances.npy', np.array(variances))
    print("  ✓ Saved: results/fig5_*.npy")
    
    print("\n" + "=" * 80)
    print("✅ Figure 5 complete!")
    print("=" * 80)

if __name__ == '__main__':
    main()
