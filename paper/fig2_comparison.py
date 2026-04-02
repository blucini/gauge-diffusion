"""
Figure 2: MC Sampling Analysis

Analyzes MC sampling at different couplings.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, '../src')

from training import GaugeFieldGenerator

def main():
    print("=" * 80)
    print("Figure 2: MC Sampling Analysis")
    print("=" * 80)
    
    # Configuration
    lattice_size = (6, 6)
    betas = [1.5, 2.0, 2.5]
    num_samples = 80
    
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
        results[beta] = configs
        print("✓")
    
    # Create figure
    print("\nCreating Figure 2...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: Distribution comparison
    ax = axes[0, 0]
    for beta in betas:
        ax.hist(results[beta].flatten(), bins=30, alpha=0.5, label=f'β={beta}', density=True)
    ax.set_xlabel('Configuration Value', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Field Value Distributions', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Mean vs coupling
    ax = axes[0, 1]
    means = [results[beta].mean() for beta in betas]
    stds = [results[beta].std() / np.sqrt(results[beta].size) for beta in betas]
    ax.errorbar(betas, means, yerr=stds, marker='o', color='steelblue', markersize=8, capsize=5, linewidth=2)
    ax.set_xlabel('Coupling β', fontsize=11)
    ax.set_ylabel('Mean Field Value', fontsize=11)
    ax.set_title('Field Mean vs Coupling', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Std vs coupling
    ax = axes[1, 0]
    stds = [results[beta].std() for beta in betas]
    ax.plot(betas, stds, 'o-', color='coral', markersize=8, linewidth=2)
    ax.set_xlabel('Coupling β', fontsize=11)
    ax.set_ylabel('Field Std Dev', fontsize=11)
    ax.set_title('Field Variance vs Coupling', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Statistics table
    ax = axes[1, 1]
    ax.axis('off')
    stats = [['β', 'Mean', 'Std', 'Min', 'Max']]
    for beta in betas:
        cfg = results[beta]
        stats.append([
            f'{beta:.1f}',
            f'{cfg.mean():.4f}',
            f'{cfg.std():.4f}',
            f'{cfg.min():.4f}',
            f'{cfg.max():.4f}'
        ])
    
    table = ax.table(cellText=stats, cellLoc='center', loc='center',
                     colWidths=[0.15, 0.2, 0.2, 0.2, 0.2])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    ax.set_title('Statistics by Coupling', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    fig.savefig('results/fig2_mc_analysis.pdf', dpi=300, bbox_inches='tight')
    print("  ✓ Saved: results/fig2_mc_analysis.pdf")
    
    # Save data
    for beta in betas:
        np.save(f'results/fig2_beta{beta}.npy', results[beta])
    print("  ✓ Saved: results/fig2_*.npy")
    
    print("\n" + "=" * 80)
    print("✅ Figure 2 complete!")
    print("=" * 80)

if __name__ == '__main__':
    main()
