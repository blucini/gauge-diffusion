"""
Figure 3: Configuration Autocorrelation

Analyzes autocorrelation in MC sampling.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, '../src')

from training import GaugeFieldGenerator

def main():
    print("=" * 80)
    print("Figure 3: Configuration Autocorrelation")
    print("=" * 80)
    
    # Configuration
    lattice_size = (6, 6)
    beta = 2.0
    num_samples = 150
    
    print(f"\nConfiguration:")
    print(f"  Lattice size: {lattice_size}")
    print(f"  Coupling: β = {beta}")
    print(f"  Samples: {num_samples}")
    
    # Generate configurations
    print("\nGenerating configurations...")
    gen = GaugeFieldGenerator(lattice_size, beta=beta)
    gen.thermalize(30)
    configs = gen.generate_samples(num_samples, skip_steps=2)
    print(f"  ✓ Generated {len(configs)} configurations")
    
    # Compute autocorrelation
    print("Computing autocorrelation...")
    config_norm = np.linalg.norm(configs, axis=1)
    acf = np.correlate(config_norm - config_norm.mean(), config_norm - config_norm.mean(), mode='full')
    acf = acf[len(acf)//2:]
    acf = acf / acf[0]  # Normalize
    max_lag = min(100, len(acf) // 2)
    acf = acf[:max_lag]
    
    # Create figure
    print("\nCreating Figure 3...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: Configuration norm time series
    ax = axes[0, 0]
    ax.plot(config_norm, 'b-', linewidth=1, alpha=0.7)
    ax.axhline(y=config_norm.mean(), color='r', linestyle='--', linewidth=2)
    ax.set_xlabel('Sample Index', fontsize=11)
    ax.set_ylabel('Configuration Norm', fontsize=11)
    ax.set_title('Config Norm vs Time', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Histogram of norms
    ax = axes[0, 1]
    ax.hist(config_norm, bins=25, alpha=0.7, color='steelblue', edgecolor='black', density=True)
    ax.axvline(config_norm.mean(), color='r', linestyle='--', linewidth=2, label=f'Mean: {config_norm.mean():.3f}')
    ax.set_xlabel('Configuration Norm', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Norm Distribution', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Autocorrelation
    ax = axes[1, 0]
    ax.plot(acf, 'mo-', linewidth=2, markersize=5)
    ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax.set_xlabel('Lag', fontsize=11)
    ax.set_ylabel('Autocorrelation', fontsize=11)
    ax.set_title('Configuration Autocorrelation', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Statistics
    ax = axes[1, 1]
    ax.axis('off')
    stats = [
        ['Statistic', 'Value'],
        ['Mean Norm', f'{config_norm.mean():.4f}'],
        ['Std Norm', f'{config_norm.std():.4f}'],
        ['Min Norm', f'{config_norm.min():.4f}'],
        ['Max Norm', f'{config_norm.max():.4f}'],
        ['Samples', f'{len(configs)}'],
    ]
    table = ax.table(cellText=stats, cellLoc='center', loc='center',
                     colWidths=[0.5, 0.5])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    ax.set_title('Configuration Statistics', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    fig.savefig('results/fig3_autocorr.pdf', dpi=300, bbox_inches='tight')
    print("  ✓ Saved: results/fig3_autocorr.pdf")
    
    # Save data
    np.save('results/fig3_config_norm.npy', config_norm)
    np.save('results/fig3_autocorr.npy', acf)
    print("  ✓ Saved: results/fig3_*.npy")
    
    print("\n" + "=" * 80)
    print("✅ Figure 3 complete!")
    print("=" * 80)

if __name__ == '__main__':
    main()
