"""
Simple analysis of gauge field configurations.
"""

import sys
import numpy as np
sys.path.insert(0, '../src')

from training import GaugeFieldGenerator

def main():
    print("=" * 80)
    print("Simple Configuration Analysis")
    print("=" * 80)
    
    # Configuration
    lattice_size = (6, 6)
    beta = 2.0
    num_samples = 100
    
    print(f"\nConfiguration:")
    print(f"  Lattice size: {lattice_size}")
    print(f"  Coupling: β = {beta}")
    print(f"  Samples: {num_samples}")
    
    # Generate configurations
    print("\nGenerating configurations...")
    gen = GaugeFieldGenerator(lattice_size, beta=beta)
    gen.thermalize(30)
    configs = gen.generate_samples(num_samples, skip_steps=3)
    print(f"  ✓ Generated {len(configs)} configurations")
    
    # Simple statistics
    print("\nConfiguration Statistics:")
    print(f"  Shape: {configs.shape}")
    print(f"  Mean: {configs.mean():.4f}, Std: {configs.std():.4f}")
    print(f"  Min: {configs.min():.4f}")
    print(f"  Max: {configs.max():.4f}")
    print(f"  Median: {np.median(configs):.4f}")
    
    # Save sample
    np.save('results/sample_configs.npy', configs)
    print("\n✓ Saved: results/sample_configs.npy")
    print("\n" + "=" * 80)

if __name__ == '__main__':
    main()
