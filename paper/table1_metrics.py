"""
Table 1: Configuration Norms

Statistics of configuration norms across lattice sizes.
"""

import sys
import numpy as np
sys.path.insert(0, '../src')

from training import GaugeFieldGenerator

def main():
    print("=" * 80)
    print("Table 1: Configuration Norms")
    print("=" * 80)
    
    # Configuration
    lattice_sizes = [(4, 4), (6, 6), (8, 8)]
    betas = [1.5, 2.0, 2.5]
    num_samples = 50
    
    print("\nConfiguration:")
    print(f"  Lattice sizes: {lattice_sizes}")
    print(f"  Coupling values: {betas}")
    print(f"  Samples: {num_samples}")
    
    # Compute measurements
    print("\nComputing measurements...")
    results = {}
    
    for L in lattice_sizes:
        results[L] = {}
        for beta in betas:
            print(f"  {L[0]}×{L[1]}, β={beta}...", end=' ')
            gen = GaugeFieldGenerator(L, beta=beta)
            gen.thermalize(15)
            configs = gen.generate_samples(num_samples, skip_steps=1)
            
            norm = np.linalg.norm(configs, axis=1)
            results[L][beta] = {
                'norm_mean': norm.mean(),
                'norm_std': norm.std(),
            }
            print("✓")
    
    # Create table
    print("\n" + "=" * 80)
    print("TABLE 1: Configuration Norms")
    print("=" * 80)
    
    header = "Lattice | β   | Norm Mean | Norm Std"
    print(header)
    print("-" * len(header))
    
    for L in lattice_sizes:
        for beta in betas:
            mean = results[L][beta]['norm_mean']
            std = results[L][beta]['norm_std']
            print(f"{L[0]}×{L[1]:2d}   | {beta:.1f} | {mean:9.4f} | {std:8.4f}")
    
    # Save to CSV
    with open('results/table1_norms.csv', 'w') as f:
        f.write("Lattice,Beta,Norm_Mean,Norm_Std\n")
        for L in lattice_sizes:
            for beta in betas:
                mean = results[L][beta]['norm_mean']
                std = results[L][beta]['norm_std']
                f.write(f"{L[0]}x{L[1]},{beta},{mean:.4f},{std:.4f}\n")
    
    print("\n  ✓ Saved: results/table1_norms.csv")
    print("\n" + "=" * 80)
    print("✅ Table 1 complete!")
    print("=" * 80)

if __name__ == '__main__':
    main()
