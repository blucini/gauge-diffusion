"""
Table 2: Coupling Dependence

Statistics of configurations across coupling constants.
"""

import sys
import numpy as np
sys.path.insert(0, '../src')

from training import GaugeFieldGenerator

def main():
    print("=" * 80)
    print("Table 2: Coupling Dependence")
    print("=" * 80)
    
    # Configuration
    lattice_size = (6, 6)
    betas = [1.0, 1.5, 2.0, 2.5, 3.0]
    num_samples = 60
    
    print("\nConfiguration:")
    print(f"  Lattice: {lattice_size[0]}×{lattice_size[1]}")
    print(f"  Couplings: {betas}")
    print(f"  Samples per coupling: {num_samples}")
    
    # Measure observables at different couplings
    print("\nMeasuring configurations...")
    results = {}
    
    for beta in betas:
        print(f"  β={beta}...", end=' ')
        gen = GaugeFieldGenerator(lattice_size, beta=beta)
        gen.thermalize(15)
        configs = gen.generate_samples(num_samples, skip_steps=1)
        
        norm = np.linalg.norm(configs, axis=1)
        results[beta] = {
            'norm_mean': norm.mean(),
            'norm_std': norm.std(),
            'config_mean': configs.mean(),
            'config_std': configs.std(),
        }
        print("✓")
    
    # Create table
    print("\n" + "=" * 80)
    print("TABLE 2: Coupling Dependence")
    print("=" * 80)
    
    header = "β   | Norm Mean | Norm Std | Field Mean | Field Std"
    print(header)
    print("-" * len(header))
    
    for beta in betas:
        nm = results[beta]['norm_mean']
        ns = results[beta]['norm_std']
        fm = results[beta]['config_mean']
        fs = results[beta]['config_std']
        print(f"{beta:.1f} | {nm:9.4f} | {ns:8.4f} | {fm:10.4f} | {fs:9.4f}")
    
    # Save to CSV
    with open('results/table2_coupling.csv', 'w') as f:
        f.write("Beta,Norm_Mean,Norm_Std,Field_Mean,Field_Std\n")
        for beta in betas:
            nm = results[beta]['norm_mean']
            ns = results[beta]['norm_std']
            fm = results[beta]['config_mean']
            fs = results[beta]['config_std']
            f.write(f"{beta},{nm:.4f},{ns:.4f},{fm:.4f},{fs:.4f}\n")
    
    print("\n  ✓ Saved: results/table2_coupling.csv")
    print("\n" + "=" * 80)
    print("✅ Table 2 complete!")
    print("=" * 80)

if __name__ == '__main__':
    main()
