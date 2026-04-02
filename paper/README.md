# Paper Reproduction Scripts

This directory contains scripts to reproduce all figures and tables from the paper:

**"Gauge Equivariant Diffusion Models for Monte Carlo Estimation of Gauge Theories"**
(arXiv:2601.19552)

## Quick Start

To reproduce all figures and tables:

```bash
cd gauge_diffusion/paper
python3 reproduce_all.py
```

Results will be saved to `results/` directory as PDFs and data files.

## Individual Scripts

### Figures

#### **Figure 1: Training Loss Curves** (`fig1_training_loss.py`)
- Shows loss convergence during diffusion model training
- Trains on 6×6 lattice with β=2.0
- Output: `fig1_training_loss.pdf`, `fig1_losses.npy`

#### **Figure 2: MC Sampling Analysis** (`fig2_comparison.py`)
- Analyzes Monte Carlo sampling across different coupling values
- Compares field value distributions at β=1.5, 2.0, 2.5
- Output: `fig2_mc_analysis.pdf`, `fig2_beta*.npy`

#### **Figure 3: Configuration Autocorrelation** (`fig3_observables_wilson.py`)
- Analyzes autocorrelation in MC sampling
- Shows time series and autocorrelation function
- Output: `fig3_autocorr.pdf`, `fig3_config_norm.npy`, `fig3_autocorr.npy`

#### **Figure 4: Lattice Size Scaling** (`fig4_generalization.py`)
- Tests how configurations scale with lattice size
- Compares 4×4, 6×6, and 8×8 lattices
- Output: `fig4_lattice_scaling.pdf`, `fig4_*x*_norm.npy`

#### **Figure 5: Configuration Variance Analysis** (`fig5_topology.py`)
- Analyzes configuration variance across coupling constants
- Shows how field variance changes with β
- Output: `fig5_variance.pdf`, `fig5_betas.npy`, `fig5_variances.npy`

### Tables

#### **Table 1: Configuration Norms** (`table1_metrics.py`)
- Configuration norm statistics across lattice sizes and couplings
- Measures norm mean and std dev for 9 (lattice size, coupling) pairs
- Output: `table1_norms.csv`

#### **Table 2: Coupling Dependence** (`table2_generalization.py`)
- Configuration statistics across coupling constants (β=1.0 to 3.0)
- Shows how field mean/variance scale with coupling
- Output: `table2_coupling.csv`

## Master Script

**`reproduce_all.py`** runs all scripts sequentially and generates:
- Individual figure PDFs and data files
- Individual table CSVs
- `reproduction_report.json` with timing and status information

## Requirements

All scripts require:
- Python 3.7+
- torch >= 2.0.0
- numpy >= 1.20.0
- matplotlib >= 3.3.0
- scipy >= 1.6.0

Install with:
```bash
cd ../src
pip install -r requirements.txt
```

## Output Files

Results are saved in the `results/` subdirectory:

```
results/
├── fig1_training_loss.pdf         # Training loss curves
├── fig1_losses.npy                # Loss history
├── fig2_mc_analysis.pdf           # MC sampling analysis
├── fig2_beta1.5.npy               # MC configs at β=1.5
├── fig2_beta2.0.npy               # MC configs at β=2.0
├── fig2_beta2.5.npy               # MC configs at β=2.5
├── fig3_autocorr.pdf              # Autocorrelation analysis
├── fig3_config_norm.npy           # Configuration norms
├── fig3_autocorr.npy              # Autocorrelation values
├── fig4_lattice_scaling.pdf       # Lattice size dependence
├── fig4_4x4_norm.npy              # Norms for 4×4 lattice
├── fig4_6x6_norm.npy              # Norms for 6×6 lattice
├── fig4_8x8_norm.npy              # Norms for 8×8 lattice
├── fig5_variance.pdf              # Coupling-dependent variance
├── fig5_betas.npy                 # Coupling values
├── fig5_variances.npy             # Variance data
├── table1_norms.csv               # Configuration norm statistics
├── table2_coupling.csv            # Coupling-dependent statistics
└── reproduction_report.json       # Master script report
```

## Configuration

To modify parameters:
- **Lattice sizes**: Edit `lattice_size` variables in each script
- **Coupling (β)**: Edit `beta` variables
- **Training epochs**: Edit `num_epochs` in training sections
- **Sample counts**: Edit `num_samples` variables

Each script documents its configuration at the start of `main()`.

## Notes

- All scripts use CPU by default (set `device='cpu'`)
- Training times vary by lattice size (4×4: ~1min, 6×6: ~5min, 8×8: ~15min)
- Some figures may look different from paper due to stochastic sampling
- Reproducibility requires fixing random seeds (not implemented)

## Examples

Run a single figure:
```bash
python3 fig1_training_loss.py
```

Run all scripts with timing:
```bash
python3 reproduce_all.py
```

Load and plot results:
```python
import numpy as np
import matplotlib.pyplot as plt

losses = np.load('results/fig1_losses.npy')
plt.plot(losses)
plt.show()
```

## Related Documentation

See `gauge_diffusion/README.md` for:
- Project overview
- Quick start guide
- API documentation
- Tutorial examples

See `gauge_diffusion/doc/guides/` for:
- Step-by-step tutorials
- Quick reference
- Getting started guide
