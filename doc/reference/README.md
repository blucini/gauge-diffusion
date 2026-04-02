# Gauge Equivariant Diffusion Models for Lattice Gauge Theory

A PyTorch implementation of gauge equivariant diffusion models for sampling non-Abelian lattice gauge field configurations. Based on the paper: **Gauge equivariant diffusion models for lattice gauge theory** (https://arxiv.org/abs/2601.19552).

## Overview

This package implements:
- **Gauge Equivariant CNNs (L-CNNs)**: Neural network layers respecting local and global gauge symmetries
- **Score-Based Diffusion Models**: Generative models for gauge field distributions
- **MAALA Sampler**: Metropolis-adjusted annealed Langevin algorithm for improved sampling
- **Lattice Gauge Theory**: SU(2) and U(2) gauge field simulations
- **Observable Measurements**: Wilson loops, topological susceptibility, plaquette density

## Key Features

✅ **Gauge Equivariance**: Network architecture respects gauge transformations on the lattice
✅ **Diffusion Models**: Score-based generative models for physical sampling
✅ **MAALA Algorithm**: Combines Langevin dynamics with Metropolis acceptance
✅ **Observable Calculations**: Measure physical properties of gauge field configurations
✅ **Modular Design**: Easy to extend to other gauge groups and lattice sizes

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Training a Diffusion Model

```python
from gauge_diffusion import train_diffusion_model

# Train on SU(2) lattice gauge theory
diffusion = train_diffusion_model(
    lattice_size=(8, 8),
    beta=2.0,
    num_training_samples=100,
    num_epochs=10,
    batch_size=16,
)
```

### Sampling with MALA

```python
from gauge_diffusion import MALASampler, Observables
import torch

def action_fn(x):
    U0, U1 = Observables.lattice_to_matrices(x.unsqueeze(0))
    return Observables.action_energy(U0, U1, beta=2.0)[0]

sampler = MALASampler(diffusion, action_fn=action_fn, beta=2.0)
x_init = torch.randn(1, 3 * 2 * 8 * 8)  # Random initial config
samples, acceptance_rates = sampler.sample(x_init, num_steps=100)
```

### Measuring Observables

```python
# Compute Wilson loops and topological susceptibility
measurements = Observables.measure_all(samples, beta=2.0, wilson_widths=[1, 2, 3])
for name, value in measurements.items():
    print(f"{name}: {value.mean():.6f} ± {value.std():.6f}")
```

## Command Line Usage

```bash
# Train and sample with MALA
python gauge_diffusion/main.py --lattice-size 8 --beta 2.0 --sampler mala --maala-steps 100

# Use annealed Langevin dynamics
python gauge_diffusion/main.py --lattice-size 8 --beta 2.0 --sampler langevin

# Compare with traditional Monte Carlo
python gauge_diffusion/main.py --lattice-size 8 --beta 2.0 --sampler mc
```

### Command Line Options

```
--lattice-size SIZE          Lattice size Lx=Ly (default: 8)
--beta BETA                  Coupling constant (default: 2.0)
--num-training-samples N     Training configurations (default: 100)
--num-epochs N               Training epochs (default: 10)
--batch-size N               Batch size (default: 16)
--learning-rate LR           Learning rate (default: 1e-4)
--sampler {mala,langevin,mc} Sampling algorithm (default: mala)
--maala-steps N              MALA/Langevin steps (default: 100)
--device {cpu,cuda}          Device (default: cpu)
--seed SEED                  Random seed (default: 42)
```

## Architecture

### Gauge Groups
- `GaugeGroup`: Abstract base class
- `U1`: Abelian U(1) gauge group
- `U2`: Non-Abelian U(2) gauge group
- `SU2`: Special unitary SU(2) group
- `SU3`: Special unitary SU(3) group

### Lattice
- `Lattice`: 2D square lattice with link variables
- Support for periodic boundary conditions
- Plaquette and Wilson loop measurements
- Metropolis update algorithm

### Diffusion Model
- `GaugeDiffusion`: Score-based diffusion process
- `GaugeEquivariantScoreNet`: Gauge-equivariant score network
- `DiffusionTrainer`: Training loop with noise schedules

### Sampling
- `MALASampler`: MALA with annealing schedule
- `AnealedLangevinDynamics`: Simpler Langevin-only sampling
- `MonteCarloSampler`: Traditional local-update MC for comparison

### Observables
- Average plaquette
- Wilson loops (arbitrary size)
- Topological susceptibility
- Action density

## Implementation Details

### Gauge Equivariance

Link variables transform under gauge transformations:
```
U_μ(x) → g(x) U_μ(x) g(x+μ)^†
```

The network respects this by:
1. Using direction-dependent kernels
2. Treating gauge field components equivariantly
3. Measuring gauge-invariant observables

### Diffusion Process

Forward process adds noise to configurations:
```
x_t = sqrt(ᾱ_t) x_0 + sqrt(1 - ᾱ_t) ε
```

Reverse process learns the score (gradient of log-likelihood):
```
∇_x log p(x_t) ≈ score_θ(x_t, t)
```

### MAALA Algorithm

Combines:
1. **Langevin Dynamics**: `x_{t+1} = x_t + (ε/2) ∇_x log p(x_t) + sqrt(ε) N(0,I)`
2. **Metropolis Correction**: Accept/reject step based on action difference
3. **Annealing**: Gradually decrease temperature through sampling stages

## File Structure

```
gauge_diffusion/
├── gauge_groups.py         # Gauge group definitions (U1, U2, SU2, SU3)
├── lattice.py              # Lattice structure and operations
├── equivariant_layers.py   # Gauge equivariant CNN layers
├── diffusion_model.py      # Diffusion process and score network
├── maala_sampler.py        # MAALA and annealed Langevin samplers
├── observables.py          # Physical observable measurements
├── monte_carlo.py          # Traditional MC sampler
├── training.py             # Training pipeline
├── utils.py                # Utility functions
├── main.py                 # Command-line interface
├── __init__.py             # Package initialization
└── requirements.txt        # Dependencies
```

## References

- Aarts, G., Habibi, D.E., Ipp, A., et al. "Gauge equivariant diffusion models for lattice gauge theory" (2026)
- Song, Y., et al. "Score-Based Generative Modeling through Stochastic Differential Equations" (2021)
- Roberts, G.O., Pillai, N.S. "Metropolis-adjusted Langevin algorithms with optimal scaling" (2010)

## License

MIT License - See LICENSE file for details

## Contributing

Contributions are welcome! Areas for improvement:
- Add support for 3D+ lattices
- Implement adaptive step size scheduling
- Add continuous symmetry handling
- Optimize GPU performance
- Add more gauge groups (Sp(2), E(2), etc.)

## Citation

If you use this code, please cite:

```bibtex
@article{aarts2026gauge,
  title={Gauge equivariant diffusion models for lattice gauge theory},
  author={Aarts, Gert and Habibi, Diaa E. and Ipp, Andreas and others},
  year={2026}
}
```
