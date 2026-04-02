# Gauge Diffusion Tutorial: Complete Workflow

A step-by-step guide to training and using gauge equivariant diffusion models for lattice gauge theory sampling.

## 📋 Prerequisites

- Python 3.7+
- NumPy, PyTorch, SciPy

**Installation:**
```bash
cd /Users/qp241225/gauge_diffusion
pip install -r requirements.txt
```

## 🎯 The Workflow

```
┌─────────────────────────────────────────────────────────┐
│  GAUGE DIFFUSION MODEL WORKFLOW                         │
└─────────────────────────────────────────────────────────┘

Step 1: Generate Training Data
  └─→ Create lattice → Thermalize with MC → Sample configs

Step 2: Train Diffusion Model  
  └─→ Initialize score network → Train on configs → Save model

Step 3: Sample with MALA
  └─→ Initialize sampler → Run Langevin dynamics → Accept/reject

Step 4: Measure Observables
  └─→ Calculate Wilson loops → Plaquettes → Topological charge

Step 5: Analyze Results
  └─→ Compare with MC → Compute statistics → Visualize
```

## 📖 Tutorial by Example

### Setup: Verify Installation

First, verify everything is working:

```bash
cd /Users/qp241225/gauge_diffusion
python3 VERIFICATION.py
```

You should see:
```
✅ All components verified
✅ Gauge groups working
✅ Lattice initialized
✅ Diffusion model ready
...
```

---

## Part 1️⃣: Generate Training Data

Training data comes from traditional Monte Carlo sampling on a lattice.

### Option A: Command Line

```bash
cd /Users/qp241225/gauge_diffusion
python3 -c "
from training import GaugeFieldGenerator
import numpy as np

# Create lattice and generate data
print('Generating training data...')
gen = GaugeFieldGenerator(lattice_size=(6, 6), beta=2.0)
gen.thermalize(num_sweeps=50)  # Equilibrate
configs = gen.generate_samples(num_samples=100, skip_steps=5)

# Save for later
np.save('training_configs.npy', configs)
print(f'Generated {configs.shape[0]} configurations')
print(f'Saved to training_configs.npy')
"
```

**What's happening:**
1. Creates an 6×6 lattice with SU(2) gauge fields
2. Thermalizes for 50 sweeps (equilibration)
3. Generates 100 independent samples with 5-step spacing
4. Saves to `training_configs.npy`

**Time:** ~2-5 minutes on CPU

---

### Option B: Python Script

Create `generate_data.py`:

```python
#!/usr/bin/env python3
"""Generate training data for diffusion model."""

from training import GaugeFieldGenerator
import numpy as np
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lattice-size', type=int, default=8)
    parser.add_argument('--beta', type=float, default=2.0)
    parser.add_argument('--num-samples', type=int, default=200)
    parser.add_argument('--output', type=str, default='training_configs.npy')
    args = parser.parse_args()
    
    print(f"Generating {args.num_samples} configs on {args.lattice_size}×{args.lattice_size} lattice")
    
    gen = GaugeFieldGenerator(
        lattice_size=(args.lattice_size, args.lattice_size),
        beta=args.beta
    )
    
    # Thermalize
    print("Thermalizing...")
    gen.thermalize(num_sweeps=50)
    
    # Generate samples
    print("Generating samples...")
    configs = gen.generate_samples(num_samples=args.num_samples, skip_steps=10)
    
    # Save
    np.save(args.output, configs)
    print(f"✅ Saved {configs.shape[0]} configurations to {args.output}")

if __name__ == '__main__':
    main()
```

Run it:
```bash
python3 generate_data.py --lattice-size 8 --beta 2.0 --num-samples 200
```

---

## Part 2️⃣: Train Diffusion Model

Now train a score network on the generated configurations.

### Option A: Command Line

```bash
python3 main.py \
  --lattice-size 8 \
  --beta 2.0 \
  --num-training-samples 200 \
  --num-epochs 20 \
  --batch-size 32 \
  --learning-rate 1e-4 \
  --device cpu \
  --sampler mala
```

**Parameters explained:**
- `--lattice-size`: 8×8 lattice
- `--beta`: Coupling constant (stronger = more ordered)
- `--num-training-samples`: 200 MC-generated configs
- `--num-epochs`: 20 training passes
- `--batch-size`: 32 configs per batch
- `--learning-rate`: 1e-4 (conservative for stability)
- `--device`: cpu (use cuda for GPU)
- `--sampler`: mala (sampling method after training)

**Output:**
```
======================================================================
GAUGE DIFFUSION MODEL TRAINING
======================================================================

Generating training data (200 samples)...
Generated 200/200 samples, avg plaquette: 0.234567
  Generated 200 configurations
  Config shape: (200, 512)

Initializing diffusion model...

Training for 20 epochs...
Epoch 0, Batch 0, Loss: 0.123456
...
Epoch 19 average loss: 0.012345

=== TRAINING COMPLETE ===
```

**Time:** ~10-20 minutes per epoch on CPU

---

### Option B: Python Script

Create `train.py`:

```python
#!/usr/bin/env python3
"""Train gauge diffusion model."""

from training import train_diffusion_model
from observables import Observables
from maala_sampler import MALASampler
import torch
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lattice-size', type=int, default=8)
    parser.add_argument('--beta', type=float, default=2.0)
    parser.add_argument('--num-samples', type=int, default=100)
    parser.add_argument('--num-epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--output', type=str, default='diffusion_model.pt')
    args = parser.parse_args()
    
    lattice_size = (args.lattice_size, args.lattice_size)
    
    # Train
    print("Training diffusion model...")
    diffusion = train_diffusion_model(
        lattice_size=lattice_size,
        beta=args.beta,
        num_training_samples=args.num_samples,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=1e-4
    )
    
    # Save
    torch.save(diffusion.state_dict(), args.output)
    print(f"✅ Model saved to {args.output}")
    
    return diffusion

if __name__ == '__main__':
    main()
```

Run it:
```bash
python3 train.py --lattice-size 8 --beta 2.0 --num-samples 200 --num-epochs 20
```

---

## Part 3️⃣: Sample with MALA

Generate new gauge configurations using the trained diffusion model + MAALA.

### Option A: Command Line (continuation from Part 2)

The `main.py` script includes sampling automatically. Look for:

```
======================================================================
SAMPLING AND EVALUATION
======================================================================

Using MALA sampler (100 steps)...
Generating 50 samples with MALA...
  Generated 50 configurations
  Final acceptance rate: 0.6234
```

---

### Option B: Standalone Python Script

Create `sample.py`:

```python
#!/usr/bin/env python3
"""Sample gauge configurations with MALA."""

from diffusion_model import GaugeDiffusion
from maala_sampler import MALASampler
from observables import Observables
import torch
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lattice-size', type=int, default=8)
    parser.add_argument('--beta', type=float, default=2.0)
    parser.add_argument('--num-steps', type=int, default=100)
    parser.add_argument('--num-samples', type=int, default=10)
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()
    
    lattice_size = (args.lattice_size, args.lattice_size)
    
    # Initialize model
    print("Loading diffusion model...")
    diffusion = GaugeDiffusion(lattice_size=lattice_size, in_channels=8, num_steps=1000)
    
    # Define action (lattice action)
    def action_fn(x):
        """Lattice action: S = -β Σ Tr(plaquette)"""
        if x.dim() == 1:
            x = x.unsqueeze(0)
        U0, U1 = Observables.lattice_to_matrices(x)
        return Observables.action_energy(U0, U1, beta=args.beta)[0]
    
    # Create sampler
    print("Initializing MALA sampler...")
    sampler = MALASampler(
        diffusion,
        action_fn=action_fn,
        beta=args.beta,
        epsilon=0.1,
        use_annealing=True
    )
    
    # Generate samples
    print(f"Generating {args.num_samples} samples with MALA...")
    config_size = 2 * args.lattice_size * args.lattice_size * 4  # 8 params per site
    
    samples_all = []
    for sample_idx in range(args.num_samples):
        # Random initialization
        x_init = torch.randn(1, config_size, device=args.device)
        
        # Sample
        samples, acc_rates = sampler.sample(
            x_init,
            num_steps=args.num_steps,
            save_interval=args.num_steps // 5
        )
        
        # Keep final configuration
        samples_all.append(samples[-1].squeeze())
        
        acceptance_rate = acc_rates[-1]
        print(f"  Sample {sample_idx+1}/{args.num_samples}, acceptance rate: {acceptance_rate:.4f}")
    
    # Stack samples
    samples_tensor = torch.stack(samples_all)
    
    print(f"\n✅ Generated {len(samples_all)} configurations")
    print(f"   Shape: {samples_tensor.shape}")
    
    # Measure observables
    print("\nMeasuring observables...")
    measurements = Observables.measure_all(samples_tensor, beta=args.beta)
    
    print("\nResults:")
    for name, value in measurements.items():
        if isinstance(value, torch.Tensor):
            print(f"  {name:15s}: {value.mean():.6f} ± {value.std():.6f}")

if __name__ == '__main__':
    main()
```

Run it:
```bash
python3 sample.py --lattice-size 8 --beta 2.0 --num-steps 100 --num-samples 10
```

---

## Part 4️⃣: Measure Observables

Calculate physical quantities from gauge configurations.

### Quick Measurement

```python
from gauge_diffusion import Observables
import torch

# Load samples (from previous step)
samples = torch.randn(50, 512)  # 50 configs, 512 params each

# Measure all observables
results = Observables.measure_all(samples, beta=2.0, wilson_widths=[1, 2, 3])

# Print results
for name, values in results.items():
    mean = values.mean().item()
    std = values.std().item()
    print(f"{name:20s}: {mean:10.6f} ± {std:.6f}")
```

**Output:**
```
plaquette          :   -0.123456 ± 0.045678
action             :    1.234567 ± 0.234567
topological_charge :    0.012345 ± 0.001234
W(1,1)             :    0.876543 ± 0.023456
W(2,2)             :    0.654321 ± 0.034567
W(3,3)             :    0.432109 ± 0.045678
```

### Detailed Script

Create `measure.py`:

```python
#!/usr/bin/env python3
"""Measure observables from gauge configurations."""

from gauge_diffusion import Observables
import torch
import numpy as np
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True, help='NPY file with configs')
    parser.add_argument('--beta', type=float, default=2.0)
    parser.add_argument('--output', type=str, default='observables.txt')
    args = parser.parse_args()
    
    # Load configurations
    print(f"Loading {args.input}...")
    configs_np = np.load(args.input)
    configs = torch.from_numpy(configs_np).float()
    
    print(f"Measuring observables on {configs.shape[0]} configurations...")
    
    # Measure
    measurements = Observables.measure_all(
        configs,
        beta=args.beta,
        wilson_widths=[1, 2, 3, 4, 5]
    )
    
    # Save results
    with open(args.output, 'w') as f:
        f.write(f"Observable Measurements (β={args.beta})\n")
        f.write("=" * 50 + "\n\n")
        
        for name, values in measurements.items():
            mean = values.mean().item()
            std = values.std().item()
            f.write(f"{name:20s}: {mean:12.8f} ± {std:.8f}\n")
    
    print(f"✅ Results saved to {args.output}")

if __name__ == '__main__':
    main()
```

Run it:
```bash
python3 measure.py --input training_configs.npy --beta 2.0 --output results.txt
```

---

## Part 5️⃣: Full End-to-End Example

A complete workflow in one script.

Create `full_workflow.py`:

```python
#!/usr/bin/env python3
"""
Complete workflow: Generate data → Train → Sample → Measure
"""

import torch
import numpy as np
from training import GaugeFieldGenerator, train_diffusion_model
from maala_sampler import MALASampler
from observables import Observables

def main():
    print("=" * 70)
    print("GAUGE DIFFUSION: COMPLETE WORKFLOW")
    print("=" * 70)
    
    # Parameters
    lattice_size = (6, 6)
    beta = 2.0
    
    # Step 1: Generate training data
    print("\n[STEP 1] Generating training data...")
    gen = GaugeFieldGenerator(lattice_size, beta=beta)
    gen.thermalize(num_sweeps=30)
    train_configs = gen.generate_samples(num_samples=50, skip_steps=5)
    print(f"✅ Generated {train_configs.shape[0]} configs")
    
    # Step 2: Train diffusion model
    print("\n[STEP 2] Training diffusion model...")
    from torch.utils.data import DataLoader, TensorDataset
    from diffusion_model import DiffusionTrainer, GaugeDiffusion
    
    # Create dataset
    configs_tensor = torch.from_numpy(train_configs).float()
    dataset = TensorDataset(configs_tensor)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
    
    # Initialize and train
    diffusion = GaugeDiffusion(lattice_size, in_channels=8, num_steps=100)
    trainer = DiffusionTrainer(diffusion, learning_rate=1e-3)
    
    print("   Training for 5 epochs...")
    for epoch in range(5):
        epoch_loss = 0
        for batch_idx, (batch,) in enumerate(dataloader):
            loss = trainer.train_step(batch)
            epoch_loss += loss
        avg_loss = epoch_loss / len(dataloader)
        print(f"   Epoch {epoch+1}: loss = {avg_loss:.6f}")
    
    print("✅ Training complete")
    
    # Step 3: Sample with MALA
    print("\n[STEP 3] Sampling with MALA...")
    
    def action(x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        U0, U1 = Observables.lattice_to_matrices(x)
        return Observables.action_energy(U0, U1, beta=beta)[0]
    
    sampler = MALASampler(diffusion, action_fn=action, beta=beta)
    
    # Generate 5 samples
    samples_list = []
    for i in range(5):
        x_init = torch.randn(1, 8 * lattice_size[0] * lattice_size[1])
        samples, rates = sampler.sample(x_init, num_steps=50, save_interval=10)
        samples_list.append(samples[-1].squeeze())
        print(f"   Sample {i+1}/5: acceptance rate = {rates[-1]:.4f}")
    
    samples = torch.stack(samples_list)
    print(f"✅ Generated {len(samples)} samples")
    
    # Step 4: Measure observables
    print("\n[STEP 4] Measuring observables...")
    measurements = Observables.measure_all(samples, beta=beta)
    
    print("\nResults:")
    print("-" * 50)
    for name, values in measurements.items():
        mean = values.mean().item()
        std = values.std().item()
        print(f"{name:20s}: {mean:10.6f} ± {std:.6f}")
    
    print("\n" + "=" * 70)
    print("✅ WORKFLOW COMPLETE")
    print("=" * 70)

if __name__ == '__main__':
    main()
```

Run it:
```bash
python3 full_workflow.py
```

---

## 🔍 Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'torch'"

**Solution:**
```bash
pip3 install torch numpy scipy
```

### Issue: "Out of memory" errors

**Solution:**
- Reduce batch size: `--batch-size 8`
- Reduce lattice size: `--lattice-size 4`
- Reduce number of samples: `--num-training-samples 50`

### Issue: Very slow training

**Solution:**
- Use GPU if available: `--device cuda`
- Reduce number of epochs: `--num-epochs 5`
- Reduce lattice size: `--lattice-size 6`

### Issue: Low acceptance rates in MALA

**Possible causes:**
- Step size too large (reduce epsilon in sampler)
- Too few Langevin steps (increase num_steps)
- Need better training (train for more epochs)

---

## 📊 Workflow Comparison

### Workflow A: Quick Test (10 min)
```bash
# 1. Generate 50 configs on 4×4 lattice
python3 generate_data.py --lattice-size 4 --num-samples 50

# 2. Train for 2 epochs
python3 train.py --num-training-samples 50 --num-epochs 2

# 3. Sample and measure
python3 sample.py --lattice-size 4 --num-steps 50 --num-samples 5
```

### Workflow B: Production (1-2 hours)
```bash
# 1. Generate 200 configs on 8×8 lattice
python3 generate_data.py --lattice-size 8 --num-samples 200

# 2. Train for 20 epochs
python3 train.py --num-training-samples 200 --num-epochs 20 --batch-size 32

# 3. Sample and measure
python3 sample.py --lattice-size 8 --num-steps 100 --num-samples 50
```

### Workflow C: Comprehensive Study
```bash
# Run for multiple coupling strengths
for beta in 1.5 2.0 2.5 3.0; do
  echo "Training for beta=$beta"
  python3 generate_data.py --beta $beta --num-samples 300
  python3 train.py --beta $beta --num-training-samples 300 --num-epochs 30
  python3 sample.py --beta $beta --num-steps 200 --num-samples 100
done
```

---

## 🎓 Learning Path

1. **Beginners**: Run `full_workflow.py` to understand the pipeline
2. **Intermediate**: Modify scripts to change parameters and see effects
3. **Advanced**: Implement custom observables or new sampling algorithms

---

## 📚 Next Steps

After completing the tutorial:

1. **Experiment with parameters**:
   - Different lattice sizes (4, 6, 8, 10)
   - Different couplings (1.0, 1.5, 2.0, 2.5)
   - Different sample counts

2. **Compare methods**:
   - MALA vs traditional MC
   - Different annealing schedules
   - Different network architectures

3. **Analyze physics**:
   - Phase transitions
   - Finite size scaling
   - Correlation functions

4. **Extend code**:
   - 3D lattices
   - Other gauge groups (SU(3))
   - Fermion fields

---

## 💡 Tips

- **Save intermediate results**: Use `np.save()` to save configurations
- **Monitor training**: Print loss every batch to catch issues early
- **Use small lattices first**: Test workflows on 4×4 before 8×8
- **Reuse samples**: Generate once, analyze multiple times
- **Batch operations**: Measure all observables at once for efficiency

---

## 📞 Getting Help

Check the docstrings:
```python
from gauge_diffusion import Observables
help(Observables.measure_all)
```

Or run with `--help`:
```bash
python3 main.py --help
```

---

## 🎯 Success Criteria

Your workflow is successful when:

✅ Training loss decreases over epochs  
✅ Acceptance rates in MALA > 40%  
✅ Observable values are reasonable (plaquettes -1 to 2)  
✅ Results compare qualitatively with MC data  
✅ Measurements have reasonable uncertainties  

---

**Happy sampling!** 🚀
