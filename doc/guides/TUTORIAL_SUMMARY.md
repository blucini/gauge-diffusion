# Tutorial & Workflow Summary

Complete guide to running the gauge equivariant diffusion model implementation.

## 📚 Documentation Files

The package includes three levels of documentation:

### 1. **QUICKREF.md** - Start Here! ⭐
Quick reference card with one-liners and common commands.
```bash
cd /Users/qp241225/gauge_diffusion
cat QUICKREF.md
```

### 2. **TUTORIAL.md** - Step-by-Step Guide
Comprehensive tutorial covering:
- Part 1: Generate training data
- Part 2: Train diffusion model
- Part 3: Sample with MALA
- Part 4: Measure observables
- Part 5: Full end-to-end example
- Troubleshooting and workflows

### 3. **README.md** - Full API Documentation
Complete API reference for all modules and functions.

---

## 🎯 Three Ways to Get Started

### Method 1: Fastest (5 minutes)
```bash
cd /Users/qp241225/gauge_diffusion
python3 workflow.py quick
```
Runs a complete workflow on a small 4×4 lattice to verify everything works.

### Method 2: Standard (30 minutes)
```bash
python3 workflow.py medium
```
Realistic workflow on 6×6 lattice with proper training and sampling.

### Method 3: Full Study (2-3 hours)
```bash
python3 workflow.py full
```
Comprehensive study with multiple coupling values and detailed measurements.

---

## 🔧 Manual Workflow

For more control, use individual steps:

### Step 1: Generate Data
```bash
python3 -c "
from training import GaugeFieldGenerator
gen = GaugeFieldGenerator((8, 8), beta=2.0)
gen.thermalize(50)
configs = gen.generate_samples(200, skip_steps=5)
import numpy as np
np.save('data.npy', configs)
"
```

### Step 2: Train Model
```bash
python3 main.py \
  --lattice-size 8 \
  --beta 2.0 \
  --num-training-samples 200 \
  --num-epochs 20 \
  --sampler mala
```

### Step 3: Measure Observables
```bash
python3 -c "
from gauge_diffusion import Observables
import numpy as np
configs = np.load('data.npy')
import torch
results = Observables.measure_all(
  torch.from_numpy(configs).float(),
  beta=2.0
)
for name, val in results.items():
  print(f'{name}: {val.mean():.4f} ± {val.std():.4f}')
"
```

---

## 📊 Workflow Files

### Helper Scripts
- **workflow.py**: Predefined quick/medium/full workflows
- **main.py**: Full CLI with all options
- **example.py**: Quick example demonstrating key features
- **VERIFICATION.py**: Component verification script

### Tutorial Scripts (from TUTORIAL.md)
- **generate_data.py**: Standalone data generation
- **train.py**: Standalone training script
- **sample.py**: Standalone MALA sampler
- **measure.py**: Standalone observable calculation
- **full_workflow.py**: Complete end-to-end example

Create these scripts from the code examples in TUTORIAL.md.

---

## ✅ What Each Workflow Does

### workflow.py quick
- 4×4 lattice
- 30 MC-generated configs
- 3 training epochs
- 5 MALA samples with 30 steps each
- Full measurement suite
- **Total time**: ~5 minutes

### workflow.py medium
- 6×6 lattice
- 100 MC-generated configs
- 10 training epochs
- 20 MALA samples with 100 steps each
- Full measurement suite
- **Total time**: ~30 minutes

### workflow.py full
- 8×8 lattice
- 150 MC-generated configs per coupling
- 15 training epochs per coupling
- 50 MALA samples per coupling with 150 steps
- Multiple β values (1.5, 2.0, 2.5)
- **Total time**: ~2-3 hours

---

## 🎓 Learning Path

### Day 1: Verification
```bash
# Verify everything works
cd /Users/qp241225/gauge_diffusion
python3 VERIFICATION.py

# Read quick reference
cat QUICKREF.md
```

### Day 2: Quick Test
```bash
# Run fastest workflow
python3 workflow.py quick

# Expected output: Loss decreases, acceptance rates printed
```

### Day 3: Standard Run
```bash
# Run standard workflow
python3 workflow.py medium

# Explore the code and results
```

### Day 4+: Custom Studies
- Modify workflow.py for custom parameters
- Implement new observables
- Try different lattice sizes and couplings

---

## 🔍 Interpreting Results

### Training Loss
- Should **decrease** monotonically
- Plateau indicates convergence
- If increasing → learning rate too high

### Acceptance Rate (MALA)
- **40-70%**: Ideal range
- **<20%**: Step size too large or poor training
- **>90%**: Dynamics not mixing well

### Plaquette Value
- **-0.5 to 0.5**: Typical for β=2.0
- Increases with stronger coupling (larger β)
- Should match MC data

### Wilson Loops
- **0.7-0.9** for small loops at β=2.0
- Decrease with loop size
- Gauge-invariant observable

### Topological Charge
- Usually small (|Q| < 1)
- Measures winding number
- Important for θ-QCD

---

## ⚡ Performance Tips

### Faster Training
```bash
python3 main.py --num-epochs 5 --lattice-size 6
```

### Faster Sampling
```bash
python3 main.py --maala-steps 50 --device cuda
```

### Less Memory
```bash
python3 main.py --batch-size 8 --lattice-size 4
```

### Better Results
```bash
python3 main.py --num-epochs 30 --num-training-samples 500
```

---

## 🐛 Troubleshooting

### "ModuleNotFoundError"
```bash
pip3 install -r requirements.txt
```

### "CUDA out of memory"
```bash
python3 main.py --device cpu --batch-size 8
```

### "Very slow training"
```bash
# Use smaller lattice
python3 main.py --lattice-size 4
```

### "Low acceptance rates"
```bash
# Train longer for better model
python3 main.py --num-epochs 30
```

See TUTORIAL.md for more troubleshooting.

---

## 📈 Checkpoint: Have You Done This?

- [ ] Read QUICKREF.md
- [ ] Run `python3 VERIFICATION.py`
- [ ] Run `python3 workflow.py quick`
- [ ] Understood the output
- [ ] Read relevant parts of TUTORIAL.md
- [ ] Modified a parameter and re-ran
- [ ] Successfully generated data
- [ ] Successfully trained a model
- [ ] Successfully sampled with MALA
- [ ] Successfully measured observables

---

## 🚀 Next Steps After Basics

1. **Experiment**: Try different β values, lattice sizes
2. **Analyze**: Compare diffusion samples vs MC samples
3. **Extend**: Add new observables or gauge groups
4. **Publish**: Write about your results

---

## 📞 Reference

All documentation is in `/Users/qp241225/gauge_diffusion/`:
- `QUICKREF.md` - Quick commands
- `TUTORIAL.md` - Detailed tutorial
- `README.md` - Full API docs
- `VERIFICATION.py` - Run tests

All code is self-documented with docstrings:
```python
from gauge_diffusion import Observables
help(Observables.measure_all)
```

---

## Summary

**Three steps to get started:**

1. **Read**: `cat QUICKREF.md`
2. **Run**: `python3 workflow.py quick`
3. **Learn**: `cat TUTORIAL.md`

Then dive into the code and adapt for your research!

---

**Status**: ✅ Complete Tutorial & Workflows  
**Date**: April 2, 2026
