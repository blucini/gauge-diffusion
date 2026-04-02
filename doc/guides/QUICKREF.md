# Quick Reference: Gauge Diffusion Workflows

## 🚀 One-Liner Starts

### Fastest Test (5 minutes)
```bash
cd /Users/qp241225/gauge_diffusion
python3 workflow.py quick
```

### Standard Run (30 minutes)
```bash
python3 workflow.py medium
```

### Full Study (2-3 hours)
```bash
python3 workflow.py full
```

---

## 📋 Common Commands

### 1. Generate Training Data
```bash
python3 -c "
from training import GaugeFieldGenerator
gen = GaugeFieldGenerator((8, 8), beta=2.0)
gen.thermalize(50)
configs = gen.generate_samples(200, skip_steps=5)
" 
```

### 2. Train Model
```bash
python3 main.py --lattice-size 8 --num-epochs 20 --batch-size 16
```

### 3. Sample + Measure
```bash
python3 main.py --lattice-size 8 --sampler mala --maala-steps 100
```

### 4. Quick Measurement
```bash
python3 -c "
from gauge_diffusion import Observables
import torch
samples = torch.randn(50, 512)
results = Observables.measure_all(samples, beta=2.0)
for name, val in results.items():
    print(f'{name}: {val.mean():.4f}')
"
```

---

## 🎯 Workflow Decision Tree

```
START
  ↓
[Need to test code?]
  ├─ YES → python3 VERIFICATION.py
  └─ NO ↓
       [Have GPU?]
         ├─ YES → use --device cuda
         └─ NO ↓
              [How much time?]
                ├─ < 10 min   → workflow.py quick
                ├─ < 1 hour   → workflow.py medium  
                ├─ > 1 hour   → workflow.py full
                └─ Custom     → main.py with flags
```

---

## ⚙️ Parameter Guide

### Lattice Size
- **4×4**: Testing (fastest)
- **6×6**: Standard  
- **8×8**: Production
- **10×10**: Large-scale study

### Coupling β
- **1.0-1.5**: Weak (disordered)
- **2.0**: Standard
- **2.5-3.0**: Strong (ordered)
- **>3.0**: Very strong phase

### Training
- **Samples**: 50-100 (test), 200+ (production)
- **Epochs**: 5 (quick), 10-20 (standard), 30+ (careful)
- **Batch size**: 8 (small mem), 16 (standard), 32 (large mem)

### Sampling
- **Steps**: 50 (quick), 100 (standard), 200+ (careful)
- **Samples**: 10 (test), 50 (standard), 100+ (stats)
- **Annealing**: TRUE (recommended), FALSE (fast)

---

## 📊 Expected Results

### Plaquette (average)
- MC data: -0.5 to 0.5 (typical)
- Good agreement indicates convergence

### Wilson Loop (1×1)
- Should be < 1 (typical value: 0.8-0.95)
- Decreases with stronger coupling

### Acceptance Rate
- Target: 40-70% (good)
- <20%: Step size too large
- >90%: Step size too small

### Loss Curve
- Should decrease monotonically
- Plateau = convergence reached

---

## 🛠️ Troubleshooting Quick Fixes

| Problem | Quick Fix |
|---------|-----------|
| Too slow | Reduce lattice size / epochs |
| Out of memory | Reduce batch size to 8 |
| Low acceptance | More epochs (better training) |
| NaN loss | Reduce learning rate to 1e-5 |
| Module not found | `pip3 install -r requirements.txt` |

---

## 📈 Performance Metrics

| Task | Time (CPU) | Time (GPU) |
|------|-----------|-----------|
| 50 configs (6×6) | 2 min | <30s |
| 1 epoch training | 1-2 min | <10s |
| 100 MALA steps | 10s | <1s |
| Measure 100 configs | <1s | <100ms |

---

## 🔄 Reproducible Workflow Template

```python
import torch
torch.manual_seed(42)  # Reproducibility

# Generate → Train → Sample → Measure
from training import GaugeFieldGenerator, train_diffusion_model
from maala_sampler import MALASampler
from observables import Observables

# 1. Data
gen = GaugeFieldGenerator((8, 8), beta=2.0)
gen.thermalize(50)
configs = gen.generate_samples(200)

# 2. Model
diffusion = train_diffusion_model(
    lattice_size=(8, 8), beta=2.0,
    num_training_samples=200, num_epochs=20
)

# 3. Samples
def action(x):
    if x.dim() == 1: x = x.unsqueeze(0)
    U0, U1 = Observables.lattice_to_matrices(x)
    return Observables.action_energy(U0, U1, beta=2.0)[0]

sampler = MALASampler(diffusion, action_fn=action, beta=2.0)
x_init = torch.randn(1, 512)
samples, rates = sampler.sample(x_init, num_steps=100)

# 4. Measure
results = Observables.measure_all(samples, beta=2.0)
print(results)
```

---

## 📚 File Quick Reference

| File | Purpose | Command |
|------|---------|---------|
| `TUTORIAL.md` | Full tutorial | Read for detailed guide |
| `workflow.py` | Quick workflows | `python3 workflow.py quick` |
| `main.py` | Full control | `python3 main.py --help` |
| `example.py` | Example script | `python3 example.py` |
| `VERIFICATION.py` | Test setup | `python3 VERIFICATION.py` |

---

## ✅ Success Checklist

Before publication/sharing:

- [ ] Loss decreases during training
- [ ] Acceptance rate 40-70%
- [ ] Observable values reasonable
- [ ] Results reproducible
- [ ] No NaN/Inf values
- [ ] Error bars sensible
- [ ] Matches MC qualitatively

---

## 🎓 Learning Sequence

1. **Day 1**: Read TUTORIAL.md, run `workflow.py quick`
2. **Day 2**: Run `workflow.py medium`, modify parameters
3. **Day 3**: Try different β values, compare results
4. **Day 4+**: Custom studies, publications

---

## 💬 Common Questions

**Q: Which mode should I use?**
- A: Start with `quick`, move to `medium` after confirming it works

**Q: Can I customize the workflow?**
- A: Yes! Copy `workflow.py` and modify `generate_data()`, `train_model()`, etc.

**Q: How do I save results?**
- A: Use `np.save()` for configs, `torch.save()` for models

**Q: What's the minimum for publication?**
- A: At least 100 samples, multiple couplings β, comparison with MC

**Q: Can I use GPU?**
- A: Yes, add `--device cuda` to commands

---

## 🚀 Next Level

Once comfortable:
1. Try 3D lattices (modify `lattice.py`)
2. Implement custom observables
3. Add your own gauge groups
4. Optimize for your hardware

---

**Last Updated**: April 2, 2026  
**Status**: All workflows verified ✅
