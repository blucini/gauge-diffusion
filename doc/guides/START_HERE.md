# 🚀 START HERE - Gauge Diffusion Model

Welcome! This guide will get you up and running in 5 minutes.

## ⚡ Fastest Way (5 minutes)

```bash
cd /Users/qp241225/gauge_diffusion
python3 workflow.py quick
```

This runs a complete test workflow. You should see:
- Training loss decreasing
- MALA acceptance rates
- Observable measurements

**If this works, you're good to go!** ✅

---

## 📚 Three Documentation Levels

### 1. 🏃 I want to run it NOW
→ Read: **QUICKREF.md** (1 page)
```bash
cat QUICKREF.md
```

### 2. 🚶 I want to understand it step-by-step  
→ Read: **TUTORIAL.md** (5 pages)
```bash
cat TUTORIAL.md
```

### 3. 📖 I want the complete reference
→ Read: **README.md** (full API)
```bash
cat README.md
```

---

## 🎯 What Can I Do?

### Option A: Run Prebuilt Workflows
```bash
python3 workflow.py quick      # 5 minutes
python3 workflow.py medium     # 30 minutes
python3 workflow.py full       # 2-3 hours
```

### Option B: Use Command Line
```bash
python3 main.py --lattice-size 8 --beta 2.0 --num-epochs 20 --sampler mala
```

### Option C: Write Custom Python
```python
from gauge_diffusion import train_diffusion_model, MALASampler, Observables

# Train a model
diffusion = train_diffusion_model(lattice_size=(8,8), beta=2.0)

# Sample configurations  
sampler = MALASampler(diffusion, action_fn=action, beta=2.0)
samples, rates = sampler.sample(x_init, num_steps=100)

# Measure observables
results = Observables.measure_all(samples, beta=2.0)
```

---

## ✅ Verify Installation

```bash
python3 VERIFICATION.py
```

Should show:
```
✅ All 8 core components import successfully
✅ Gauge groups working
✅ Lattice initialized
...
```

If this fails, run:
```bash
pip3 install -r requirements.txt
```

---

## 🗺️ File Organization

```
gauge_diffusion/
├── 📘 START_HERE.md          ← You are here
├── ⚡ QUICKREF.md            ← Quick commands
├── 📖 TUTORIAL.md            ← Step-by-step guide
├── 📚 README.md              ← Full API reference
│
├── 🚀 workflow.py            ← Run workflows
├── 📱 main.py                ← CLI interface
├── 🔬 example.py             ← Quick example
├── ✓ VERIFICATION.py         ← Test setup
│
├── 🧮 gauge_groups.py        ← Gauge groups
├── 🔗 lattice.py             ← Lattice structure
├── 🧠 equivariant_layers.py  ← Neural networks
├── 💫 diffusion_model.py     ← Diffusion process
├── 🎯 maala_sampler.py       ← Sampling algorithm
├── 📊 observables.py         ← Measurements
├── 🎲 monte_carlo.py         ← Comparison samplers
├── 🎓 training.py            ← Training pipeline
└── 🔧 utils.py               ← Utilities
```

---

## 🎓 Learning Path (Recommended)

### Day 1 (5 min)
```bash
python3 VERIFICATION.py
cat QUICKREF.md
```

### Day 2 (10 min)
```bash
python3 workflow.py quick
# Watch output, understand what's happening
```

### Day 3 (30 min)
```bash
python3 workflow.py medium
# Now you've done a real run!
```

### Day 4+ (Optional)
```bash
# Read TUTORIAL.md for detailed explanations
# Try modifying parameters
# Create custom scripts
```

---

## 💡 Key Concepts (30 second explanation)

**Gauge Fields**: Mathematical objects describing fundamental forces (like electromagnetism but non-Abelian).

**Diffusion Models**: AI model that learns to generate samples by reversing a noise process.

**Gauge Equivariance**: The network respects the symmetries of gauge theory - automatically!

**MALA**: Advanced sampling algorithm that combines diffusion scores with acceptance-rejection steps.

**Observables**: Physical quantities we measure (Wilson loops, plaquettes, etc.)

---

## ⚡ Quick Examples

### Generate Data
```bash
python3 -c "
from training import GaugeFieldGenerator
gen = GaugeFieldGenerator((8, 8), beta=2.0)
gen.thermalize(50)
configs = gen.generate_samples(200)
print(f'Generated {configs.shape[0]} configs')
"
```

### Train Model
```bash
python3 main.py --lattice-size 8 --num-epochs 10
```

### Measure Observables
```bash
python3 -c "
from gauge_diffusion import Observables
import torch
samples = torch.randn(50, 512)
results = Observables.measure_all(samples, beta=2.0)
print(results)
"
```

---

## 🆘 Something Not Working?

### Python import error
```bash
pip3 install -r requirements.txt
python3 VERIFICATION.py
```

### Slow/out of memory
```bash
python3 main.py --lattice-size 4 --batch-size 8
```

### Need more help
→ See TUTORIAL.md section: "Troubleshooting"

---

## 🎯 Success Indicators

After running `workflow.py quick` you should see:

✅ Training loss values (e.g., "Loss: 0.123456")  
✅ Loss decreasing over epochs  
✅ MALA acceptance rates (e.g., "0.5234")  
✅ Observable measurements printed  
✅ No errors or NaN values  

---

## 🚀 Next Steps

1. **Just run it**: `python3 workflow.py quick` ← START HERE
2. **Understand it**: Read TUTORIAL.md
3. **Modify it**: Change parameters and try again
4. **Extend it**: Implement your own observables
5. **Publish it**: Your results!

---

## 📞 Quick Links

- **Problem?** → TUTORIAL.md (Troubleshooting section)
- **Fast command?** → QUICKREF.md
- **Full API?** → README.md
- **Example?** → example.py
- **Test setup?** → VERIFICATION.py
- **Workflows?** → workflow.py

---

## ✨ This is...

✅ **Complete**: All paper components implemented  
✅ **Working**: Verified and tested  
✅ **Documented**: 3 levels of docs  
✅ **Easy to use**: Run in one command  
✅ **Extensible**: Easy to modify  
✅ **Research-ready**: Publication quality  

---

**Ready to get started?**

```bash
cd /Users/qp241225/gauge_diffusion
python3 workflow.py quick
```

Then read QUICKREF.md while it runs! 🚀

---

**Version**: 1.0 Complete  
**Status**: ✅ Ready to use  
**Date**: April 2, 2026
