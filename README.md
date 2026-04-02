# Gauge Equivariant Diffusion Models

Complete implementation of gauge equivariant diffusion models for lattice gauge theory based on [arXiv:2601.19552](https://arxiv.org/abs/2601.19552).

## 🚀 Quick Start

```bash
cd src
python3 workflow.py quick
```

Takes 5 minutes. Then read the docs!

## 📚 Documentation

**All documentation is in the `doc/` directory**

| Need | Read |
|------|------|
| **Start immediately** | `doc/guides/START_HERE.md` |
| **Quick reference** | `doc/guides/QUICKREF.md` |
| **Full tutorial** | `doc/guides/TUTORIAL.md` |
| **API docs** | `doc/reference/README.md` |
| **Project overview** | `doc/INDEX.md` or `doc/MANIFEST.md` |

## 📁 Project Structure

```
gauge_diffusion/
├── README.md              ← You are here
├── doc/                   ← Documentation
│   ├── README.md
│   ├── guides/
│   │   ├── START_HERE.md
│   │   ├── QUICKREF.md
│   │   ├── TUTORIAL.md
│   │   └── more...
│   ├── reference/
│   │   ├── README.md
│   │   └── more...
│   ├── INDEX.md
│   ├── MANIFEST.md
│   └── FINAL_SUMMARY.md
│
└── src/                   ← Source code
    ├── gauge_groups.py
    ├── lattice.py
    ├── diffusion_model.py
    ├── equivariant_layers.py
    ├── maala_sampler.py
    ├── observables.py
    ├── monte_carlo.py
    ├── training.py
    ├── utils.py
    ├── main.py
    ├── workflow.py        ← Automated workflows
    ├── example.py
    ├── VERIFICATION.py    ← Testing
    ├── __init__.py
    └── requirements.txt
```

## ✨ What's Included

✅ **Complete implementation** (~2,900 lines, 14 Python modules)
- Gauge groups (U(1), U(2), SU(2), SU(3))
- 2D lattice gauge theory
- Score-based diffusion models
- Gauge equivariant neural networks
- MALA sampling with annealing
- Observable measurements

✅ **Comprehensive documentation** (~50 KB, 3 levels)
- Quick start guides
- Full tutorial with examples
- Complete API reference
- Troubleshooting guide

✅ **Automated workflows**
- Quick test (5 minutes)
- Standard run (30 minutes)
- Full study (2-3 hours)

✅ **Production ready**
- All tested and verified
- Full error handling
- Clear interfaces

## 📖 Where to Start

### If you have 5 minutes:
```bash
cd src
python3 workflow.py quick
```
Then read `doc/guides/START_HERE.md`

### If you have 1 hour:
1. Read `doc/guides/START_HERE.md`
2. Read `doc/guides/QUICKREF.md`
3. Read first 3 parts of `doc/guides/TUTORIAL.md`
4. Run `python3 workflow.py medium`

### If you have 4+ hours:
1. Read all files in `doc/guides/`
2. Read `doc/reference/README.md`
3. Study the source code
4. Implement your own extensions

## 🔧 Usage

### Automated Workflows (Easiest)
```bash
cd src
python3 workflow.py quick      # 5 min
python3 workflow.py medium     # 30 min
python3 workflow.py full       # 2-3 hours
```

### Command Line
```bash
cd src
python3 main.py --lattice-size 8 --beta 2.0 --num-epochs 20
```

### Python API
```python
from gauge_diffusion import train_diffusion_model, MALASampler, Observables

# Train a model
diffusion = train_diffusion_model(lattice_size=(8,8), beta=2.0)

# Sample with MALA
sampler = MALASampler(diffusion)
samples, rates = sampler.sample(x_init, num_steps=100)

# Measure observables
results = Observables.measure_all(samples, beta=2.0)
```

## ✅ Verification

```bash
cd src
python3 VERIFICATION.py
```

Expected: All 8 core components working ✅

## 📊 Key Features

| Component | Features |
|-----------|----------|
| **Physics** | U(1), U(2), SU(2), SU(3) groups; 2D lattices; gauge transformations |
| **ML** | Diffusion models; gauge equivariant CNNs; PyTorch training |
| **Sampling** | MALA; annealed Langevin; Metropolis-Hastings |
| **Observables** | Wilson loops; plaquettes; topological charge; action |
| **Infrastructure** | CLI; Python API; automated workflows; GPU/CPU support |

## 📞 Documentation Quick Links

| File | Purpose |
|------|---------|
| `doc/README.md` | Documentation index |
| `doc/guides/START_HERE.md` | Getting started (5 min) |
| `doc/guides/QUICKREF.md` | Quick commands (2 min) |
| `doc/guides/TUTORIAL.md` | Full tutorial (1 hour) |
| `doc/reference/README.md` | API reference (30 min) |
| `doc/INDEX.md` | Complete project index |
| `doc/MANIFEST.md` | Project manifest |

## 🎯 Next Steps

1. **Read:** `doc/guides/START_HERE.md`
2. **Run:** `cd src && python3 workflow.py quick`
3. **Learn:** `doc/guides/TUTORIAL.md`

---

**Status:** ✅ Complete and ready to use  
**Version:** 1.0 Final  
**Date:** April 2, 2026
