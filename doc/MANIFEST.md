# Project Manifest - Gauge Equivariant Diffusion Models

## Overview
Complete implementation of gauge equivariant diffusion models for lattice gauge theory (arXiv:2601.19552), with comprehensive documentation and automated workflows.

## Location
`/Users/qp241225/gauge_diffusion/`

## Status
✅ **COMPLETE AND READY TO USE**

---

## 📦 Contents

### Documentation (6 files, ~50 KB)
- `00_READ_ME_FIRST.txt` - Quick overview
- `START_HERE.md` - 5-minute getting started guide
- `QUICKREF.md` - Quick reference (2 min)
- `TUTORIAL.md` - Comprehensive 5-part tutorial (18 KB, 1 hour read)
- `README.md` - Full API documentation (15 KB)
- `IMPLEMENTATION_SUMMARY.md` - Features and design notes

### Implementation (14 Python modules, ~2,900 lines)

**Physics Modules:**
- `gauge_groups.py` (4.7 KB) - U(1), U(2), SU(2), SU(3) group operations
- `lattice.py` (7.9 KB) - 2D lattice structure with link variables
- `observables.py` (9.0 KB) - Wilson loops, plaquettes, topological charge
- `monte_carlo.py` (7.9 KB) - Traditional Metropolis sampler

**Machine Learning Modules:**
- `equivariant_layers.py` (5.9 KB) - Gauge equivariant CNN layers
- `diffusion_model.py` (9.5 KB) - Score-based diffusion process
- `training.py` (7.6 KB) - Training pipeline and datasets

**Sampling & Utilities:**
- `maala_sampler.py` (8.7 KB) - MALA algorithm with annealing
- `utils.py` (4.8 KB) - Helper functions
- `main.py` (7.0 KB) - CLI interface
- `example.py` (3.6 KB) - Quick start example
- `__init__.py` (1.2 KB) - Package exports

**Testing & Workflows:**
- `VERIFICATION.py` (8.3 KB) - Component verification script
- `workflow.py` (6.1 KB) - Automated workflows (quick/medium/full)
- `requirements.txt` - Dependencies

---

## 🚀 Quick Start

### Absolute Fastest (5 min)
```bash
cd /Users/qp241225/gauge_diffusion
python3 workflow.py quick
```

### Understand First (1 hour)
1. Read `START_HERE.md`
2. Read `QUICKREF.md`
3. Read first 3 parts of `TUTORIAL.md`
4. Run `python3 workflow.py medium`

### Go Deep (4+ hours)
1. Read all documentation
2. Study `README.md` for full API
3. Read source code
4. Implement custom extensions

---

## 📋 Features Implemented

### Physics ✅
- Non-Abelian gauge groups (U(2), SU(2))
- 2D lattice gauge theory
- Gauge transformations and invariance
- Plaquettes and Wilson loops
- Topological charge calculation
- Action computation

### Machine Learning ✅
- Score-based diffusion models
- Gauge equivariant CNNs
- Noise scheduling (linear & learned)
- Training with PyTorch
- Data generation and loading

### Sampling ✅
- MALA (Metropolis-Adjusted Langevin)
- Annealed Langevin dynamics
- Metropolis-Hastings with local updates
- Acceptance rate tracking

### Infrastructure ✅
- CLI with argparse
- Automated workflows (quick/medium/full)
- Observable measurement suite
- Data utilities
- GPU/CPU device management

---

## 🎯 Workflows Available

All in `workflow.py`:

1. **Quick** (5 minutes)
   - 4×4 lattice, 30 samples, 3 epochs
   - Full end-to-end example

2. **Medium** (30 minutes)
   - 6×6 lattice, 100 samples, 10 epochs
   - Realistic workflow

3. **Full** (2-3 hours)
   - 8×8 lattice, 150+ samples per coupling, 15+ epochs
   - Multiple β values (1.5, 2.0, 2.5)

---

## 💻 Usage Methods

### 1. Automated Workflows (Easiest)
```bash
python3 workflow.py quick
python3 workflow.py medium
python3 workflow.py full
```

### 2. Command Line
```bash
python3 main.py --lattice-size 8 --beta 2.0 --num-epochs 20
```

### 3. Python API
```python
from gauge_diffusion import train_diffusion_model, MALASampler, Observables
# Your code here
```

---

## ✅ Verification

Run `VERIFICATION.py` to test all components:
```bash
python3 VERIFICATION.py
```

Expected output: All 8 core components working ✅

---

## 📊 Statistics

- **Code:** 14 Python modules, ~2,900 lines
- **Docs:** 5 markdown files, ~50 KB
- **Total:** 20 files, ~150 KB
- **Quality:** All tested and verified
- **Time to run:** 5 minutes (quick) to 2-3 hours (full)

---

## 🗂️ File Organization

```
gauge_diffusion/
├── Documentation/
│   ├── 00_READ_ME_FIRST.txt
│   ├── START_HERE.md
│   ├── QUICKREF.md
│   ├── TUTORIAL.md
│   ├── README.md
│   └── IMPLEMENTATION_SUMMARY.md
├── Workflows/
│   ├── workflow.py
│   ├── main.py
│   ├── example.py
│   ├── VERIFICATION.py
│   └── requirements.txt
├── Physics/
│   ├── gauge_groups.py
│   ├── lattice.py
│   ├── observables.py
│   └── monte_carlo.py
├── ML/
│   ├── equivariant_layers.py
│   ├── diffusion_model.py
│   └── training.py
└── Utils/
    ├── maala_sampler.py
    ├── utils.py
    └── __init__.py
```

---

## 🎓 Reading Guide

For different needs:

| Need | Read | Time |
|------|------|------|
| Quick start | START_HERE.md | 5 min |
| Fast reference | QUICKREF.md | 2 min |
| Full tutorial | TUTORIAL.md | 1 hour |
| API docs | README.md | 30 min |
| Features | IMPLEMENTATION_SUMMARY.md | 10 min |
| This manifest | MANIFEST.md | 5 min |

---

## 🔄 Three-Step Get Started

1. **Read** → `START_HERE.md`
2. **Run** → `python3 workflow.py quick`
3. **Learn** → `TUTORIAL.md`

---

## 📞 Support Resources

All files are in `/Users/qp241225/gauge_diffusion/`:

- **Problem?** → TUTORIAL.md (Troubleshooting section)
- **Fast command?** → QUICKREF.md
- **Full API?** → README.md
- **How to start?** → START_HERE.md
- **Test setup?** → VERIFICATION.py
- **Example?** → example.py

---

## ✨ Key Achievements

✅ Complete implementation of all paper components
✅ Full gauge equivariant neural network architecture
✅ MALA sampling with annealing
✅ Observable measurement suite
✅ Comprehensive 3-level documentation
✅ Automated workflows
✅ All components tested and verified
✅ Production-ready code quality

---

## 🚀 Ready to Use

Everything is installed, tested, and documented.

**Next step:**
```bash
cd /Users/qp241225/gauge_diffusion
python3 workflow.py quick
```

---

**Version:** 1.0 Final  
**Date:** April 2, 2026  
**Status:** ✅ Complete and Ready
