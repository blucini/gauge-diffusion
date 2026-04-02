"""Gauge Equivariant Diffusion Models for Lattice Gauge Theory."""

from gauge_groups import GaugeGroup, U1, U2, SU2, SU3, get_gauge_group
from lattice import Lattice
from diffusion_model import GaugeDiffusion, DiffusionTrainer
from equivariant_layers import (
    GaugeEquivariantConv2d,
    GaugeEquivariantBlock,
    GaugeEquivariantUNet,
    GaugeEquivariantScoreNet,
)
from maala_sampler import MALASampler, AnealedLangevinDynamics
from observables import Observables
from monte_carlo import MonteCarloSampler, AnnealedLangevinDynamicsClassical
from training import GaugeFieldGenerator, GaugeDataset, train_diffusion_model
from utils import (
    lattice_size_from_tensor,
    tensor_to_field,
    field_to_tensor,
    estimate_autocorr,
)

__version__ = "0.1.0"
__all__ = [
    "GaugeGroup",
    "U1",
    "U2",
    "SU2",
    "SU3",
    "get_gauge_group",
    "Lattice",
    "GaugeDiffusion",
    "DiffusionTrainer",
    "GaugeEquivariantConv2d",
    "GaugeEquivariantBlock",
    "GaugeEquivariantUNet",
    "GaugeEquivariantScoreNet",
    "MALASampler",
    "AnealedLangevinDynamics",
    "Observables",
    "MonteCarloSampler",
    "AnnealedLangevinDynamicsClassical",
    "GaugeFieldGenerator",
    "GaugeDataset",
    "train_diffusion_model",
]
