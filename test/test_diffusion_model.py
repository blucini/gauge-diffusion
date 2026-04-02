"""
Unit tests for diffusion_model module.
Tests diffusion model creation and basic operations.
"""

import sys
import numpy as np
import pytest
import torch

sys.path.insert(0, '../src')

from diffusion_model import GaugeDiffusion, DiffusionTrainer


class TestGaugeDiffusion:
    """Tests for GaugeDiffusion model."""
    
    def test_diffusion_creation(self):
        """Test creating diffusion model."""
        model = GaugeDiffusion(
            lattice_size=(4, 4),
            in_channels=8,
            num_steps=100,
            device='cpu'
        )
        assert model is not None
    
    def test_diffusion_parameters(self):
        """Test diffusion model parameters."""
        model = GaugeDiffusion(
            lattice_size=(4, 4),
            in_channels=8,
            num_steps=50,
            device='cpu'
        )
        assert model.num_steps == 50
    
    def test_diffusion_forward_pass(self):
        """Test forward pass through diffusion model."""
        model = GaugeDiffusion(
            lattice_size=(4, 4),
            in_channels=8,
            num_steps=100,
            device='cpu'
        )
        
        # Create dummy input
        x = torch.randn(2, 8, 4, 4)
        t = torch.tensor([0, 50])
        
        # Forward pass should not raise exception
        with torch.no_grad():
            output = model.score_net(x, t)
        
        assert output.shape == x.shape
    
    def test_diffusion_loss(self):
        """Test loss computation."""
        model = GaugeDiffusion(
            lattice_size=(4, 4),
            in_channels=8,
            num_steps=100,
            device='cpu'
        )
        
        x = torch.randn(2, 8, 4, 4)
        t = torch.tensor([0, 50])
        
        with torch.no_grad():
            loss = model.loss_simple(x, t)
        
        assert loss.shape == ()  # Scalar loss
        assert loss.item() > 0


class TestDiffusionTrainer:
    """Tests for DiffusionTrainer."""
    
    def test_trainer_creation(self):
        """Test creating trainer."""
        model = GaugeDiffusion(
            lattice_size=(4, 4),
            in_channels=8,
            num_steps=100,
            device='cpu'
        )
        trainer = DiffusionTrainer(model, learning_rate=1e-3)
        assert trainer is not None
    
    def test_training_step(self):
        """Test single training step."""
        model = GaugeDiffusion(
            lattice_size=(4, 4),
            in_channels=8,
            num_steps=100,
            device='cpu'
        )
        trainer = DiffusionTrainer(model, learning_rate=1e-3)
        
        batch = torch.randn(4, 8, 4, 4)
        loss = trainer.train_step(batch)
        
        assert isinstance(loss, float) or isinstance(loss, np.floating)
        assert loss > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
