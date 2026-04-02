"""
Unit tests for training module.
Tests gauge field generation and data handling.
"""

import sys
import numpy as np
import pytest
import torch

sys.path.insert(0, '../src')

from training import GaugeFieldGenerator, GaugeDataset


class TestGaugeFieldGenerator:
    """Tests for GaugeFieldGenerator."""
    
    def test_generator_creation(self):
        """Test generator initialization."""
        gen = GaugeFieldGenerator((4, 4), beta=2.0)
        assert gen.lattice_size == (4, 4)
        assert gen.beta == 2.0
    
    def test_thermalization(self):
        """Test thermalization process."""
        gen = GaugeFieldGenerator((4, 4), beta=2.0)
        # Should not raise exception
        gen.thermalize(5)
    
    def test_sample_generation(self):
        """Test generating samples."""
        gen = GaugeFieldGenerator((4, 4), beta=2.0)
        gen.thermalize(5)
        configs = gen.generate_samples(10, skip_steps=1)
        
        assert configs.shape[0] == 10
        # 2 directions, 4x4 lattice, 4 params per link
        assert configs.shape[1] == 2 * 4 * 4 * 4
    
    def test_sample_shape(self):
        """Test that samples have correct shape."""
        gen = GaugeFieldGenerator((6, 6), beta=2.0)
        gen.thermalize(5)
        configs = gen.generate_samples(5, skip_steps=1)
        
        assert configs.ndim == 2
        assert configs.shape[0] == 5
        assert configs.shape[1] == 2 * 6 * 6 * 4


class TestGaugeDataset:
    """Tests for GaugeDataset."""
    
    def test_dataset_creation(self):
        """Test creating gauge dataset."""
        # Create dummy data
        configs = [np.random.randn(288) for _ in range(10)]
        dataset = GaugeDataset(configs, normalize=False)
        
        assert len(dataset) == 10
    
    def test_dataset_getitem(self):
        """Test getting items from dataset."""
        configs = [np.random.randn(288) for _ in range(10)]
        dataset = GaugeDataset(configs, normalize=False)
        
        item = dataset[0]
        assert isinstance(item, torch.Tensor)
        assert item.shape[0] == 288
    
    def test_dataset_normalization(self):
        """Test dataset normalization."""
        configs = [np.ones(288) * 10.0 for _ in range(5)]
        dataset = GaugeDataset(configs, normalize=True)
        
        item = dataset[0]
        # After normalization, max value should be ~1.0
        assert item.abs().max() <= 1.1  # Allow small tolerance


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
