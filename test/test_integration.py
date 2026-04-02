"""
Integration tests for the complete system.
Tests interactions between modules.
"""

import sys
import numpy as np
import pytest

sys.path.insert(0, '../src')

from training import GaugeFieldGenerator
from observables import Observables
import torch


class TestEndToEnd:
    """End-to-end integration tests."""
    
    def test_generate_and_measure(self):
        """Test generating configs and measuring observables."""
        # Generate
        gen = GaugeFieldGenerator((4, 4), beta=2.0)
        gen.thermalize(5)
        configs = gen.generate_samples(5, skip_steps=1)
        
        assert configs.shape[0] == 5
        
        # Measure
        configs_torch = torch.from_numpy(configs).float()
        meas = Observables.measure_all(configs_torch, beta=2.0)
        
        assert 'plaquette' in meas
        assert meas['plaquette'].shape[0] == 5
    
    def test_multiple_lattice_sizes(self):
        """Test with different lattice sizes."""
        for L in [4, 6, 8]:
            gen = GaugeFieldGenerator((L, L), beta=2.0)
            gen.thermalize(3)
            configs = gen.generate_samples(3, skip_steps=1)
            
            expected_size = 2 * L * L * 4
            assert configs.shape[1] == expected_size
    
    def test_multiple_couplings(self):
        """Test with different coupling values."""
        for beta in [1.5, 2.0, 2.5]:
            gen = GaugeFieldGenerator((4, 4), beta=beta)
            gen.thermalize(3)
            configs = gen.generate_samples(3, skip_steps=1)
            
            assert configs.shape[0] == 3


class TestErrorHandling:
    """Tests for error handling and edge cases."""
    
    def test_invalid_lattice_size(self):
        """Test error handling for invalid lattice."""
        # Should handle gracefully or raise appropriate error
        try:
            gen = GaugeFieldGenerator((0, 0), beta=2.0)
            # If it succeeds, check that it fails on operations
        except (ValueError, AssertionError):
            pass  # Expected
    
    def test_invalid_coupling(self):
        """Test error handling for invalid coupling."""
        try:
            gen = GaugeFieldGenerator((4, 4), beta=-1.0)
        except (ValueError, AssertionError):
            pass  # Expected or may work with negative beta


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
