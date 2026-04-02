"""
Unit tests for observables module.
Tests measurement of physical observables.
"""

import sys
import numpy as np
import pytest
import torch

sys.path.insert(0, '../src')

from observables import Observables


class TestObservables:
    """Tests for observable measurements."""
    
    def test_lattice_to_matrices(self):
        """Test converting lattice vector to matrices."""
        # Create dummy lattice vector
        x = torch.randn(2, 128)  # 2 configs, 128 params
        
        U0, U1 = Observables.lattice_to_matrices(x)
        
        assert U0 is not None
        assert U1 is not None
        assert U0.shape[0] == 2  # Batch dimension
        assert U1.shape[0] == 2
    
    def test_average_plaquette(self):
        """Test plaquette measurement."""
        # Create dummy link matrices
        U0 = torch.randn(2, 4, 4, 2, 2, dtype=torch.complex64)
        U1 = torch.randn(2, 4, 4, 2, 2, dtype=torch.complex64)
        
        plaq = Observables.average_plaquette(U0, U1)
        
        assert plaq.shape[0] == 2  # Batch dimension
        assert isinstance(plaq, torch.Tensor)
    
    def test_action_energy(self):
        """Test action energy calculation."""
        U0 = torch.randn(2, 4, 4, 2, 2, dtype=torch.complex64)
        U1 = torch.randn(2, 4, 4, 2, 2, dtype=torch.complex64)
        
        action = Observables.action_energy(U0, U1, beta=2.0)
        
        assert action.shape[0] == 2
        assert isinstance(action, torch.Tensor)
    
    def test_topological_susceptibility(self):
        """Test topological susceptibility."""
        U0 = torch.randn(2, 4, 4, 2, 2, dtype=torch.complex64)
        U1 = torch.randn(2, 4, 4, 2, 2, dtype=torch.complex64)
        
        chi = Observables.topological_susceptibility(U0, U1)
        
        assert chi.shape[0] == 2
        assert isinstance(chi, torch.Tensor)


class TestMeasureAll:
    """Tests for combined observable measurement."""
    
    def test_measure_all(self):
        """Test measuring all observables at once."""
        x = torch.randn(2, 128)
        
        results = Observables.measure_all(x, beta=2.0)
        
        assert 'plaquette' in results
        assert 'action' in results
        assert results['plaquette'].shape[0] == 2


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
