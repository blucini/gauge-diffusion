"""
Unit tests for lattice module.
Tests lattice creation, operations, and field transformations.
"""

import sys
import numpy as np
import pytest

sys.path.insert(0, '../src')

from lattice import Lattice
from gauge_groups import SU2


class TestLatticeCreation:
    """Tests for lattice initialization."""
    
    def test_lattice_creation_4x4(self):
        """Test creating 4x4 lattice."""
        lattice = Lattice((4, 4), SU2())
        assert lattice.Lx == 4
        assert lattice.Ly == 4
    
    def test_lattice_creation_8x8(self):
        """Test creating 8x8 lattice."""
        lattice = Lattice((8, 8), SU2())
        assert lattice.Lx == 8
        assert lattice.Ly == 8
    
    def test_lattice_with_beta(self):
        """Test lattice with coupling constant."""
        lattice = Lattice((4, 4), SU2(), beta=2.5)
        assert lattice.beta == 2.5


class TestLatticeOperations:
    """Tests for lattice operations."""
    
    def test_lattice_to_vector(self):
        """Test lattice to vector conversion."""
        lattice = Lattice((4, 4), SU2())
        vector = lattice.to_vector()
        assert vector is not None
        # 4x4 lattice, 2 directions, 4 params per link
        expected_size = 2 * 4 * 4 * 4
        assert vector.size == expected_size
    
    def test_lattice_from_vector(self):
        """Test converting vector back to lattice."""
        lattice = Lattice((4, 4), SU2())
        vector = lattice.to_vector()
        lattice.from_vector(vector)
        vector2 = lattice.to_vector()
        
        # Should be approximately equal
        np.testing.assert_allclose(vector, vector2, rtol=1e-5)
    
    def test_average_plaquette(self):
        """Test average plaquette calculation."""
        lattice = Lattice((4, 4), SU2())
        plaq = lattice.average_plaquette()
        assert isinstance(plaq, (float, np.floating))


class TestMetropolisUpdate:
    """Tests for Metropolis-Hastings updates."""
    
    def test_metropolis_update(self):
        """Test that metropolis update runs."""
        lattice = Lattice((4, 4), SU2(), beta=2.0)
        # Should not raise exception
        lattice.metropolis_update(0, 0, 0, epsilon=0.1)
    
    def test_multiple_updates(self):
        """Test multiple metropolis updates."""
        lattice = Lattice((4, 4), SU2(), beta=2.0)
        plaq_before = lattice.average_plaquette()
        
        for _ in range(10):
            lattice.metropolis_update(0, 0, 0, epsilon=0.1)
        
        plaq_after = lattice.average_plaquette()
        # Plaquette should be a valid number
        assert isinstance(plaq_after, (float, np.floating))


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
