"""
Unit tests for gauge_groups module.
Tests gauge group operations and properties.
"""

import sys
import numpy as np
import pytest

sys.path.insert(0, '../src')

from gauge_groups import U1, U2, SU2, SU3, get_gauge_group


class TestU1:
    """Tests for U(1) gauge group."""
    
    def test_u1_initialization(self):
        """Test U(1) creation and properties."""
        u1 = U1()
        assert u1 is not None
    
    def test_u1_random_element(self):
        """Test generating random U(1) element."""
        u1 = U1()
        elem = u1.random_element()
        assert elem is not None
    
    def test_u1_identity(self):
        """Test U(1) identity element."""
        u1 = U1()
        identity = u1.identity()
        assert identity is not None


class TestSU2:
    """Tests for SU(2) gauge group."""
    
    def test_su2_initialization(self):
        """Test SU(2) creation."""
        su2 = SU2()
        assert su2 is not None
    
    def test_su2_random_element(self):
        """Test generating random SU(2) element."""
        su2 = SU2()
        elem = su2.random_element()
        assert elem is not None
        assert elem.shape == (2, 2)
    
    def test_su2_identity(self):
        """Test SU(2) identity element."""
        su2 = SU2()
        identity = su2.identity()
        assert identity is not None
        # Identity should be 2x2
        assert identity.shape == (2, 2)
    
    def test_su2_determinant(self):
        """Test SU(2) determinant."""
        su2 = SU2()
        elem = su2.random_element()
        det = np.linalg.det(elem)
        # SU(2) elements should have det = 1
        assert np.abs(det - 1.0) < 1e-5


class TestGetGaugeGroup:
    """Tests for gauge group factory function."""
    
    def test_get_u1(self):
        """Test getting U(1) group."""
        gg = get_gauge_group('U1')
        assert isinstance(gg, U1)
    
    def test_get_su2(self):
        """Test getting SU(2) group."""
        gg = get_gauge_group('SU2')
        assert isinstance(gg, SU2)
    
    def test_get_invalid_group(self):
        """Test error handling for invalid group."""
        with pytest.raises((ValueError, KeyError)):
            get_gauge_group('INVALID')


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
