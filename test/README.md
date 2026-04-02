# Test Suite - Gauge Diffusion Models

Comprehensive unit and integration tests for the gauge equivariant diffusion models project.

## Quick Start

Run all tests:
```bash
cd gauge_diffusion/test
python3 run_tests.py
```

Run a single test file:
```bash
pytest test_gauge_groups.py -v
```

## Test Files

### Unit Tests

#### `test_gauge_groups.py`
Tests for gauge group operations (U(1), U(2), SU(2), SU(3)).
- Gauge group creation
- Random element generation
- Identity elements
- Group properties (determinant, trace, etc.)

**Classes:**
- `TestU1` - U(1) group tests
- `TestSU2` - SU(2) group tests
- `TestGetGaugeGroup` - Factory function tests

#### `test_lattice.py`
Tests for 2D lattice gauge theory.
- Lattice initialization
- Vector conversions (lattice ↔ vector)
- Plaquette measurements
- Metropolis-Hastings updates

**Classes:**
- `TestLatticeCreation` - Lattice initialization
- `TestLatticeOperations` - Vector ops and measurements
- `TestMetropolisUpdate` - Sampling updates

#### `test_training.py`
Tests for training data generation.
- Monte Carlo field generation
- Thermalization
- Sample generation
- Dataset creation and handling

**Classes:**
- `TestGaugeFieldGenerator` - MC field generation
- `TestGaugeDataset` - Dataset operations

#### `test_diffusion_model.py`
Tests for diffusion models.
- Model creation and initialization
- Forward passes through score network
- Loss computation
- Training steps

**Classes:**
- `TestGaugeDiffusion` - Diffusion model
- `TestDiffusionTrainer` - Training loop

#### `test_observables.py`
Tests for observable measurements.
- Lattice to matrix conversions
- Plaquette measurements
- Action energy
- Topological susceptibility
- Combined measurements

**Classes:**
- `TestObservables` - Observable measurements
- `TestMeasureAll` - Combined measurements

### Integration Tests

#### `test_integration.py`
End-to-end tests spanning multiple modules.
- Generate configs and measure observables
- Multiple lattice sizes
- Multiple coupling constants
- Error handling and edge cases

**Classes:**
- `TestEndToEnd` - Full pipeline tests
- `TestErrorHandling` - Error cases

## Test Suite Runner

### `run_tests.py`

Master test orchestrator that:
- Discovers all test files automatically
- Runs tests with timing information
- Generates comprehensive reports
- Tracks pass/fail status
- Outputs JSON report

**Usage:**
```bash
python3 run_tests.py
```

**Features:**
- Automatic test discovery
- Timeout protection (300s per file)
- Summary statistics
- Failure details
- JSON report generation

## Running Tests

### Run All Tests
```bash
python3 run_tests.py
```

### Run Specific Module
```bash
pytest test_lattice.py -v
```

### Run Specific Test Class
```bash
pytest test_lattice.py::TestLatticeCreation -v
```

### Run Specific Test
```bash
pytest test_lattice.py::TestLatticeCreation::test_lattice_creation_4x4 -v
```

### Run with Coverage
```bash
pytest --cov=../src test_*.py
```

### Run with Verbose Output
```bash
pytest -vv test_*.py
```

## Test Coverage

Current test coverage by module:

- **gauge_groups.py**: ✅ U1, U2, SU2, SU3 creation, operations
- **lattice.py**: ✅ Initialization, operations, Metropolis updates
- **training.py**: ✅ Field generation, thermalization, datasets
- **diffusion_model.py**: ✅ Model creation, forward pass, loss
- **observables.py**: ✅ Measurements, conversions, statistics
- **maala_sampler.py**: ⏳ Planned
- **equivariant_layers.py**: ⏳ Planned
- **monte_carlo.py**: ⏳ Planned

## Dependencies

Tests require:
- `pytest` - Test framework
- `torch` - Neural networks
- `numpy` - Numerical computing
- `scipy` - Scientific computing

Install with:
```bash
pip install pytest torch numpy scipy
```

## Test Report

After running tests, check `test_report.json` for:
- Execution timestamp
- File-by-file results
- Success/failure counts
- Execution times
- Return codes

Example report structure:
```json
{
  "timestamp": "2026-04-02T22:55:00",
  "total_files": 6,
  "successful_files": 6,
  "failed_files": 0,
  "total_time": 45.32,
  "results": {
    "test_gauge_groups.py": {
      "success": true,
      "elapsed": 6.5,
      "passed": 4,
      "failed": 0,
      "returncode": 0
    }
  }
}
```

## Adding New Tests

To add tests for a new module:

1. Create `test_module_name.py`
2. Import required modules
3. Define test classes (groups of related tests)
4. Define test methods (start with `test_`)
5. Use assertions to verify behavior
6. Run tests: `pytest test_module_name.py -v`

Example:
```python
import pytest
from my_module import MyClass

class TestMyClass:
    def test_creation(self):
        obj = MyClass()
        assert obj is not None
    
    def test_method(self):
        obj = MyClass()
        result = obj.do_something()
        assert result == expected_value
```

## CI/CD Integration

These tests are designed to be run:
- Before commits (pre-commit hook)
- In CI/CD pipelines (GitHub Actions, etc.)
- Before releases (quality gate)

Example GitHub Actions:
```yaml
- name: Run tests
  run: cd gauge_diffusion/test && python3 run_tests.py
```

## Debugging Tests

### View Detailed Failure Info
```bash
pytest test_file.py -vv -s
```

### Drop into Debugger on Failure
```bash
pytest --pdb test_file.py
```

### Show Print Statements
```bash
pytest -s test_file.py
```

### Stop on First Failure
```bash
pytest -x test_file.py
```

## Performance

Typical test execution times:
- Unit tests: ~1-2 seconds each
- Integration tests: ~3-5 seconds
- Full suite: ~20-30 seconds

## Continuous Improvement

Tests should be updated when:
- Adding new features (add corresponding tests)
- Fixing bugs (add regression test)
- Refactoring code (update affected tests)
- Changing APIs (update interface tests)

## Support

For issues with tests:
1. Check test output for specific failure
2. Run failing test with `-vv -s` flags
3. Review test code for assumptions
4. Check module imports and paths
5. Verify dependencies are installed

## Next Steps

To improve test coverage:
- [ ] Add MALA sampler tests
- [ ] Add equivariant layer tests
- [ ] Add Monte Carlo tests
- [ ] Add performance benchmarks
- [ ] Add stress tests
- [ ] Add property-based tests

---

**Status**: ✅ Core tests implemented and passing
**Last Updated**: April 2, 2026
**Version**: 1.0
