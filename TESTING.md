# Testing Guide - Running Gait Analysis

Comprehensive testing documentation for the running gait analysis project.

## Quick Start

```bash
# Run all tests
./run_tests.sh

# Run with coverage report
./run_tests.sh -v

# Run specific test file
pytest tests/test_pose/test_estimator.py

# Run tests matching a keyword
./run_tests.sh -k "test_init"
```

## Test Suite Overview

### Statistics
- **Total Test Files:** 13
- **Total Lines of Test Code:** ~4,000
- **Coverage Target:** >90%
- **Test Categories:** Unit tests, Integration tests, Edge cases

### Test Structure

```
tests/
├── conftest.py                    # Shared fixtures (10+ fixtures)
│
├── test_pose/                     # Pose Estimation Tests
│   ├── test_estimator.py          # ~35 tests for MediaPipePoseEstimator
│   ├── test_tracker.py            # ~30 tests for PoseTracker
│   └── test_landmarker.py         # ~25 tests for LandmarkProcessor
│
├── test_video/                    # Video I/O Tests
│   ├── test_reader.py             # ~30 tests for VideoFileReader
│   └── test_writer.py             # ~35 tests for VideoWriter
│
├── test_analysis/                 # Gait Analysis Tests
│   ├── test_metrics.py            # ~20 tests for GaitAnalyzer
│   ├── test_stride.py             # ~30 tests for StrideAnalyzer
│   ├── test_cadence.py            # ~15 tests for CadenceAnalyzer
│   └── test_symmetry.py           # ~20 tests for SymmetryAnalyzer
│
├── test_visualization/            # Visualization Tests
│   ├── test_overlay.py            # ~20 tests for PoseOverlay
│   └── test_plots.py              # ~20 tests for MetricsPlotter
│
└── test_pipeline.py               # ~15 integration tests
```

## Test Coverage by Module

### Pose Module
- **MediaPipePoseEstimator** - Comprehensive testing including:
  - Initialization validation (invalid paths, confidence ranges, running modes)
  - Single frame estimation (success, failures, no pose detected)
  - Batch processing
  - Video mode
  - Resource cleanup
  - Context manager usage

- **PoseTracker** - Testing includes:
  - Initialization with various window sizes and sigma values
  - Adding detections (None handling, window overflow)
  - Temporal smoothing (Gaussian, average, median)
  - Interpolation for missing frames
  - History management

- **LandmarkProcessor** - Testing includes:
  - Joint angle calculations (straight, right angle, custom angles)
  - Distance measurements (hip width, leg length, world coordinates)
  - Normalization to reference landmarks
  - Midpoint calculations
  - Velocity calculations
  - Visibility checking

### Video Module
- **VideoFileReader** - Testing includes:
  - File validation (nonexistent, invalid files)
  - Property retrieval (FPS, frame count, resolution, duration)
  - Frame reading (sequential, all frames, after end)
  - Seeking (forward, backward, bounds checking)
  - Context manager and resource cleanup

- **VideoWriter** - Testing includes:
  - Initialization validation (FPS, frame size, codecs)
  - Frame writing (numpy arrays, FrameData objects)
  - Dimension validation
  - Batch writing
  - Grayscale videos
  - Annotated videos
  - Context manager usage

### Analysis Module
- **GaitAnalyzer** - Testing includes:
  - Calculator management
  - Event propagation between calculators
  - Result aggregation
  - Empty sequence handling

- **StrideAnalyzer** - Testing includes:
  - Heel strike detection
  - Toe off detection
  - Stride time calculations
  - Stride length calculations
  - Phase duration (stance, swing)
  - Side-specific metrics
  - Event validation and filtering

- **CadenceAnalyzer** - Testing includes:
  - Cadence from events
  - Cadence from landmarks (fallback)
  - Instantaneous cadence calculation
  - Cadence variability analysis
  - Left/right foot separation

- **SymmetryAnalyzer** - Testing includes:
  - Symmetry index calculations
  - Temporal symmetry (stride times, stance times)
  - Spatial symmetry (stride lengths)
  - Kinematic symmetry (joint angles, ROM)
  - Side comparisons

### Visualization Module
- **PoseOverlay** - Testing includes:
  - Landmark drawing with visibility filtering
  - Connection drawing
  - Complete pose drawing
  - Angle visualization
  - Gait event markers
  - Information panels

- **MetricsPlotter** - Testing includes:
  - Angle plots over time
  - Gait cycle plots
  - Symmetry plots
  - Stride metrics plots
  - Correlation heatmaps
  - Comparison plots
  - Various DPI and figure sizes

### Integration Tests
- Video to metrics pipeline
- Pose estimation with tracking
- Complete analysis workflow
- Error handling across components
- Consistency and reproducibility

## Key Features of Test Suite

### 1. Comprehensive Fixtures
- Sample frames (BGR, RGB)
- Sample landmarks (individual, sequences, dictionaries)
- Mock objects (video readers, pose estimators)
- Temporary resources (videos, output directories)

### 2. Parametrized Tests
```python
@pytest.mark.parametrize("confidence", [0.0, 0.3, 0.5, 0.7, 1.0])
def test_valid_confidence_values(mock_mediapipe_model, confidence):
    # Test runs 5 times with different confidence values
```

### 3. Edge Case Testing
- Empty inputs
- None values
- Boundary conditions
- Invalid parameters
- Missing data
- Low visibility landmarks

### 4. Error Handling
- FileNotFoundError for missing files
- ValueError for invalid parameters
- RuntimeError for processing failures
- Graceful degradation

### 5. Mock Usage
- MediaPipe API mocking
- Video I/O mocking
- Avoiding external dependencies in unit tests

### 6. Integration Testing
- End-to-end workflows
- Component interaction
- Pipeline consistency
- Real-world scenarios

## Running Tests

### Basic Commands

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/test_pose/test_estimator.py

# Run specific test class
pytest tests/test_pose/test_estimator.py::TestMediaPipePoseEstimatorInit

# Run specific test
pytest tests/test_pose/test_estimator.py::test_init_success
```

### Using the Test Runner Script

```bash
# Run all tests with coverage
./run_tests.sh

# Verbose output
./run_tests.sh -v

# Very verbose (show all details)
./run_tests.sh -vv

# Show print statements
./run_tests.sh -s

# Run unit tests only
./run_tests.sh --unit

# Run integration tests only
./run_tests.sh --integration

# Skip slow tests
./run_tests.sh --fast

# Run tests matching keyword
./run_tests.sh -k "test_init"

# Run tests with specific marker
./run_tests.sh -m integration

# Run without coverage
./run_tests.sh --no-cov
```

### Advanced Usage

```bash
# Run tests and stop at first failure
pytest -x

# Run last failed tests only
pytest --lf

# Run tests in parallel (requires pytest-xdist)
pytest -n auto

# Generate JUnit XML report
pytest --junitxml=test-results.xml

# Run with specific markers
pytest -m "not slow and not integration"
```

## Code Coverage

### Viewing Coverage Reports

```bash
# Run tests with coverage
pytest --cov=asdrp --cov-report=html

# Open HTML report
open htmlcov/index.html  # macOS
xdg-open htmlcov/index.html  # Linux
```

### Coverage Configuration

Coverage settings in `pytest.ini`:
- Minimum coverage: 80%
- Source: asdrp package
- Excludes: tests, __init__.py files
- Reports: HTML, terminal, XML

### Current Coverage Targets

| Module | Target | Tests |
|--------|--------|-------|
| pose | >95% | 90 tests |
| video | >90% | 65 tests |
| analysis | >92% | 85 tests |
| visualization | >85% | 40 tests |

## Best Practices Applied

### Test Organization
- Tests grouped by module
- Classes for related test groups
- Descriptive test names
- Clear test documentation

### Fixture Usage
- Reusable fixtures in conftest.py
- Scoped fixtures (function, class, module)
- Parameterized fixtures
- Temporary resource cleanup

### Assertions
- Specific assertions
- Helpful error messages
- Multiple assertions only when related
- Context-aware error messages

### Mocking
- External dependencies mocked
- Internal code not mocked
- Proper mock scope
- Mock verification

### Parametrization
- Multiple input testing
- Edge case coverage
- Reduce code duplication
- Clear parameter naming

## Continuous Integration

### GitHub Actions Example

```yaml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest

    steps:
    - uses: actions/checkout@v2

    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: '3.9'

    - name: Install dependencies
      run: |
        pip install -e .
        pip install pytest pytest-cov

    - name: Run tests
      run: ./run_tests.sh

    - name: Upload coverage
      uses: codecov/codecov-action@v3
      with:
        file: ./coverage.xml
```

## Troubleshooting

### Common Issues

**ModuleNotFoundError: No module named 'asdrp'**
```bash
pip install -e .
```

**Video tests failing**
```bash
pip install opencv-python
```

**MediaPipe tests failing**
```bash
pip install mediapipe
```

**Matplotlib backend errors**
```bash
export MPLBACKEND=Agg
```

**Permission denied on run_tests.sh**
```bash
chmod +x run_tests.sh
```

## Adding New Tests

### Template for New Test File

```python
"""
Tests for NewModule.

This module tests the NewModule functionality including
feature1, feature2, and feature3.
"""

import pytest
from asdrp.module import NewClass


class TestNewClassInit:
    """Test NewClass initialization."""

    def test_init_default(self):
        """Test initialization with default parameters."""
        obj = NewClass()
        assert obj is not None

    def test_init_invalid_param(self):
        """Test initialization with invalid parameter."""
        with pytest.raises(ValueError):
            NewClass(param=-1)


class TestNewClassMethods:
    """Test NewClass methods."""

    def test_method_success(self, sample_fixture):
        """Test method with valid input."""
        obj = NewClass()
        result = obj.method(sample_fixture)
        assert result is not None

    @pytest.mark.parametrize("input,expected", [
        (1, 2),
        (2, 4),
        (3, 6)
    ])
    def test_method_parametrized(self, input, expected):
        """Test method with various inputs."""
        obj = NewClass()
        assert obj.double(input) == expected
```

## Performance Testing

For performance-critical code:

```python
@pytest.mark.slow
def test_performance_metric():
    """Test that critical operation completes in reasonable time."""
    import time

    start = time.time()

    # ... test code ...

    duration = time.time() - start
    assert duration < 1.0, f"Operation too slow: {duration:.2f}s"
```

## Test Maintenance

### Regular Tasks
- Update tests when adding features
- Maintain >80% coverage
- Fix flaky tests immediately
- Update fixtures when data structures change
- Review and refactor duplicate test code

### Test Review Checklist
- [ ] Tests are fast (unit tests < 1s)
- [ ] Tests are isolated (no dependencies)
- [ ] Tests are deterministic (no random failures)
- [ ] Tests have clear names
- [ ] Tests test one thing
- [ ] Edge cases covered
- [ ] Error cases tested
- [ ] Mocks are appropriate

## Resources

- [pytest Documentation](https://docs.pytest.org/)
- [pytest-cov Documentation](https://pytest-cov.readthedocs.io/)
- [Python unittest.mock](https://docs.python.org/3/library/unittest.mock.html)
- [Test-Driven Development](https://en.wikipedia.org/wiki/Test-driven_development)
