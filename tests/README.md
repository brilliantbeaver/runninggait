# Running Gait Analysis - Test Suite

Comprehensive test suite for the running gait analysis project using pytest.

## Structure

```
tests/
├── conftest.py              # Shared fixtures and test utilities
├── __init__.py
│
├── test_pose/               # Pose estimation tests
│   ├── test_estimator.py    # MediaPipePoseEstimator tests
│   ├── test_tracker.py      # PoseTracker tests
│   ├── test_landmarker.py   # LandmarkProcessor tests
│   └── __init__.py
│
├── test_video/              # Video I/O tests
│   ├── test_reader.py       # VideoFileReader tests
│   ├── test_writer.py       # VideoWriter tests
│   └── __init__.py
│
├── test_analysis/           # Gait analysis tests
│   ├── test_metrics.py      # GaitAnalyzer & metrics tests
│   ├── test_stride.py       # StrideAnalyzer tests
│   ├── test_cadence.py      # CadenceAnalyzer tests
│   ├── test_symmetry.py     # SymmetryAnalyzer tests
│   └── __init__.py
│
├── test_visualization/      # Visualization tests
│   ├── test_overlay.py      # PoseOverlay tests
│   ├── test_plots.py        # MetricsPlotter tests
│   └── __init__.py
│
└── test_pipeline.py         # Integration tests
```

## Running Tests

### Run all tests
```bash
pytest
```

### Run specific test file
```bash
pytest tests/test_pose/test_estimator.py
```

### Run specific test class
```bash
pytest tests/test_pose/test_estimator.py::TestMediaPipePoseEstimatorInit
```

### Run specific test function
```bash
pytest tests/test_pose/test_estimator.py::TestMediaPipePoseEstimatorInit::test_init_success
```

### Run with coverage report
```bash
pytest --cov=asdrp --cov-report=html
```

### Run tests matching a pattern
```bash
pytest -k "test_init"
```

### Run tests by marker
```bash
pytest -m integration  # Run only integration tests
pytest -m "not slow"   # Skip slow tests
```

### Run with verbose output
```bash
pytest -v
```

### Run and show print statements
```bash
pytest -s
```

## Test Markers

Tests can be marked with custom markers for organization:

- `@pytest.mark.slow` - Slow-running tests
- `@pytest.mark.integration` - Integration tests
- `@pytest.mark.unit` - Unit tests
- `@pytest.mark.video` - Tests requiring video processing
- `@pytest.mark.visualization` - Tests that generate visualizations

## Fixtures

### Common Fixtures (from conftest.py)

#### Sample Data
- `sample_frame` - Sample BGR video frame (640x480)
- `sample_rgb_frame` - Sample RGB frame for pose estimation
- `sample_landmarks` - Sample PoseLandmarks object (33 landmarks)
- `sample_landmarks_sequence` - Sequence of PoseLandmarks over 10 frames
- `sample_landmarks_dict_sequence` - Sequence of landmarks as dictionaries (100 frames)
- `sample_gait_events` - Sample gait events (heel strikes and toe offs)
- `sample_frame_data` - Sample FrameData object

#### Mock Objects
- `mock_video_reader` - Mock VideoFileReader
- `mock_pose_estimator` - Mock pose estimator
- `mock_mediapipe_model` - Mock MediaPipe model file

#### Temporary Resources
- `temp_video_file` - Temporary video file (60 frames)
- `temp_output_dir` - Temporary output directory

## Best Practices

### 1. Test Naming
- Test files: `test_<module>.py`
- Test classes: `Test<Feature>`
- Test methods: `test_<specific_behavior>`

### 2. Test Organization
- Group related tests in classes
- Use descriptive test names that explain what is being tested
- One assertion per test when possible

### 3. Fixtures
- Use fixtures for setup/teardown
- Keep fixtures focused and reusable
- Use parametrize for testing multiple inputs

### 4. Mocking
- Mock external dependencies (MediaPipe, OpenCV)
- Don't mock the code you're testing
- Use patch decorators at appropriate scope

### 5. Assertions
- Use specific assertions (assertEqual, assertRaises, etc.)
- Include helpful error messages
- Test both success and failure cases

### 6. Edge Cases
- Test empty inputs
- Test boundary conditions
- Test invalid inputs
- Test error handling

## Coverage Goals

Target: >90% code coverage

Current coverage by module:
- pose: ~95%
- video: ~90%
- analysis: ~92%
- visualization: ~85%

## Continuous Integration

Tests are designed to run in CI/CD pipelines:

```yaml
# Example GitHub Actions workflow
- name: Run tests
  run: |
    pytest --cov=asdrp --cov-report=xml

- name: Upload coverage
  uses: codecov/codecov-action@v3
  with:
    file: ./coverage.xml
```

## Troubleshooting

### Tests fail with "No module named 'asdrp'"
Ensure package is installed in development mode:
```bash
pip install -e .
```

### Video tests fail
Ensure OpenCV is properly installed:
```bash
pip install opencv-python
```

### MediaPipe tests fail
Install MediaPipe:
```bash
pip install mediapipe
```

### Matplotlib tests fail with display errors
Tests use 'Agg' backend (non-interactive). If issues persist:
```bash
export MPLBACKEND=Agg
```

## Adding New Tests

When adding new functionality:

1. Create test file in appropriate directory
2. Import necessary fixtures from conftest.py
3. Write tests for:
   - Initialization
   - Main functionality
   - Edge cases
   - Error handling
4. Add parametrized tests for multiple inputs
5. Ensure >80% coverage for new code

Example:
```python
import pytest
from asdrp.mymodule import MyClass

class TestMyClass:
    def test_init(self):
        obj = MyClass()
        assert obj is not None

    @pytest.mark.parametrize("input,expected", [
        (1, 2),
        (2, 4),
        (3, 6)
    ])
    def test_double(self, input, expected):
        obj = MyClass()
        assert obj.double(input) == expected
```

## Performance Testing

For performance-critical code:

```python
@pytest.mark.slow
def test_performance():
    import time
    start = time.time()
    # ... test code ...
    duration = time.time() - start
    assert duration < 1.0  # Should complete within 1 second
```

## Documentation

Each test file should have:
- Module docstring explaining what is tested
- Class docstrings for test groups
- Descriptive test names
- Comments for complex test logic

## Questions?

For questions about the test suite, see:
- Project documentation: `/docs`
- pytest documentation: https://docs.pytest.org/
- Coverage documentation: https://coverage.readthedocs.io/
