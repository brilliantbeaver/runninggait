# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Running Gait Analysis is a Python framework for analyzing running biomechanics using MediaPipe Pose Landmarker. The system processes videos to extract pose landmarks, detect gait events (heel strikes, toe offs), compute biomechanical metrics (cadence, stride length, symmetry), and generate visualizations.

**Key Technologies:** Python 3.12+, MediaPipe, OpenCV, NumPy, SciPy, uv package manager

## Development Commands

### Environment Setup
```bash
# Install uv if needed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -e .

# Install with development dependencies
uv pip install -e ".[dev]"
```

### Testing
```bash
# Run all tests (includes coverage report)
pytest

# Run all tests using the custom test script
./run_tests.sh

# Run specific test modules
pytest tests/test_pose/
pytest tests/test_analysis/test_stride.py

# Run only unit tests (exclude integration tests)
./run_tests.sh --unit

# Run without coverage (faster)
./run_tests.sh --no-cov

# Run tests matching a keyword
pytest -k test_stride

# Skip slow tests
./run_tests.sh --fast

# Run with verbose output and show print statements
pytest -vv -s
```

**Note:** Tests require 80% coverage minimum (configured in pytest.ini).

### Code Quality
```bash
# Format code with black
black asdrp/

# Lint with ruff
ruff check asdrp/

# Type check with mypy
mypy asdrp/

# Run all quality checks before committing
black asdrp/ && ruff check asdrp/ && mypy asdrp/ && pytest
```

### Running Examples
```bash
# Basic gait analysis example
python examples/gait_analysis_example.py

# Video processing example
python examples/video_processing_example.py

# Full pipeline example
python examples/pipeline_example.py

# Quick demo
python quick_demo.py
```

## Architecture

### Module Structure

The codebase follows a **layered architecture** with strict separation of concerns:

```
asdrp/
├── pose/           # Pose estimation layer
├── video/          # Video I/O layer
├── analysis/       # Gait metrics computation layer
├── visualization/  # Rendering and reporting layer
├── utils/          # Configuration and utilities
└── pipeline.py     # Orchestration layer
```

### Data Flow Pipeline

```
Video File
    ↓
VideoFileReader → Frames (BGR)
    ↓
Convert to RGB
    ↓
MediaPipePoseEstimator → PoseLandmarks (33 points + world coords)
    ↓
Accumulate landmarks_sequence
    ↓
GaitAnalyzer → Orchestrates multiple calculators:
    ├── StrideAnalyzer → Detect heel strikes/toe offs, compute stride metrics
    ├── CadenceAnalyzer → Calculate steps per minute
    └── SymmetryAnalyzer → Compare left/right asymmetry
    ↓
GaitMetrics (comprehensive results)
    ↓
Visualization → Overlay video, plots, HTML report
```

### Key Design Patterns

1. **Abstract Base Classes** - Core interfaces use ABC pattern for extensibility:
   - `BasePoseEstimator` - Allows swapping pose estimation backends
   - `BaseVideoReader` - Supports different video sources
   - `BaseMetricCalculator` - Enables pluggable metric calculators

2. **Pipeline Pattern** - `GaitAnalyzer` orchestrates multiple calculators sequentially:
   ```python
   analyzer = GaitAnalyzer(fps=30.0)
   analyzer.add_calculator(StrideAnalyzer(fps=30.0))
   analyzer.add_calculator(CadenceAnalyzer(fps=30.0))
   metrics = analyzer.analyze(landmarks_sequence)
   ```
   Events detected by `StrideAnalyzer` are shared with subsequent calculators.

3. **Context Managers** - All resource-heavy objects support `with` statements for automatic cleanup:
   ```python
   with VideoFileReader(path) as reader:
       with MediaPipePoseEstimator(model_path) as estimator:
           # Resources auto-cleaned on exit
   ```

4. **Immutable Dataclasses** - All data structures use `@dataclass` with type hints:
   - `PoseLandmarks` - Pose detection results
   - `GaitEvent` - Individual gait events
   - `GaitMetrics` - Complete analysis results
   - `PipelineConfig` - Configuration hierarchy

5. **Configuration Management** - Hierarchical config system in `utils/config.py`:
   - `VideoConfig`, `PoseEstimationConfig`, `GaitAnalysisConfig`, `VisualizationConfig`
   - Can load from dict/JSON or use `create_default_config()` helper

### Critical Implementation Details

**Pose Estimation:**
- Uses MediaPipe Pose Landmarker with 33 landmark points
- Provides both normalized coordinates (0-1) and world coordinates (meters)
- Supports IMAGE and VIDEO running modes
- Optional landmark smoothing with configurable window size

**Gait Event Detection (analysis/stride.py):**
- **Heel strikes** detected via vertical foot position/velocity analysis
- **Toe offs** detected using foot trajectory patterns
- Uses SciPy's `find_peaks` with prominence/distance constraints
- Applies `savgol_filter` for noise reduction
- Critical for all downstream metrics

**Analysis Metrics:**
- **Cadence**: Steps per minute, computed from heel strike timing
- **Stride**: Length (normalized), time, stance/swing phase durations
- **Symmetry**: Robinson's Index (SI = 1 - |L-R| / (0.5*(L+R)))
- **Kinematics**: Joint angles using vector dot product method

**Coordinate Systems:**
- MediaPipe returns normalized coords (0-1 relative to image) + world coords (meters, 3D)
- Use `world_landmarks` for accurate distance/angle calculations
- Use normalized coords for visualization overlays

### Extension Points

**Adding New Metric Calculators:**
1. Subclass `BaseMetricCalculator` in `analysis/metrics.py`
2. Implement `calculate(landmarks_sequence, events=None)` method
3. Return dictionary of metrics
4. Add to `GaitAnalyzer` pipeline via `add_calculator()`

**Adding New Pose Estimators:**
1. Subclass `BasePoseEstimator` in `pose/base.py`
2. Implement `estimate()` and `estimate_batch()` methods
3. Return `PoseLandmarks` objects with required fields

**Adding New Visualizations:**
- Add functions to `visualization/overlay.py` (real-time overlays)
- Add functions to `visualization/plots.py` (static plots)
- Follow OpenCV/Matplotlib conventions

## Important Files

- `asdrp/pipeline.py` - Main pipeline orchestration (558 lines)
- `asdrp/pose/estimator.py` - MediaPipe integration
- `asdrp/analysis/metrics.py` - Core metric data structures and base classes
- `asdrp/analysis/stride.py` - Gait event detection algorithms
- `asdrp/utils/config.py` - Configuration management system
- `pyproject.toml` - Dependencies and tool configuration
- `pytest.ini` - Test configuration with 80% coverage requirement

## MediaPipe Model Setup

The MediaPipe pose model is required but not checked into git:

```bash
# Model should be at: data/models/pose_landmarker.task
# Download if missing:
mkdir -p data/models
cd data/models
curl -LO https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task
```

Model file: `pose_landmarker_heavy.task` (~30MB)

## Performance Notes

- **Pose estimation**: ~30-50ms per frame on CPU (M1 MacBook Pro)
- **Video decoding**: ~10-20ms per frame
- **Analysis**: ~1-5ms per video
- **Memory**: ~4KB landmarks per frame, ~6MB per video frame in memory

For faster processing:
- Use GPU delegate for MediaPipe (if available)
- Process every Nth frame for quick analysis
- Use batch processing for multiple videos

## Testing Strategy

The test suite uses pytest with coverage reporting (80% minimum):

- **Unit tests**: Test individual calculators with mocked landmarks
- **Integration tests**: `test_pipeline.py` for end-to-end workflows
- **Test markers**: `@pytest.mark.slow`, `@pytest.mark.integration`, `@pytest.mark.unit`

Mock landmark sequences for testing can be generated without real videos.

## Code Style Conventions

- **Formatting**: Black with 100 character line length
- **Linting**: Ruff with Python 3.12 target
- **Type checking**: mypy with `disallow_untyped_defs=true`
- **Docstrings**: Google style with type hints in signatures
- **Imports**: Absolute imports preferred, grouped by stdlib/third-party/local

## Common Pitfall: Color Space Conversion

MediaPipe expects **RGB** images, but OpenCV loads videos as **BGR**:

```python
# ALWAYS convert before passing to estimator:
frame_data = reader.read_frame()
rgb_frame = cv2.cvtColor(frame_data.image, cv2.COLOR_BGR2RGB)
landmarks = estimator.estimate(rgb_frame)
```

## Dependencies Management

This project uses **uv** (not pip) for fast, reliable dependency management:
- Install packages: `uv pip install <package>`
- Add to pyproject.toml dependencies list
- Lock file: `uv.lock` (should be committed)

## Example Workflow

Typical development workflow for adding a new metric:

1. Create analyzer class in `asdrp/analysis/` inheriting from `BaseMetricCalculator`
2. Implement `calculate()` method returning dict of metrics
3. Add unit tests in `tests/test_analysis/`
4. Add to pipeline in `asdrp/analysis/__init__.py` exports
5. Run tests: `pytest tests/test_analysis/test_newmetric.py`
6. Format: `black asdrp/analysis/newmetric.py`
7. Type check: `mypy asdrp/analysis/newmetric.py`
8. Run full test suite: `./run_tests.sh`

## Documentation

Comprehensive docs in `docs/` directory:
- `architecture.md` - Detailed system design (424 lines)
- `user_guide.md` - End-user documentation
- `api_reference.md` - API documentation
- `examples.md` - Code examples and recipes
