# System Architecture

## Overview

The Running Gait Analysis project is built on a modular architecture that separates concerns into distinct layers:

1. **Pose Estimation Layer** - Detects human pose landmarks from video frames
2. **Video Processing Layer** - Handles video I/O operations
3. **Analysis Layer** - Computes biomechanical metrics from pose data
4. **Visualization Layer** - Renders analysis results and overlays

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                     Application Layer                        │
│              (Notebooks, Scripts, Examples)                  │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                    Core Modules (asdrp)                      │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐   │
│  │     Pose      │  │     Video     │  │  Visualization│   │
│  │   Estimation  │  │   Processing  │  │               │   │
│  ├───────────────┤  ├───────────────┤  ├───────────────┤   │
│  │ • Base        │  │ • Reader      │  │ • Overlay     │   │
│  │ • Estimator   │  │ • Writer      │  │ • Plots       │   │
│  │ • Landmarker  │  │ • Frame       │  │ • Report      │   │
│  │ • Tracker     │  │               │  │               │   │
│  └───────────────┘  └───────────────┘  └───────────────┘   │
│                                                               │
│  ┌───────────────────────────────────────────────────────┐  │
│  │              Analysis Engine                          │  │
│  ├───────────────────────────────────────────────────────┤  │
│  │ • Metrics (Base classes & orchestration)              │  │
│  │ • Stride Analysis (Heel strike, toe off detection)    │  │
│  │ • Cadence Analysis (Steps per minute)                 │  │
│  │ • Symmetry Analysis (Left-right comparison)           │  │
│  └───────────────────────────────────────────────────────┘  │
│                                                               │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                  External Dependencies                       │
├─────────────────────────────────────────────────────────────┤
│  • MediaPipe (Pose Landmarker)                              │
│  • OpenCV (Video I/O, visualization)                         │
│  • NumPy (Numerical operations)                              │
│  • SciPy (Signal processing)                                 │
│  • Pandas (Data management)                                  │
│  • Matplotlib/Seaborn (Plotting)                             │
└─────────────────────────────────────────────────────────────┘
```

## Module Design

### 1. Pose Estimation Module (`asdrp/pose/`)

**Purpose:** Detect and track human pose landmarks using MediaPipe.

**Components:**

- **`base.py`** - Abstract base classes and data structures
  - `PoseLandmarks` - Dataclass containing landmark coordinates, visibility, and metadata
  - `PoseLandmarkIndex` - Enum defining 33 MediaPipe landmark indices
  - `BasePoseEstimator` - Abstract interface for pose estimators

- **`estimator.py`** - MediaPipe implementation
  - `MediaPipePoseEstimator` - Concrete implementation using MediaPipe Pose Landmarker
  - Supports both IMAGE and VIDEO modes
  - Batch processing capabilities

- **`landmarker.py`** - Utility functions for landmark processing
  - `LandmarkProcessor` - Static methods for geometric calculations
    - Joint angle calculation
    - Distance measurement
    - Velocity computation
    - Visibility checking
    - Normalization to reference distance

- **`tracker.py`** - Pose tracking across frames (extensible)

**Design Patterns:**
- **Abstract Factory Pattern:** `BasePoseEstimator` allows swapping implementations
- **Dataclass Pattern:** `PoseLandmarks` for immutable data containers
- **Context Manager:** Automatic resource cleanup with `with` statements

### 2. Video Processing Module (`asdrp/video/`)

**Purpose:** Handle video file I/O and frame management.

**Components:**

- **`frame.py`** - Frame data container
  - `FrameData` - Encapsulates frame image, timestamp, and metadata

- **`reader.py`** - Video reading functionality
  - `BaseVideoReader` - Abstract interface for video readers
  - `VideoFileReader` - OpenCV-based video file reader
  - Features: seeking, frame counting, metadata extraction

- **`writer.py`** - Video writing functionality
  - Video encoding with configurable codecs
  - Frame overlay and annotation support

**Design Patterns:**
- **Strategy Pattern:** Abstracted readers/writers for different video sources
- **Iterator Pattern:** Frame-by-frame video processing
- **Context Manager:** Automatic file handle cleanup

### 3. Analysis Module (`asdrp/analysis/`)

**Purpose:** Compute biomechanical gait metrics from pose landmarks.

**Components:**

- **`metrics.py`** - Core data structures and orchestration
  - `GaitEvent` - Represents gait cycle events (heel strike, toe off)
  - `GaitMetrics` - Comprehensive metrics container
  - `BaseMetricCalculator` - Abstract base for metric calculators
  - `GaitAnalyzer` - Orchestrator that coordinates multiple calculators

- **`stride.py`** - Stride analysis
  - `StrideAnalyzer` - Detects gait events using kinematic analysis
  - Heel strike detection via vertical position/velocity analysis
  - Toe off detection using foot trajectory
  - Stride length and timing calculations
  - Stance/swing phase duration

- **`cadence.py`** - Cadence analysis
  - `CadenceAnalyzer` - Calculates steps per minute
  - Instantaneous cadence tracking
  - Cadence variability analysis
  - Left/right foot separate metrics

- **`symmetry.py`** - Symmetry analysis
  - `SymmetryAnalyzer` - Quantifies left-right asymmetry
  - Temporal symmetry (timing)
  - Spatial symmetry (distances)
  - Kinematic symmetry (angles)

**Design Patterns:**
- **Strategy Pattern:** Pluggable metric calculators
- **Template Method:** `BaseMetricCalculator` defines common structure
- **Facade Pattern:** `GaitAnalyzer` provides simplified interface
- **Pipeline Pattern:** Sequential metric calculation with shared state

### 4. Visualization Module (`asdrp/visualization/`)

**Purpose:** Render analysis results and pose overlays on video frames.

**Components:**

- **`overlay.py`** - Real-time pose visualization
  - `PoseOverlay` - Draws landmarks and skeleton on frames
  - Gait event markers (foot strike, toe off)
  - Joint angle annotations
  - Information panels

- **`plots.py`** - Static plots and charts
  - Time-series plots (cadence, stride time)
  - Joint angle trajectories
  - Symmetry visualizations
  - Distribution plots

- **`report.py`** - Comprehensive analysis reports
  - Multi-page PDF generation
  - Summary statistics
  - Visualizations compilation

**Design Patterns:**
- **Builder Pattern:** Gradual construction of complex visualizations
- **Decorator Pattern:** Layered visual elements on frames

## Data Flow

### Video Analysis Pipeline

```
Video File
    │
    ▼
VideoFileReader.read_frame()
    │
    ▼
Frame (BGR) → Convert to RGB
    │
    ▼
MediaPipePoseEstimator.estimate()
    │
    ▼
PoseLandmarks (33 points + visibility + world coords)
    │
    ▼
Accumulate sequence of landmarks
    │
    ▼
GaitAnalyzer.analyze(landmarks_sequence)
    │
    ├─→ StrideAnalyzer.calculate()
    │       │
    │       ├─→ Detect heel strikes
    │       ├─→ Detect toe offs
    │       └─→ Calculate stride metrics
    │
    ├─→ CadenceAnalyzer.calculate(events)
    │       │
    │       └─→ Calculate steps per minute
    │
    └─→ SymmetryAnalyzer.calculate(events)
            │
            └─→ Calculate symmetry indices
    │
    ▼
GaitMetrics (comprehensive results)
    │
    ├─→ Export to JSON/CSV
    │
    ├─→ Generate visualizations
    │
    └─→ Create report
```

## Design Decisions

### 1. Abstract Base Classes

**Decision:** Use ABC (Abstract Base Classes) for core interfaces.

**Rationale:**
- Ensures consistent API across implementations
- Facilitates testing with mock implementations
- Allows switching between different pose estimation backends (MediaPipe, OpenPose, etc.)
- Enforces contracts at development time

**Example:**
```python
class BasePoseEstimator(ABC):
    @abstractmethod
    def estimate(self, image, timestamp, frame_number) -> Optional[PoseLandmarks]:
        pass
```

### 2. Immutable Data Classes

**Decision:** Use `@dataclass` with type hints for data containers.

**Rationale:**
- Clear data structures with automatic `__init__`, `__repr__`
- Type safety with static analysis
- Validation via `__post_init__`
- Reduced boilerplate code

**Example:**
```python
@dataclass
class PoseLandmarks:
    landmarks: npt.NDArray[np.float32]
    visibility: npt.NDArray[np.float32]
    world_landmarks: npt.NDArray[np.float32]
    timestamp: float
    frame_number: int
```

### 3. Pipeline Architecture for Analysis

**Decision:** Sequential calculator pattern with event sharing.

**Rationale:**
- Modular: Each calculator is independent and testable
- Composable: Mix and match calculators as needed
- Efficient: Share computed events between calculators
- Extensible: Easy to add new metric calculators

**Example:**
```python
analyzer = GaitAnalyzer(fps=30.0)
analyzer.add_calculator(StrideAnalyzer(fps=30.0))
analyzer.add_calculator(CadenceAnalyzer(fps=30.0))
metrics = analyzer.analyze(landmarks_sequence)
```

### 4. Separation of Concerns

**Decision:** Strict module boundaries (pose, video, analysis, visualization).

**Rationale:**
- Each module has single responsibility
- Easy to test components in isolation
- Can replace implementations without affecting others
- Clear dependency graph

### 5. Context Manager Support

**Decision:** Implement `__enter__` and `__exit__` for resource management.

**Rationale:**
- Automatic cleanup of file handles, GPU resources
- Pythonic API
- Exception-safe resource management

**Example:**
```python
with VideoFileReader("video.mp4") as reader:
    with MediaPipePoseEstimator("model.task") as estimator:
        frame = reader.read_frame()
        landmarks = estimator.estimate(frame.image)
```

### 6. NumPy for Performance

**Decision:** Use NumPy arrays for all numerical operations.

**Rationale:**
- Vectorized operations are 10-100x faster than Python loops
- Interoperability with OpenCV, MediaPipe, SciPy
- Standard in scientific Python ecosystem
- Efficient memory usage

### 7. Signal Processing for Gait Events

**Decision:** Use SciPy's `find_peaks` and `savgol_filter` for event detection.

**Rationale:**
- Robust peak detection in noisy signals
- Smoothing reduces false positives
- Well-tested implementations
- Configurable parameters (prominence, distance)

## Extension Points

### Adding New Pose Estimators

1. Subclass `BasePoseEstimator`
2. Implement `estimate()` and `estimate_batch()`
3. Return `PoseLandmarks` objects
4. Register in module `__init__.py`

### Adding New Metric Calculators

1. Subclass `BaseMetricCalculator`
2. Implement `calculate(landmarks_sequence, events)`
3. Return dictionary of metrics
4. Add to `GaitAnalyzer` pipeline

### Adding New Visualizations

1. Create functions in `plots.py` or `overlay.py`
2. Follow OpenCV/Matplotlib conventions
3. Return numpy arrays or figure objects

## Performance Considerations

### Bottlenecks

1. **MediaPipe Inference:** ~30-50ms per frame on CPU
2. **Video Decoding:** ~10-20ms per frame
3. **Signal Processing:** ~1-5ms per video

### Optimizations

1. **Batch Processing:** Process multiple frames together
2. **GPU Acceleration:** Use MediaPipe GPU delegate
3. **Frame Skipping:** Analyze every Nth frame for faster processing
4. **Parallel Processing:** Process multiple videos concurrently

### Memory Usage

- **Landmarks per frame:** ~4KB (33 points × 3 coords × 2 spaces × 4 bytes)
- **Full video (30 fps, 10 sec):** ~1.2MB landmark data
- **Video frame in memory:** ~6MB (1920×1080×3 bytes)

## Testing Strategy

### Unit Tests

- Test each calculator independently
- Mock landmark sequences
- Verify metric calculations
- Edge cases (no detections, single frame)

### Integration Tests

- End-to-end pipeline tests
- Real video processing
- Validate against known ground truth
- Cross-platform compatibility

### Performance Tests

- Benchmark processing speed
- Memory profiling
- GPU vs CPU comparison

## Dependencies

### Core Dependencies

- **MediaPipe:** Pose estimation (MIT License)
- **OpenCV:** Video I/O and visualization (Apache 2.0)
- **NumPy:** Numerical computing (BSD)
- **SciPy:** Signal processing (BSD)
- **Pandas:** Data structures (BSD)

### Development Dependencies

- **pytest:** Testing framework
- **black:** Code formatting
- **ruff:** Linting
- **mypy:** Static type checking

## Future Enhancements

1. **Real-time Processing:** Webcam support with live analysis
2. **3D Visualization:** 3D pose rendering
3. **Machine Learning:** Injury risk prediction models
4. **Multi-person:** Track multiple runners simultaneously
5. **Mobile Support:** Run on mobile devices
6. **Cloud Integration:** Process videos in the cloud
