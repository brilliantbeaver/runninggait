# Gait Analysis Pipeline Usage Guide

## Overview

The `GaitAnalysisPipeline` class orchestrates the complete workflow for analyzing running gait from video data. This guide explains how to use the pipeline and its components.

## Quick Start

```python
from asdrp import GaitAnalysisPipeline
from asdrp.utils import create_default_config
from pathlib import Path

# Create configuration
config = create_default_config(
    video_path=Path("running_video.mp4"),
    model_path=Path("pose_landmarker.task"),
    output_directory=Path("./results")
)

# Run pipeline
pipeline = GaitAnalysisPipeline(config)
results = pipeline.run()

# Access results
print(f"Cadence: {results['metrics'].cadence:.1f} steps/min")
print(f"Report: {results['report_path']}")
```

## Pipeline Components

### 1. Utilities Module (`asdrp/utils/`)

#### geometry.py
Geometric calculation utilities for pose analysis:
- `calculate_angle()`: Calculate joint angles
- `euclidean_distance()`: Measure distances between points
- `calculate_velocity()`: Compute velocities
- `rotate_point_2d()`: Transform coordinates
- `calculate_centroid()`: Find center of mass
- And more...

#### smoothing.py
Signal processing for noise reduction:
- `gaussian_smooth()`: Gaussian filter
- `savitzky_golay()`: Savitzky-Golay filter (preserves features)
- `butterworth_filter()`: Frequency-based filtering
- `moving_average()`: Simple averaging
- `median_filter()`: Outlier removal
- `smooth_trajectory()`: Multi-dimensional smoothing
- `adaptive_smooth()`: Variable window smoothing
- `interpolate_missing_values()`: Gap filling

#### config.py
Type-safe configuration management:
- `VideoConfig`: Video input/output settings
- `PoseEstimationConfig`: Pose detection parameters
- `GaitAnalysisConfig`: Analysis settings
- `VisualizationConfig`: Output visualization options
- `PipelineConfig`: Master configuration
- `create_default_config()`: Quick setup helper

### 2. Main Pipeline (`asdrp/pipeline.py`)

The `GaitAnalysisPipeline` class coordinates:
1. Video reading
2. Pose estimation
3. Gait analysis
4. Visualization generation
5. Report creation

## Configuration Options

### Video Configuration

```python
from asdrp.utils import VideoConfig

video_config = VideoConfig(
    input_path=Path("video.mp4"),
    output_path=Path("output.mp4"),  # Optional
    fps=30.0,  # None = use source fps
    start_time=5.0,  # Start at 5 seconds
    end_time=20.0,  # End at 20 seconds
    max_frames=450,  # Process at most 450 frames
    scale_factor=1.0,  # 1.0 = no scaling
)
```

### Pose Estimation Configuration

```python
from asdrp.utils import PoseEstimationConfig

pose_config = PoseEstimationConfig(
    model_path=Path("pose_landmarker.task"),
    min_detection_confidence=0.5,  # [0, 1]
    min_tracking_confidence=0.5,  # [0, 1]
    running_mode="VIDEO",  # or "IMAGE"
    smooth_landmarks=True,
    smoothing_window=5,
)
```

### Gait Analysis Configuration

```python
from asdrp.utils import GaitAnalysisConfig

analysis_config = GaitAnalysisConfig(
    fps=30.0,
    calculate_cadence=True,
    calculate_stride=True,
    calculate_symmetry=True,
    calculate_kinematics=True,
    min_visibility=0.5,  # Minimum landmark confidence
    stride_detection_method="peak",  # or "threshold"
)
```

### Visualization Configuration

```python
from asdrp.utils import VisualizationConfig

viz_config = VisualizationConfig(
    create_overlay_video=True,
    create_plots=True,
    create_report=True,
    plot_cadence=True,
    plot_stride=True,
    plot_angles=True,
    plot_symmetry=True,
    output_format="png",  # or "pdf", "svg"
    dpi=150,
    video_codec="mp4v",
)
```

## Usage Patterns

### Pattern 1: Simple Run

```python
from asdrp import GaitAnalysisPipeline
from asdrp.utils import create_default_config

config = create_default_config(video_path, model_path)
pipeline = GaitAnalysisPipeline(config)
results = pipeline.run()
```

### Pattern 2: Context Manager

```python
with GaitAnalysisPipeline(config) as pipeline:
    results = pipeline.run()
    # Resources automatically cleaned up
```

### Pattern 3: Step-by-Step Control

```python
pipeline = GaitAnalysisPipeline(config)
pipeline.setup()
pipeline.process_video()
pipeline.analyze_gait()
pipeline.create_visualizations()
pipeline.generate_report()
pipeline.cleanup()
```

### Pattern 4: Custom Configuration

```python
from asdrp.utils import PipelineConfig, VideoConfig, PoseEstimationConfig

config = PipelineConfig(
    video=VideoConfig(input_path=video_path, start_time=5.0),
    pose=PoseEstimationConfig(model_path=model_path, min_detection_confidence=0.7),
    analysis=GaitAnalysisConfig(fps=30.0),
    visualization=VisualizationConfig(create_overlay_video=True),
    project_name="My Analysis",
    output_directory=Path("./output"),
    verbose=True,
)

pipeline = GaitAnalysisPipeline(config)
results = pipeline.run()
```

### Pattern 5: Save/Load Configuration

```python
# Save configuration to JSON
config.to_json(Path("config.json"))

# Load configuration from JSON
from asdrp.utils import PipelineConfig
config = PipelineConfig.from_json(Path("config.json"))
```

## Results Structure

```python
results = {
    'metrics': GaitMetrics(
        cadence=175.2,
        stride_length=2.1,
        stride_time=0.68,
        symmetry_index=0.95,
        # ... more metrics
    ),
    'visualizations': {
        'overlay_video': Path('output/overlay.mp4'),
        'plots': {
            'cadence': Path('output/cadence.png'),
            'stride': Path('output/stride.png'),
            # ...
        }
    },
    'report_path': Path('output/report.html'),
    'config': PipelineConfig(...)
}
```

## Accessing Results

```python
# Get metrics
metrics = results['metrics']
print(f"Cadence: {metrics.cadence:.1f} steps/min")
print(f"Stride time: {metrics.stride_time:.3f} s")
print(f"Symmetry: {metrics.symmetry_index:.3f}")

# Get side-specific metrics
print(f"Left stride: {metrics.left_metrics}")
print(f"Right stride: {metrics.right_metrics}")

# Get all events
for event in metrics.events:
    print(f"{event.event_type.value}: frame {event.frame_number}")

# Export to dictionary
metrics_dict = metrics.to_dict()
```

## Error Handling

```python
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)

try:
    pipeline = GaitAnalysisPipeline(config)
    results = pipeline.run()
except FileNotFoundError as e:
    print(f"File not found: {e}")
except ValueError as e:
    print(f"Invalid configuration: {e}")
except RuntimeError as e:
    print(f"Pipeline error: {e}")
finally:
    # Cleanup if needed
    if 'pipeline' in locals():
        pipeline.cleanup()
```

## Advanced Usage

### Using Individual Utilities

```python
from asdrp.utils import calculate_angle, smooth_trajectory
import numpy as np

# Calculate joint angle
hip = np.array([0.5, 0.5, 0.0])
knee = np.array([0.5, 0.7, 0.0])
ankle = np.array([0.5, 0.9, 0.0])
angle = calculate_angle(hip, knee, ankle)

# Smooth trajectory
trajectory = np.random.randn(100, 3)  # 100 frames, 3D coordinates
smoothed = smooth_trajectory(trajectory, method='savgol', window_length=11)
```

### Custom Analysis Workflow

```python
from asdrp.video import VideoFileReader
from asdrp.pose import MediaPipePoseEstimator
from asdrp.analysis import GaitAnalyzer, CadenceAnalyzer

# Read video
reader = VideoFileReader(video_path)

# Estimate poses
estimator = MediaPipePoseEstimator(model_path)
landmarks = []
while True:
    frame = reader.read_frame()
    if frame is None:
        break
    pose = estimator.estimate(frame.image)
    landmarks.append(pose)

# Analyze
analyzer = GaitAnalyzer(fps=30.0)
analyzer.add_calculator(CadenceAnalyzer(fps=30.0))
metrics = analyzer.analyze(landmarks)
```

## See Also

- `examples/pipeline_example.py` - Complete working examples
- `examples/gait_analysis_example.py` - Analysis-focused examples
- `examples/visualization_example.py` - Visualization examples
- API documentation in docstrings

## Tips

1. Use `create_default_config()` for quick setup
2. Enable verbose mode (`verbose=True`) during development
3. Use context managers for automatic cleanup
4. Save configurations to JSON for reproducibility
5. Check landmark visibility before analysis
6. Use smoothing for noisy landmark data
7. Monitor detection rate during processing

