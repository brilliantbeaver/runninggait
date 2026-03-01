# Running Gait Analysis

A comprehensive Python framework for analyzing running biomechanics using computer vision and pose estimation.

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

## Overview

This project provides tools to analyze running gait from video recordings using MediaPipe Pose Landmarker for pose estimation and advanced biomechanical analysis algorithms. It can detect gait events (heel strikes, toe offs), calculate metrics (cadence, stride length, symmetry), and generate comprehensive visualizations.

### Key Features

- **Pose Estimation:** Accurate 33-point pose detection using MediaPipe
- **Gait Event Detection:** Automatic detection of heel strikes and toe offs
- **Biomechanical Metrics:**
  - Cadence (steps per minute)
  - Stride length and stride time
  - Stance and swing phase durations
  - Joint angles (knee, hip, ankle)
  - Left-right symmetry analysis
- **Visualization:** Pose overlays, gait event markers, and metric plots
- **Extensible Architecture:** Easy to add custom metrics and analysis
- **Production Ready:** Type-safe, well-tested, and documented

### Use Cases

- **Coaching:** Analyze athlete running form and technique
- **Research:** Study running biomechanics and injury prevention
- **Rehabilitation:** Monitor recovery and gait patterns
- **Training:** Track running metrics over time
- **Education:** Learn about gait analysis and biomechanics

## Quick Start

### Installation with uv

```bash
# Clone the repository
git clone https://github.com/yourusername/runninggait.git
cd runninggait

# Create virtual environment and install
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -e .

# Download MediaPipe model
mkdir -p data/models
cd data/models
curl -LO https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task
cd ../..
```

### Basic Usage

```python
from asdrp.video import VideoFileReader
from asdrp.pose import MediaPipePoseEstimator
from asdrp.analysis import GaitAnalyzer, StrideAnalyzer, CadenceAnalyzer
import cv2

# Load video and initialize estimator
with VideoFileReader("running_video.mp4") as reader:
    with MediaPipePoseEstimator("data/models/pose_landmarker_heavy.task") as estimator:
        # Process frames
        landmarks_sequence = []
        while True:
            frame_data = reader.read_frame()
            if frame_data is None:
                break

            rgb_frame = cv2.cvtColor(frame_data.image, cv2.COLOR_BGR2RGB)
            landmarks = estimator.estimate(rgb_frame)

            if landmarks:
                landmarks_sequence.append(landmarks)

        # Analyze gait
        analyzer = GaitAnalyzer(fps=reader.get_fps())
        analyzer.add_calculator(StrideAnalyzer(fps=reader.get_fps()))
        analyzer.add_calculator(CadenceAnalyzer(fps=reader.get_fps()))

        metrics = analyzer.analyze(landmarks_sequence)

        # Print results
        print(f"Cadence: {metrics.cadence:.1f} steps/min")
        print(f"Stride Time: {metrics.stride_time:.3f} s")
        print(f"Symmetry Index: {metrics.symmetry_index:.3f}")
```

### Sample Output

```
Cadence: 180.5 steps/min
Stride Time: 0.667 s
Stride Length: 2.45 (normalized)
Stance Phase: 0.240 s
Swing Phase: 0.427 s
Symmetry Index: 0.932
Total Strides: 15
```

## Installation

### Prerequisites

- Python 3.12 or higher
- uv (Python package manager)

### Install uv

```bash
# On macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or with pip
pip install uv
```

### Install Project

```bash
# Standard installation
uv pip install -e .

# With development dependencies
uv pip install -e ".[dev]"
```

For detailed installation instructions, see [Setup Guide](docs/setup.md).

## Documentation

Comprehensive documentation is available in the `docs/` directory:

- **[Setup Guide](docs/setup.md)** - Installation and configuration
- **[User Guide](docs/user_guide.md)** - How to use the system
- **[API Reference](docs/api_reference.md)** - Complete API documentation
- **[Examples](docs/examples.md)** - Code examples and recipes
- **[Architecture](docs/architecture.md)** - System design and architecture
- **[Contributing](docs/contributing.md)** - How to contribute

## Project Structure

```
runninggait/
├── asdrp/                      # Main package
│   ├── pose/                   # Pose estimation module
│   │   ├── base.py            # Abstract base classes
│   │   ├── estimator.py       # MediaPipe implementation
│   │   ├── landmarker.py      # Landmark utilities
│   │   └── tracker.py         # Pose tracking
│   ├── video/                  # Video processing module
│   │   ├── reader.py          # Video reading
│   │   ├── writer.py          # Video writing
│   │   └── frame.py           # Frame data structures
│   ├── analysis/               # Gait analysis module
│   │   ├── metrics.py         # Core metrics and orchestration
│   │   ├── stride.py          # Stride analysis
│   │   ├── cadence.py         # Cadence analysis
│   │   └── symmetry.py        # Symmetry analysis
│   └── visualization/          # Visualization module
│       ├── overlay.py         # Pose overlays
│       ├── plots.py           # Static plots
│       └── report.py          # Report generation
├── data/                       # Data directory
│   ├── models/                # MediaPipe models
│   ├── videos/                # Sample videos
│   └── outputs/               # Analysis outputs
├── docs/                       # Documentation
├── examples/                   # Example scripts
│   ├── gait_analysis_example.py
│   ├── video_processing_example.py
│   └── visualization_example.py
├── tests/                      # Test suite
├── notebooks/                  # Jupyter notebooks
├── pyproject.toml             # Project configuration
└── README.md                  # This file
```

## Features in Detail

### Pose Estimation

- **MediaPipe Integration:** Leverages Google's MediaPipe for robust pose detection
- **33 Landmark Points:** Full body tracking including face, torso, and limbs
- **World Coordinates:** 3D coordinates in meters for accurate measurements
- **Visibility Scores:** Confidence scores for each detected landmark
- **Batch Processing:** Efficient processing of multiple frames

### Gait Analysis

#### Stride Detection
- Automatic heel strike detection using vertical position and velocity analysis
- Toe off detection using foot trajectory patterns
- Stride length calculation (normalized and metric)
- Stance and swing phase timing

#### Cadence Calculation
- Overall steps per minute
- Left and right foot separate cadence
- Instantaneous cadence tracking with sliding windows
- Cadence variability analysis (CV, standard deviation)

#### Symmetry Analysis
- Temporal symmetry (timing between left and right)
- Spatial symmetry (stride lengths)
- Kinematic symmetry (joint angles)
- Overall symmetry index (0-1 scale, 1 = perfect symmetry)

#### Joint Angle Analysis
- Knee flexion/extension angles
- Hip flexion/extension angles
- Ankle dorsiflexion/plantarflexion
- Maximum and minimum angles during gait cycle

### Visualization

- **Pose Overlays:** Draw skeleton and landmarks on video frames
- **Gait Event Markers:** Highlight heel strikes and toe offs
- **Angle Annotations:** Display joint angles on video
- **Information Panels:** Show real-time metrics on frames
- **Time-Series Plots:** Visualize metrics over time
- **Distribution Plots:** Analyze metric distributions
- **Comprehensive Reports:** Multi-page PDF reports with all analyses

## Examples

### Stride Analysis

```python
from asdrp.analysis import StrideAnalyzer

stride_analyzer = StrideAnalyzer(fps=30.0, min_stride_time=0.4, max_stride_time=1.5)
results = stride_analyzer.calculate(landmarks_sequence)

print(f"Detected {len(results['events'])} gait events")
print(f"Average stride time: {results['stride_time']:.3f} s")
```

### Joint Angle Calculation

```python
from asdrp.pose import LandmarkProcessor, PoseLandmarkIndex

knee_angle = LandmarkProcessor.get_joint_angle(
    landmarks,
    PoseLandmarkIndex.LEFT_HIP,
    PoseLandmarkIndex.LEFT_KNEE,
    PoseLandmarkIndex.LEFT_ANKLE,
    use_world_coordinates=True
)
print(f"Knee flexion: {knee_angle:.1f}°")
```

### Video Annotation

```python
from asdrp.visualization import PoseOverlay

overlay = PoseOverlay(landmark_color=(0, 255, 0))
annotated_frame = overlay.draw_pose(frame, landmark_points)
```

For more examples, see the [Examples Documentation](docs/examples.md) and the `examples/` directory.

## Performance

Typical performance on a modern laptop (M1 MacBook Pro):

- **Pose Detection:** ~30-50ms per frame (CPU)
- **Video Processing:** ~10-20ms per frame
- **Analysis:** ~1-5ms per video
- **Memory:** ~1-2MB per second of video (landmark data)

GPU acceleration available via MediaPipe GPU delegate.

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=asdrp --cov-report=html

# Run specific test file
pytest tests/test_stride.py

# Run tests in parallel
pytest -n auto
```

## Development

### Setting Up Development Environment

```bash
# Install with development dependencies
uv pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install

# Run code quality checks
black asdrp/
ruff check asdrp/
mypy asdrp/
```

### Code Quality Tools

- **black:** Code formatting
- **ruff:** Fast Python linter
- **mypy:** Static type checking
- **pytest:** Testing framework
- **pre-commit:** Git hooks for quality checks

## Contributing

We welcome contributions! Please see [Contributing Guidelines](docs/contributing.md) for details.

### Areas to Contribute

- Bug fixes and feature enhancements
- New metric calculators
- Improved visualization tools
- Documentation improvements
- Example scripts and tutorials
- Test coverage improvements

## Citation

If you use this project in your research, please cite:

```bibtex
@software{runninggait2026,
  title = {Running Gait Analysis: A Python Framework for Biomechanical Analysis},
  author = {Your Name},
  year = {2026},
  url = {https://github.com/yourusername/runninggait}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- **MediaPipe:** Google's MediaPipe team for the excellent pose estimation model
- **OpenCV:** Open Source Computer Vision Library
- **SciPy:** Scientific computing tools for signal processing
- **Contributors:** All contributors who have helped improve this project

## Related Projects

- [MediaPipe](https://google.github.io/mediapipe/) - Cross-platform ML solutions
- [OpenPose](https://github.com/CMU-Perceptual-Computing-Lab/openpose) - Real-time pose estimation
- [AlphaPose](https://github.com/MVIG-SJTU/AlphaPose) - Multi-person pose estimation

## Support

- **Documentation:** [docs/](docs/)
- **Issues:** [GitHub Issues](https://github.com/yourusername/runninggait/issues)
- **Discussions:** [GitHub Discussions](https://github.com/yourusername/runninggait/discussions)
- **Email:** your.email@example.com

## Roadmap

### Current Version (0.1.0)

- Core pose estimation and gait analysis
- Basic visualization tools
- Documentation and examples

### Planned Features (0.2.0)

- [ ] Real-time webcam analysis
- [ ] 3D pose visualization
- [ ] Ground reaction force estimation
- [ ] Machine learning for injury prediction
- [ ] Multi-person tracking
- [ ] Web-based dashboard

### Future Enhancements

- Mobile app support
- Cloud processing integration
- Advanced biomechanical models
- Integration with wearable sensors
- Comparative analysis tools

## FAQ

**Q: What video formats are supported?**
A: Any format supported by OpenCV (MP4, AVI, MOV, etc.)

**Q: Can I analyze real-time webcam footage?**
A: Not in the current version, but it's planned for v0.2.0

**Q: How accurate are the measurements?**
A: Landmark detection is typically within 2-5% error. Calibration can improve accuracy.

**Q: Can I use this commercially?**
A: Yes, the MIT license allows commercial use.

**Q: Does it work on multiple people?**
A: Currently single-person only. Multi-person support is planned.

**Q: What's the minimum video quality needed?**
A: 720p or higher recommended, 30fps minimum. Good lighting and clear view of the runner required.

---

**Made with ❤️ for runners, coaches, and researchers**

For questions, issues, or feature requests, please open an issue on GitHub.
