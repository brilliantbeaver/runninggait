# Installation and Setup

Complete guide to installing and setting up the Running Gait Analysis project using `uv`.

## Table of Contents

- [Prerequisites](#prerequisites)
- [Installation with uv](#installation-with-uv)
- [Model Setup](#model-setup)
- [Verification](#verification)
- [Development Setup](#development-setup)
- [Platform-Specific Notes](#platform-specific-notes)
- [Troubleshooting](#troubleshooting)

---

## Prerequisites

### System Requirements

- **Operating System:** macOS, Linux, or Windows
- **Python:** 3.12 or higher
- **RAM:** 8GB minimum (16GB recommended)
- **Storage:** 500MB for dependencies + 50MB for models
- **GPU:** Optional (CUDA-compatible for GPU acceleration)

### Required Software

1. **Python 3.12+**
   ```bash
   python --version  # Should show 3.12 or higher
   ```

2. **uv** (Python package installer and environment manager)
   ```bash
   # Install uv (if not already installed)
   curl -LsSf https://astral.sh/uv/install.sh | sh

   # Or with pip
   pip install uv

   # Verify installation
   uv --version
   ```

---

## Installation with uv

### Quick Install

The fastest way to get started:

```bash
# Clone the repository
git clone https://github.com/yourusername/runninggait.git
cd runninggait

# Create virtual environment and install with uv
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install the package with dependencies
uv pip install -e .
```

That's it! The project is now installed.

### Step-by-Step Installation

For a more detailed walkthrough:

#### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/runninggait.git
cd runninggait
```

#### 2. Create Virtual Environment

```bash
# Create a new virtual environment with uv
uv venv

# Activate the environment
# On macOS/Linux:
source .venv/bin/activate

# On Windows:
.venv\Scripts\activate

# Verify activation (you should see (.venv) in your prompt)
which python  # Should point to .venv/bin/python
```

#### 3. Install Core Dependencies

```bash
# Install the package in editable mode
uv pip install -e .

# This installs:
# - mediapipe (pose estimation)
# - opencv-python (video processing)
# - numpy (numerical computing)
# - pandas (data structures)
# - matplotlib, seaborn (visualization)
# - scipy (signal processing)
# - jupyter, ipykernel (notebooks)
# - pyyaml (configuration)
```

#### 4. Verify Installation

```bash
# Test import
python -c "import asdrp; print('Success!')"

# Check MediaPipe
python -c "import mediapipe as mp; print(f'MediaPipe {mp.__version__}')"

# Check OpenCV
python -c "import cv2; print(f'OpenCV {cv2.__version__}')"
```

---

## Model Setup

### Downloading MediaPipe Models

The system requires MediaPipe Pose Landmarker models. Download them from the official MediaPipe website:

#### Option 1: Automatic Download (Recommended)

```bash
# Create models directory
mkdir -p data/models

# Download the heavy model (most accurate)
cd data/models
curl -LO https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task

# Or download the full model (balanced)
curl -LO https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task

# Or download the lite model (fastest)
curl -LO https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task

cd ../..
```

#### Option 2: Manual Download

1. Visit: https://developers.google.com/mediapipe/solutions/vision/pose_landmarker
2. Download one or more of:
   - `pose_landmarker_heavy.task` (50MB) - Most accurate
   - `pose_landmarker_full.task` (25MB) - Balanced
   - `pose_landmarker_lite.task` (12MB) - Fastest
3. Place in `data/models/` directory

#### Model Comparison

| Model | Size | Speed | Accuracy | Use Case |
|-------|------|-------|----------|----------|
| Lite | 12MB | Fast | Good | Real-time, quick analysis |
| Full | 25MB | Medium | Better | General purpose |
| Heavy | 50MB | Slow | Best | Research, detailed analysis |

**Recommendation:** Use `heavy` for research and analysis, `lite` for real-time applications.

### Verify Model Setup

```bash
# Check if models exist
ls -lh data/models/

# Should show:
# pose_landmarker_heavy.task (or full/lite)

# Test model loading
python -c "
from asdrp.pose import MediaPipePoseEstimator
estimator = MediaPipePoseEstimator('data/models/pose_landmarker_heavy.task')
print('Model loaded successfully!')
estimator.close()
"
```

---

## Verification

### Run Example Scripts

Test the installation with provided examples:

```bash
# 1. Test visualization (if you have a video)
python examples/visualization_example.py

# 2. Test video processing
python examples/video_processing_example.py

# 3. Test gait analysis
python examples/gait_analysis_example.py
```

### Run Tests

```bash
# Install development dependencies first
uv pip install -e ".[dev]"

# Run test suite
pytest

# With coverage report
pytest --cov=asdrp --cov-report=html

# View coverage report
open htmlcov/index.html  # On macOS
# Or: xdg-open htmlcov/index.html  # On Linux
```

### Interactive Test

Create a simple test script:

```python
# test_installation.py
from asdrp.video import VideoFileReader
from asdrp.pose import MediaPipePoseEstimator
from asdrp.analysis import GaitAnalyzer, StrideAnalyzer
import cv2

print("Testing video reader...")
# This should work even without a video file
print("✓ Video module imported")

print("Testing pose estimator...")
try:
    estimator = MediaPipePoseEstimator(
        "data/models/pose_landmarker_heavy.task"
    )
    print("✓ Pose estimator initialized")
    estimator.close()
except FileNotFoundError:
    print("⚠ Model file not found - download MediaPipe models")
except Exception as e:
    print(f"✗ Error: {e}")

print("Testing analysis module...")
analyzer = GaitAnalyzer(fps=30.0)
analyzer.add_calculator(StrideAnalyzer(fps=30.0))
print("✓ Analysis module working")

print("\nAll tests passed! ✓")
```

Run it:
```bash
python test_installation.py
```

---

## Development Setup

### Installing Development Dependencies

For contributing or development:

```bash
# Install with development dependencies
uv pip install -e ".[dev]"

# This includes:
# - pytest (testing)
# - pytest-cov (coverage)
# - pytest-asyncio (async tests)
# - black (code formatting)
# - ruff (linting)
# - mypy (type checking)
```

### Setting Up Pre-commit Hooks

```bash
# Install pre-commit
uv pip install pre-commit

# Set up git hooks
pre-commit install

# Run manually on all files
pre-commit run --all-files
```

### Code Quality Tools

```bash
# Format code with black
black asdrp/

# Lint with ruff
ruff check asdrp/

# Type check with mypy
mypy asdrp/

# Run all checks
black asdrp/ && ruff check asdrp/ && mypy asdrp/ && pytest
```

### Jupyter Notebook Setup

```bash
# The package already includes jupyter dependencies

# Register the virtual environment as a Jupyter kernel
python -m ipykernel install --user --name=runninggait --display-name="Running Gait Analysis"

# Start Jupyter
jupyter notebook

# Or Jupyter Lab
jupyter lab
```

---

## Platform-Specific Notes

### macOS

#### Apple Silicon (M1/M2/M3)

```bash
# TensorFlow Lite runtime may need special handling
# If you get errors, try:
uv pip install --upgrade tensorflow-metal

# OpenCV may need Rosetta 2
# If video reading fails:
softwareupdate --install-rosetta
```

#### Homebrew Dependencies

```bash
# Install system dependencies via Homebrew
brew install opencv

# If OpenCV installation fails:
export OPENCV_VERSION=4.8.0
uv pip install opencv-python==$OPENCV_VERSION
```

### Linux

#### Ubuntu/Debian

```bash
# Install system dependencies
sudo apt-get update
sudo apt-get install -y \
    python3.12 \
    python3.12-dev \
    python3-pip \
    libopencv-dev \
    libgl1-mesa-glx \
    libglib2.0-0

# If you get OpenGL errors:
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
```

#### CentOS/RHEL

```bash
# Install system dependencies
sudo yum install -y \
    python3.12 \
    python3-devel \
    opencv-devel \
    mesa-libGL
```

### Windows

#### Using Windows Terminal

```powershell
# Install Python 3.12 from python.org or Microsoft Store

# Create virtual environment
uv venv
.venv\Scripts\activate

# Install package
uv pip install -e .
```

#### Visual C++ Redistributables

Some dependencies may require Visual C++ redistributables:

Download and install: https://aka.ms/vs/17/release/vc_redist.x64.exe

#### Path Issues

If `uv` or `python` is not found:

```powershell
# Add to PATH (PowerShell as Administrator)
$env:Path += ";C:\Users\YourUsername\.cargo\bin"
[Environment]::SetEnvironmentVariable("Path", $env:Path, [System.EnvironmentVariableTarget]::User)
```

---

## Troubleshooting

### Common Issues

#### uv command not found

```bash
# Reinstall uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Add to PATH (add to ~/.bashrc or ~/.zshrc)
export PATH="$HOME/.cargo/bin:$PATH"

# Reload shell
source ~/.bashrc  # or ~/.zshrc
```

#### MediaPipe installation fails

```bash
# Try installing separately
uv pip install mediapipe --no-cache-dir

# Or use a specific version
uv pip install mediapipe==0.10.9
```

#### OpenCV video reading fails

```bash
# Install full OpenCV with contrib modules
uv pip uninstall opencv-python
uv pip install opencv-contrib-python

# Or try headless version (for servers)
uv pip install opencv-python-headless
```

#### Import errors after installation

```bash
# Ensure you're using the virtual environment
which python  # Should show .venv path

# Reinstall in editable mode
uv pip install -e . --force-reinstall
```

#### NumPy/SciPy compilation errors

```bash
# Install binary wheels instead of compiling
uv pip install --only-binary :all: numpy scipy

# Or upgrade pip and try again
uv pip install --upgrade pip
uv pip install -e .
```

#### GPU acceleration not working

```bash
# MediaPipe GPU support requires CUDA
# Check CUDA installation:
nvidia-smi

# Install TensorFlow GPU support
uv pip install tensorflow[and-cuda]

# Configure MediaPipe to use GPU
# (See MediaPipe documentation for details)
```

### Dependency Conflicts

If you encounter dependency conflicts:

```bash
# Create a fresh virtual environment
rm -rf .venv
uv venv
source .venv/bin/activate

# Install with specific versions
uv pip install -e . --no-deps
uv pip install \
    mediapipe==0.10.9 \
    opencv-python==4.8.1 \
    numpy==1.26.0

# Or use pip-tools for resolution
uv pip install pip-tools
pip-compile pyproject.toml
uv pip install -r requirements.txt
```

### Getting More Help

1. Check error messages carefully
2. Search GitHub issues
3. Verify Python and package versions
4. Try minimal reproduction case
5. Open an issue with:
   - Operating system and version
   - Python version
   - Full error traceback
   - Steps to reproduce

---

## Updating

### Update Dependencies

```bash
# Update all packages to latest compatible versions
uv pip install --upgrade -e .

# Update specific package
uv pip install --upgrade mediapipe

# Check outdated packages
uv pip list --outdated
```

### Update Project Code

```bash
# Pull latest changes
git pull origin main

# Reinstall in case of new dependencies
uv pip install -e .

# Run tests to verify
pytest
```

---

## Uninstallation

### Remove Project

```bash
# Deactivate virtual environment
deactivate

# Remove virtual environment
rm -rf .venv

# Remove package (if installed globally)
pip uninstall runninggait

# Remove downloaded models (optional)
rm -rf data/models/

# Remove the project directory
cd ..
rm -rf runninggait
```

---

## Next Steps

After successful installation:

1. Download a sample running video or use your own
2. Review the [User Guide](user_guide.md) for usage instructions
3. Try the [Examples](examples.md) to learn the API
4. Explore [API Reference](api_reference.md) for detailed documentation

Happy analyzing!
