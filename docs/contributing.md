# Contributing Guidelines

Thank you for your interest in contributing to the Running Gait Analysis project! This document provides guidelines and instructions for contributing.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [How to Contribute](#how-to-contribute)
- [Coding Standards](#coding-standards)
- [Testing](#testing)
- [Documentation](#documentation)
- [Pull Request Process](#pull-request-process)
- [Community](#community)

---

## Code of Conduct

### Our Pledge

We are committed to providing a welcoming and inclusive environment for all contributors, regardless of experience level, background, or identity.

### Expected Behavior

- Be respectful and considerate in communication
- Provide constructive feedback
- Accept constructive criticism gracefully
- Focus on what's best for the community
- Show empathy toward other contributors

### Unacceptable Behavior

- Harassment, discrimination, or offensive comments
- Trolling or inflammatory remarks
- Personal attacks or ad hominem arguments
- Publishing others' private information
- Other conduct inappropriate for a professional setting

---

## Getting Started

### Prerequisites

- Python 3.12 or higher
- Git
- uv (Python package manager)
- Basic understanding of computer vision and gait analysis (helpful but not required)

### Find an Issue to Work On

1. **Good First Issues:** Look for issues labeled `good first issue`
2. **Help Wanted:** Issues labeled `help wanted` need contributors
3. **Bug Reports:** Issues labeled `bug` need investigation and fixes
4. **Feature Requests:** Issues labeled `enhancement` are feature proposals

### Claim an Issue

Before starting work:

1. Comment on the issue saying you'd like to work on it
2. Wait for maintainer approval/assignment
3. Ask questions if anything is unclear
4. Start working once you get the go-ahead

---

## Development Setup

### Fork and Clone

```bash
# Fork the repository on GitHub, then:
git clone https://github.com/YOUR_USERNAME/runninggait.git
cd runninggait

# Add upstream remote
git remote add upstream https://github.com/ORIGINAL_OWNER/runninggait.git
```

### Set Up Environment

```bash
# Create virtual environment
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install in development mode with dev dependencies
uv pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install
```

### Verify Setup

```bash
# Run tests
pytest

# Check code quality
black --check asdrp/
ruff check asdrp/
mypy asdrp/
```

---

## How to Contribute

### Types of Contributions

#### 1. Bug Reports

Found a bug? Help us fix it!

**Before reporting:**
- Check if the issue already exists
- Verify it's actually a bug (not expected behavior)
- Try to reproduce it consistently

**When reporting, include:**
- Clear, descriptive title
- Steps to reproduce
- Expected vs actual behavior
- Environment details (OS, Python version, package versions)
- Code sample or video (if applicable)
- Error messages and stack traces

**Template:**
```markdown
**Description**
Brief description of the bug

**To Reproduce**
1. Step one
2. Step two
3. See error

**Expected Behavior**
What should happen

**Actual Behavior**
What actually happens

**Environment**
- OS: [e.g., macOS 14.2]
- Python: [e.g., 3.12.1]
- Package version: [e.g., 0.1.0]

**Additional Context**
Any other relevant information
```

#### 2. Feature Requests

Have an idea for a new feature?

**Before requesting:**
- Check if it's already been proposed
- Consider if it fits the project's scope
- Think about implementation approaches

**When requesting, include:**
- Clear description of the feature
- Use cases and motivation
- Example API or usage (if applicable)
- Alternatives you've considered

#### 3. Code Contributions

Ready to write code?

**Types of code contributions:**
- Bug fixes
- New features
- Performance improvements
- Refactoring
- Test improvements
- Documentation fixes

**Process:**
1. Create a new branch
2. Write code following our standards
3. Add tests
4. Update documentation
5. Submit pull request

#### 4. Documentation

Documentation improvements are always welcome!

**Areas to contribute:**
- Fix typos or unclear explanations
- Add examples or tutorials
- Improve API documentation
- Translate documentation
- Create video tutorials

---

## Coding Standards

### Python Style Guide

We follow PEP 8 with some modifications:

#### Formatting

- **Line length:** 100 characters maximum
- **Indentation:** 4 spaces (no tabs)
- **Quotes:** Double quotes for strings
- **Trailing commas:** Use in multi-line structures

```python
# Good
def calculate_cadence(
    events: List[GaitEvent],
    fps: float,
    window_size: float = 10.0,
) -> float:
    """Calculate cadence from gait events."""
    pass

# Bad
def calculate_cadence(events: List[GaitEvent], fps: float, window_size: float = 10.0) -> float:
    """Calculate cadence from gait events."""
    pass
```

#### Naming Conventions

```python
# Classes: PascalCase
class StrideAnalyzer:
    pass

# Functions/methods: snake_case
def calculate_stride_length():
    pass

# Constants: UPPER_SNAKE_CASE
MAX_STRIDE_TIME = 2.0

# Private members: _leading_underscore
def _internal_helper():
    pass

# Type variables: PascalCase with _T suffix
T = TypeVar('T')
```

#### Type Hints

Always use type hints:

```python
from typing import Optional, List, Dict, Any

def analyze_gait(
    landmarks_sequence: List[Dict[str, Any]],
    fps: float,
    min_confidence: float = 0.5
) -> Optional[GaitMetrics]:
    """Analyze gait from landmarks."""
    pass
```

#### Docstrings

Use Google-style docstrings:

```python
def calculate_angle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Calculate angle at p2 formed by p1-p2-p3.

    The angle is calculated using the dot product of vectors from p2 to p1
    and from p2 to p3.

    Args:
        p1: First point as [x, y, z] array.
        p2: Vertex point as [x, y, z] array.
        p3: Third point as [x, y, z] array.

    Returns:
        Angle in degrees [0, 180].

    Raises:
        ValueError: If points are collinear.

    Example:
        >>> knee_angle = calculate_angle(hip, knee, ankle)
        >>> print(f"Knee flexion: {knee_angle:.1f}°")
    """
    pass
```

### Code Organization

#### Module Structure

```
asdrp/
├── __init__.py         # Package initialization
├── pose/               # Pose estimation
│   ├── __init__.py
│   ├── base.py        # Abstract classes
│   ├── estimator.py   # Implementations
│   └── landmarker.py  # Utilities
├── analysis/           # Gait analysis
│   ├── __init__.py
│   ├── metrics.py     # Core metrics
│   ├── stride.py      # Stride analysis
│   └── cadence.py     # Cadence analysis
└── ...
```

#### Import Order

```python
# 1. Standard library
import os
import sys
from pathlib import Path
from typing import Optional, List

# 2. Third-party packages
import numpy as np
import cv2
import mediapipe as mp

# 3. Local imports
from .base import BasePoseEstimator
from .landmarker import LandmarkProcessor
```

### Error Handling

```python
# Use specific exceptions
def load_video(path: str) -> VideoReader:
    """Load video file."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    try:
        reader = cv2.VideoCapture(path)
        if not reader.isOpened():
            raise ValueError(f"Failed to open video: {path}")
        return reader
    except Exception as e:
        raise RuntimeError(f"Error loading video: {e}") from e

# Use context managers for resources
with VideoFileReader(path) as reader:
    # Process video
    pass
```

### Logging

```python
import logging

logger = logging.getLogger(__name__)

def process_frame(frame: np.ndarray) -> Optional[PoseLandmarks]:
    """Process video frame."""
    logger.debug(f"Processing frame with shape {frame.shape}")

    try:
        landmarks = detect_pose(frame)
        logger.info("Pose detected successfully")
        return landmarks
    except Exception as e:
        logger.error(f"Failed to detect pose: {e}")
        return None
```

---

## Testing

### Writing Tests

We use `pytest` for testing.

#### Test Structure

```python
# tests/test_stride.py
import pytest
from asdrp.analysis import StrideAnalyzer, GaitEventType

class TestStrideAnalyzer:
    """Tests for StrideAnalyzer."""

    def test_initialization(self):
        """Test analyzer initialization."""
        analyzer = StrideAnalyzer(fps=30.0)
        assert analyzer.fps == 30.0

    def test_heel_strike_detection(self, sample_landmarks):
        """Test heel strike detection."""
        analyzer = StrideAnalyzer(fps=30.0)
        events = analyzer.detect_heel_strikes(sample_landmarks)

        assert len(events) > 0
        assert all(e.event_type == GaitEventType.HEEL_STRIKE for e in events)

    @pytest.mark.parametrize("fps,expected", [
        (30.0, 30.0),
        (60.0, 60.0),
        (24.0, 24.0),
    ])
    def test_fps_values(self, fps, expected):
        """Test different FPS values."""
        analyzer = StrideAnalyzer(fps=fps)
        assert analyzer.fps == expected
```

#### Fixtures

```python
# tests/conftest.py
import pytest
import numpy as np
from asdrp.pose import PoseLandmarks

@pytest.fixture
def sample_landmarks():
    """Create sample landmarks for testing."""
    landmarks = np.random.rand(33, 3).astype(np.float32)
    visibility = np.ones(33, dtype=np.float32)
    world_landmarks = np.random.rand(33, 3).astype(np.float32)

    return PoseLandmarks(
        landmarks=landmarks,
        visibility=visibility,
        world_landmarks=world_landmarks,
        timestamp=0.0,
        frame_number=0
    )
```

### Running Tests

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_stride.py

# Run specific test
pytest tests/test_stride.py::TestStrideAnalyzer::test_heel_strike_detection

# Run with coverage
pytest --cov=asdrp --cov-report=html

# Run only fast tests
pytest -m "not slow"

# Run with verbose output
pytest -v
```

### Coverage Requirements

- Aim for >80% code coverage
- All new features must include tests
- Bug fixes should include regression tests

---

## Documentation

### Code Documentation

- All public functions/classes must have docstrings
- Use Google-style docstrings
- Include examples in docstrings when helpful
- Keep docstrings up-to-date with code changes

### User Documentation

When adding features:

1. Update relevant sections in `docs/`
2. Add examples to `docs/examples.md`
3. Update API reference if needed
4. Add entry to changelog

### Documentation Style

- Use clear, simple language
- Provide code examples
- Include expected outputs
- Explain the "why" not just the "how"

---

## Pull Request Process

### Before Submitting

1. **Update your branch:**
   ```bash
   git fetch upstream
   git rebase upstream/main
   ```

2. **Run checks:**
   ```bash
   black asdrp/
   ruff check asdrp/
   mypy asdrp/
   pytest
   ```

3. **Update documentation:**
   - Add docstrings
   - Update user guide if needed
   - Add to CHANGELOG.md

4. **Commit messages:**
   ```bash
   # Good commit messages
   git commit -m "Add stride length normalization feature"
   git commit -m "Fix bug in cadence calculation for short videos"
   git commit -m "Improve performance of heel strike detection"

   # Bad commit messages
   git commit -m "fix stuff"
   git commit -m "updates"
   git commit -m "wip"
   ```

### Creating Pull Request

1. **Push to your fork:**
   ```bash
   git push origin feature-branch-name
   ```

2. **Create PR on GitHub:**
   - Clear, descriptive title
   - Reference related issue(s)
   - Describe changes
   - Explain motivation
   - List any breaking changes
   - Add screenshots/videos if applicable

3. **PR Template:**
   ```markdown
   ## Description
   Brief description of changes

   ## Related Issue
   Fixes #123

   ## Changes Made
   - Change 1
   - Change 2
   - Change 3

   ## Testing
   - [ ] Added tests
   - [ ] All tests pass
   - [ ] Documentation updated

   ## Checklist
   - [ ] Code follows style guidelines
   - [ ] Self-review completed
   - [ ] Comments added for complex code
   - [ ] Documentation updated
   - [ ] No new warnings introduced
   ```

### Review Process

1. Maintainer will review your PR
2. Address any feedback/requests
3. Make changes in new commits (don't force push)
4. Mark conversations as resolved
5. Once approved, maintainer will merge

### After Merge

1. Delete your feature branch
2. Update your fork:
   ```bash
   git checkout main
   git pull upstream main
   git push origin main
   ```

---

## Community

### Getting Help

- **Questions:** Open a discussion on GitHub
- **Chat:** Join our Discord/Slack (if available)
- **Email:** Contact maintainers (if urgent)

### Recognition

Contributors are recognized in:
- CONTRIBUTORS.md file
- Release notes
- Project README

---

## Additional Resources

- [Python Style Guide (PEP 8)](https://pep8.org/)
- [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html)
- [Semantic Versioning](https://semver.org/)
- [Conventional Commits](https://www.conventionalcommits.org/)

---

Thank you for contributing to Running Gait Analysis! Your efforts help make this project better for everyone.
