# API Reference

Complete API documentation for all modules in the Running Gait Analysis project.

## Table of Contents

- [Pose Estimation](#pose-estimation)
- [Video Processing](#video-processing)
- [Analysis](#analysis)
- [Visualization](#visualization)

---

## Pose Estimation

### `asdrp.pose.base`

#### PoseLandmarks

```python
@dataclass
class PoseLandmarks:
    """Container for pose landmark detection results."""
    landmarks: npt.NDArray[np.float32]
    visibility: npt.NDArray[np.float32]
    world_landmarks: npt.NDArray[np.float32]
    timestamp: float
    frame_number: int
```

**Attributes:**
- `landmarks` - Array of shape (33, 3) containing (x, y, z) coordinates in normalized image space [0, 1]
- `visibility` - Array of shape (33,) containing visibility scores [0, 1] for each landmark
- `world_landmarks` - Array of shape (33, 3) containing (x, y, z) in meters relative to hip center
- `timestamp` - Timestamp of the frame in milliseconds
- `frame_number` - Sequential frame number

**Methods:**

```python
def get_landmark(index: int) -> tuple[float, float, float]
```
Get image-space coordinates for a specific landmark.

**Parameters:**
- `index` (int) - Landmark index [0-32]

**Returns:** Tuple of (x, y, z) coordinates

**Raises:** `IndexError` if index out of bounds

---

```python
def get_world_landmark(index: int) -> tuple[float, float, float]
```
Get world-space coordinates for a specific landmark in meters.

---

```python
def get_visibility(index: int) -> float
```
Get visibility score for a specific landmark [0, 1].

---

#### PoseLandmarkIndex

```python
class PoseLandmarkIndex(IntEnum):
    """MediaPipe Pose landmark indices (33 landmarks)."""
    # Face
    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    # ... (see full list in source)

    # Lower body
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32
```

---

#### BasePoseEstimator

```python
class BasePoseEstimator(ABC):
    """Abstract base class for pose estimation."""
```

**Methods:**

```python
@abstractmethod
def estimate(
    image: npt.NDArray[np.uint8],
    timestamp: float = 0.0,
    frame_number: int = 0
) -> Optional[PoseLandmarks]
```
Estimate pose landmarks from a single image.

**Parameters:**
- `image` (np.ndarray) - Input RGB image, shape (H, W, 3), dtype uint8
- `timestamp` (float) - Timestamp in milliseconds
- `frame_number` (int) - Frame number

**Returns:** `PoseLandmarks` if detected, `None` otherwise

**Raises:**
- `ValueError` - Invalid image format
- `RuntimeError` - Estimation failed

---

```python
@abstractmethod
def estimate_batch(
    images: list[npt.NDArray[np.uint8]],
    timestamps: Optional[list[float]] = None,
    frame_numbers: Optional[list[int]] = None,
) -> list[Optional[PoseLandmarks]]
```
Estimate pose landmarks from batch of images.

---

### `asdrp.pose.estimator`

#### MediaPipePoseEstimator

```python
class MediaPipePoseEstimator(BasePoseEstimator):
    """MediaPipe-based pose estimator."""

    def __init__(
        self,
        model_path: str | Path,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        running_mode: str = "IMAGE"
    )
```

**Parameters:**
- `model_path` (str | Path) - Path to .task model file
- `min_detection_confidence` (float) - Min confidence for detection [0, 1]
- `min_tracking_confidence` (float) - Min confidence for tracking [0, 1]
- `running_mode` (str) - "IMAGE" or "VIDEO"

**Raises:**
- `FileNotFoundError` - Model file not found
- `ValueError` - Invalid parameters
- `RuntimeError` - MediaPipe initialization failed

**Example:**
```python
from asdrp.pose import MediaPipePoseEstimator

with MediaPipePoseEstimator("model.task") as estimator:
    landmarks = estimator.estimate(rgb_image)
    if landmarks:
        print(f"Detected {landmarks.num_landmarks} landmarks")
```

---

### `asdrp.pose.landmarker`

#### LandmarkProcessor

```python
class LandmarkProcessor:
    """Utility class for processing pose landmarks."""
```

**Static Methods:**

```python
@staticmethod
def get_joint_angle(
    landmarks: PoseLandmarks,
    point1_idx: Union[int, PoseLandmarkIndex],
    point2_idx: Union[int, PoseLandmarkIndex],
    point3_idx: Union[int, PoseLandmarkIndex],
    use_world_coordinates: bool = False
) -> float
```
Calculate angle at point2 formed by point1-point2-point3.

**Returns:** Angle in degrees [0, 180]

**Example:**
```python
knee_angle = LandmarkProcessor.get_joint_angle(
    landmarks,
    PoseLandmarkIndex.LEFT_HIP,
    PoseLandmarkIndex.LEFT_KNEE,
    PoseLandmarkIndex.LEFT_ANKLE
)
```

---

```python
@staticmethod
def get_distance(
    landmarks: PoseLandmarks,
    point1_idx: Union[int, PoseLandmarkIndex],
    point2_idx: Union[int, PoseLandmarkIndex],
    use_world_coordinates: bool = False
) -> float
```
Calculate Euclidean distance between two landmarks.

**Returns:** Distance (normalized units or meters)

---

```python
@staticmethod
def calculate_velocity(
    landmarks_prev: PoseLandmarks,
    landmarks_curr: PoseLandmarks,
    landmark_idx: Union[int, PoseLandmarkIndex],
    use_world_coordinates: bool = True
) -> tuple[float, float, float]
```
Calculate velocity of a landmark between frames.

**Returns:** Tuple of (vx, vy, vz) in m/s

---

```python
@staticmethod
def check_visibility(
    landmarks: PoseLandmarks,
    landmark_indices: list[Union[int, PoseLandmarkIndex]],
    threshold: float = 0.5
) -> bool
```
Check if all specified landmarks meet visibility threshold.

---

## Video Processing

### `asdrp.video.reader`

#### VideoFileReader

```python
class VideoFileReader(BaseVideoReader):
    """Read frames from video file using OpenCV."""

    def __init__(self, video_path: str | Path)
```

**Methods:**

```python
def read_frame() -> Optional[FrameData]
```
Read next frame from video.

**Returns:** `FrameData` or `None` if end of video

---

```python
def get_fps() -> float
```
Get video frame rate.

---

```python
def get_frame_count() -> int
```
Get total number of frames.

---

```python
def get_resolution() -> Tuple[int, int]
```
Get video resolution as (width, height).

---

```python
def seek(frame_number: int) -> bool
```
Seek to specific frame.

**Parameters:**
- `frame_number` (int) - Zero-indexed frame to seek to

**Returns:** `True` if successful

---

**Example:**
```python
from asdrp.video import VideoFileReader

with VideoFileReader("running.mp4") as reader:
    print(f"FPS: {reader.get_fps()}")
    print(f"Frames: {reader.get_frame_count()}")

    while True:
        frame_data = reader.read_frame()
        if frame_data is None:
            break
        # Process frame_data.image
```

---

### `asdrp.video.frame`

#### FrameData

```python
@dataclass
class FrameData:
    """Container for video frame and metadata."""
    frame_number: int
    timestamp: float
    image: np.ndarray
    metadata: Dict[str, Any]
```

---

## Analysis

### `asdrp.analysis.metrics`

#### GaitEvent

```python
@dataclass
class GaitEvent:
    """Represents a gait event during running."""
    event_type: GaitEventType
    timestamp: float
    frame_number: int
    foot: Foot
    landmark_data: Dict[str, Dict[str, float]]
```

**Attributes:**
- `event_type` - Type of event (HEEL_STRIKE, TOE_OFF, etc.)
- `timestamp` - Time in seconds
- `frame_number` - Frame where event occurred
- `foot` - LEFT or RIGHT
- `landmark_data` - Relevant landmarks at this event

---

#### GaitEventType

```python
class GaitEventType(Enum):
    HEEL_STRIKE = "heel_strike"
    TOE_OFF = "toe_off"
    MID_STANCE = "mid_stance"
    MID_SWING = "mid_swing"
```

---

#### Foot

```python
class Foot(Enum):
    LEFT = "left"
    RIGHT = "right"
```

---

#### GaitMetrics

```python
@dataclass
class GaitMetrics:
    """Comprehensive gait analysis results."""
    cadence: float = 0.0
    stride_length: float = 0.0
    stride_time: float = 0.0
    stance_phase_duration: float = 0.0
    swing_phase_duration: float = 0.0
    knee_flexion_max: float = 0.0
    hip_extension_max: float = 0.0
    symmetry_index: float = 0.0
    events: List[GaitEvent] = field(default_factory=list)
    left_metrics: Dict[str, float] = field(default_factory=dict)
    right_metrics: Dict[str, float] = field(default_factory=dict)
    analysis_duration: float = 0.0
    total_strides: int = 0
```

**Methods:**

```python
def to_dict() -> Dict[str, Any]
```
Convert metrics to dictionary for export.

---

#### GaitAnalyzer

```python
class GaitAnalyzer:
    """Orchestrator for comprehensive gait analysis."""

    def __init__(self, fps: float = 30.0)
```

**Methods:**

```python
def add_calculator(calculator: BaseMetricCalculator) -> None
```
Add a metric calculator to the pipeline.

---

```python
def analyze(landmarks_sequence: List[Dict[str, Any]]) -> GaitMetrics
```
Perform comprehensive gait analysis.

**Parameters:**
- `landmarks_sequence` (list) - List of landmark dicts for each frame

**Returns:** `GaitMetrics` object with all computed metrics

**Example:**
```python
from asdrp.analysis import GaitAnalyzer, StrideAnalyzer, CadenceAnalyzer

analyzer = GaitAnalyzer(fps=30.0)
analyzer.add_calculator(StrideAnalyzer(fps=30.0))
analyzer.add_calculator(CadenceAnalyzer(fps=30.0))

metrics = analyzer.analyze(landmarks_sequence)
print(f"Cadence: {metrics.cadence:.1f} steps/min")
print(f"Stride time: {metrics.stride_time:.3f} s")
```

---

### `asdrp.analysis.stride`

#### StrideAnalyzer

```python
class StrideAnalyzer(BaseMetricCalculator):
    """Analyzer for stride metrics and gait events."""

    def __init__(
        self,
        fps: float = 30.0,
        min_stride_time: float = 0.3,
        max_stride_time: float = 2.0
    )
```

**Parameters:**
- `fps` (float) - Video frame rate
- `min_stride_time` (float) - Minimum expected stride duration in seconds
- `max_stride_time` (float) - Maximum expected stride duration in seconds

**Methods:**

```python
def calculate(
    landmarks_sequence: List[Dict[str, Any]],
    events: Optional[List[GaitEvent]] = None
) -> Dict[str, Any]
```
Calculate stride metrics and detect gait events.

**Returns:** Dictionary containing:
- `events` - List of GaitEvent objects
- `stride_time` - Average stride time (s)
- `stride_length` - Average stride length (normalized)
- `stance_phase_duration` - Average stance duration (s)
- `swing_phase_duration` - Average swing duration (s)
- `total_strides` - Total complete strides
- `left_metrics` - Left foot metrics
- `right_metrics` - Right foot metrics

---

```python
def detect_heel_strikes(
    landmarks_sequence: List[Dict[str, Any]]
) -> List[GaitEvent]
```
Detect heel strike events using kinematic analysis.

**Returns:** List of heel strike GaitEvent objects

---

```python
def detect_toe_offs(
    landmarks_sequence: List[Dict[str, Any]]
) -> List[GaitEvent]
```
Detect toe off events.

**Returns:** List of toe off GaitEvent objects

---

### `asdrp.analysis.cadence`

#### CadenceAnalyzer

```python
class CadenceAnalyzer(BaseMetricCalculator):
    """Analyzer for running cadence."""

    def __init__(self, fps: float = 30.0)
```

**Methods:**

```python
def calculate(
    landmarks_sequence: List[Dict[str, Any]],
    events: Optional[List[GaitEvent]] = None
) -> Dict[str, Any]
```
Calculate cadence from gait events or landmarks.

**Returns:** Dictionary containing:
- `cadence` - Overall cadence (steps/min)
- `left_cadence` - Left foot cadence (steps/min)
- `right_cadence` - Right foot cadence (steps/min)
- `step_count` - Total steps
- `avg_step_time` - Average step time (s)

---

```python
def calculate_instantaneous_cadence(
    events: List[GaitEvent],
    window_size: float = 10.0
) -> List[Dict[str, float]]
```
Calculate instantaneous cadence over sliding windows.

**Parameters:**
- `events` - List of gait events
- `window_size` - Time window size in seconds

**Returns:** List of dicts with 'timestamp' and 'cadence' keys

---

```python
def analyze_cadence_variability(
    events: List[GaitEvent]
) -> Dict[str, float]
```
Analyze variability in cadence.

**Returns:** Dictionary with:
- `mean_cadence` - Average cadence
- `std_cadence` - Standard deviation
- `cv_cadence` - Coefficient of variation
- `variability_index` - Normalized variability

---

### `asdrp.analysis.symmetry`

#### SymmetryAnalyzer

```python
class SymmetryAnalyzer(BaseMetricCalculator):
    """Analyzer for left-right gait symmetry."""

    def __init__(self, fps: float = 30.0)
```

**Methods:**

```python
def calculate(
    landmarks_sequence: List[Dict[str, Any]],
    events: Optional[List[GaitEvent]] = None
) -> Dict[str, Any]
```
Calculate symmetry metrics.

**Returns:** Dictionary with symmetry indices and detailed metrics

---

## Visualization

### `asdrp.visualization.overlay`

#### PoseOverlay

```python
class PoseOverlay:
    """Draw pose landmarks and connections on video frames."""

    def __init__(
        self,
        landmark_color: Tuple[int, int, int] = (0, 255, 0),
        connection_color: Tuple[int, int, int] = (255, 255, 255),
        landmark_radius: int = 5,
        connection_thickness: int = 2,
        visibility_threshold: float = 0.5
    )
```

**Methods:**

```python
def draw_pose(
    frame: np.ndarray,
    landmarks: List[LandmarkPoint],
    draw_landmarks: bool = True,
    draw_connections: bool = True
) -> np.ndarray
```
Draw complete pose on frame.

**Parameters:**
- `frame` (np.ndarray) - Input BGR frame
- `landmarks` - List of landmark points
- `draw_landmarks` - Whether to draw landmark circles
- `draw_connections` - Whether to draw skeleton lines

**Returns:** Frame with pose overlay

---

```python
def draw_gait_events(
    frame: np.ndarray,
    events: Dict[str, Any],
    landmarks: List[LandmarkPoint]
) -> np.ndarray
```
Draw gait events (foot strikes, toe offs) on frame.

---

```python
def draw_angle(
    frame: np.ndarray,
    landmarks: List[LandmarkPoint],
    joint_indices: Tuple[int, int, int],
    angle_value: float,
    label: Optional[str] = None
) -> np.ndarray
```
Draw angle measurement between three landmarks.

**Parameters:**
- `joint_indices` - Tuple of (point1, joint, point2) indices
- `angle_value` - Angle in degrees
- `label` - Optional label text

---

```python
def add_info_panel(
    frame: np.ndarray,
    info: Dict[str, Any],
    position: str = "top-left"
) -> np.ndarray
```
Add information panel to frame.

**Parameters:**
- `info` - Dictionary of key-value pairs to display
- `position` - "top-left", "top-right", "bottom-left", "bottom-right"

---

## Type Aliases and Constants

### Landmark Indices

All 33 MediaPipe landmarks are available via `PoseLandmarkIndex` enum.

### Pose Connections

Standard skeleton connections are defined in `POSE_CONNECTIONS` list.

### Common Types

```python
# Image types
ImageArray = npt.NDArray[np.uint8]  # Shape (H, W, 3)

# Coordinate types
Coordinate2D = Tuple[float, float]
Coordinate3D = Tuple[float, float, float]

# Landmark sequence type
LandmarkSequence = List[Dict[str, Any]]
```

---

## Error Handling

### Common Exceptions

- `FileNotFoundError` - Video or model file not found
- `ValueError` - Invalid parameters or data format
- `RuntimeError` - Processing failures
- `IndexError` - Invalid landmark index

### Best Practices

```python
# Always use context managers for resource cleanup
with VideoFileReader("video.mp4") as reader:
    with MediaPipePoseEstimator("model.task") as estimator:
        # Process video
        pass

# Check for None returns
landmarks = estimator.estimate(image)
if landmarks is None:
    print("No pose detected")
    continue

# Validate visibility before using landmarks
if LandmarkProcessor.check_visibility(
    landmarks,
    [PoseLandmarkIndex.LEFT_KNEE],
    threshold=0.7
):
    # Use landmark
    pass
```

---

## Version Compatibility

- Python >= 3.12
- MediaPipe >= 0.10.0
- OpenCV >= 4.8.0
- NumPy >= 1.24.0
- SciPy >= 1.10.0

See `pyproject.toml` for complete dependency list.
