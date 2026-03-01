# User Guide

A comprehensive guide to using the Running Gait Analysis system.

## Table of Contents

- [Getting Started](#getting-started)
- [Basic Workflow](#basic-workflow)
- [Processing Videos](#processing-videos)
- [Analyzing Gait](#analyzing-gait)
- [Visualization](#visualization)
- [Advanced Usage](#advanced-usage)
- [Tips and Best Practices](#tips-and-best-practices)
- [Troubleshooting](#troubleshooting)

---

## Getting Started

### Prerequisites

Before using the system, ensure you have:

1. Python 3.12 or higher
2. A video of running gait (side view recommended)
3. MediaPipe Pose Landmarker model file

### Quick Start

Here's a minimal example to get you started:

```python
from asdrp.video import VideoFileReader
from asdrp.pose import MediaPipePoseEstimator
from asdrp.analysis import GaitAnalyzer, StrideAnalyzer, CadenceAnalyzer

# 1. Set up video reader
video_reader = VideoFileReader("running_video.mp4")

# 2. Set up pose estimator
pose_estimator = MediaPipePoseEstimator(
    model_path="data/models/pose_landmarker_heavy.task",
    min_detection_confidence=0.5
)

# 3. Process video frames
landmarks_sequence = []
while True:
    frame_data = video_reader.read_frame()
    if frame_data is None:
        break

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame_data.image, cv2.COLOR_BGR2RGB)

    # Detect pose
    landmarks = pose_estimator.estimate(
        rgb_frame,
        timestamp=frame_data.timestamp,
        frame_number=frame_data.frame_number
    )

    if landmarks:
        landmarks_sequence.append(landmarks)

# 4. Analyze gait
analyzer = GaitAnalyzer(fps=video_reader.get_fps())
analyzer.add_calculator(StrideAnalyzer())
analyzer.add_calculator(CadenceAnalyzer())

metrics = analyzer.analyze(landmarks_sequence)

# 5. View results
print(f"Cadence: {metrics.cadence:.1f} steps/min")
print(f"Stride time: {metrics.stride_time:.3f} s")
print(f"Symmetry: {metrics.symmetry_index:.3f}")

# Cleanup
video_reader.close()
pose_estimator.close()
```

---

## Basic Workflow

The typical workflow consists of five main steps:

### 1. Video Input

Load your running video:

```python
from asdrp.video import VideoFileReader

reader = VideoFileReader("path/to/video.mp4")
print(f"Video FPS: {reader.get_fps()}")
print(f"Total frames: {reader.get_frame_count()}")
print(f"Duration: {reader.get_duration():.2f} seconds")
```

**Supported formats:** MP4, AVI, MOV, MKV (anything OpenCV supports)

### 2. Pose Detection

Initialize the pose estimator with a model:

```python
from asdrp.pose import MediaPipePoseEstimator

estimator = MediaPipePoseEstimator(
    model_path="data/models/pose_landmarker_heavy.task",
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    running_mode="VIDEO"
)
```

**Model options:**
- `pose_landmarker_lite.task` - Fastest, less accurate
- `pose_landmarker_full.task` - Balanced
- `pose_landmarker_heavy.task` - Most accurate (recommended)

Download models from: https://developers.google.com/mediapipe/solutions/vision/pose_landmarker

### 3. Frame Processing

Process each frame to extract landmarks:

```python
import cv2

landmarks_sequence = []

while True:
    frame_data = reader.read_frame()
    if frame_data is None:
        break

    # MediaPipe expects RGB
    rgb_frame = cv2.cvtColor(frame_data.image, cv2.COLOR_BGR2RGB)

    # Detect pose
    landmarks = estimator.estimate(
        rgb_frame,
        timestamp=frame_data.timestamp * 1000,  # Convert to ms
        frame_number=frame_data.frame_number
    )

    if landmarks:
        landmarks_sequence.append(landmarks)
    else:
        print(f"No pose detected in frame {frame_data.frame_number}")
```

### 4. Gait Analysis

Analyze the collected landmarks:

```python
from asdrp.analysis import (
    GaitAnalyzer,
    StrideAnalyzer,
    CadenceAnalyzer,
    SymmetryAnalyzer
)

# Create analyzer
analyzer = GaitAnalyzer(fps=reader.get_fps())

# Add metric calculators
analyzer.add_calculator(StrideAnalyzer(
    fps=reader.get_fps(),
    min_stride_time=0.4,
    max_stride_time=1.5
))
analyzer.add_calculator(CadenceAnalyzer(fps=reader.get_fps()))
analyzer.add_calculator(SymmetryAnalyzer(fps=reader.get_fps()))

# Run analysis
metrics = analyzer.analyze(landmarks_sequence)
```

### 5. Results Interpretation

Access the computed metrics:

```python
# Print summary
print("\n" + "="*60)
print("GAIT ANALYSIS RESULTS")
print("="*60)
print(f"Cadence:              {metrics.cadence:.1f} steps/min")
print(f"Stride Time:          {metrics.stride_time:.3f} s")
print(f"Stride Length:        {metrics.stride_length:.3f} (normalized)")
print(f"Stance Phase:         {metrics.stance_phase_duration:.3f} s")
print(f"Swing Phase:          {metrics.swing_phase_duration:.3f} s")
print(f"Symmetry Index:       {metrics.symmetry_index:.3f} (1=perfect)")
print(f"Total Strides:        {metrics.total_strides}")
print(f"Total Events:         {len(metrics.events)}")

# Export to JSON
import json
with open("gait_metrics.json", "w") as f:
    json.dump(metrics.to_dict(), f, indent=2)
```

---

## Processing Videos

### Reading Videos

#### Basic Reading

```python
with VideoFileReader("video.mp4") as reader:
    for _ in range(reader.get_frame_count()):
        frame_data = reader.read_frame()
        if frame_data:
            # Process frame_data.image
            pass
```

#### Seeking to Specific Frame

```python
reader = VideoFileReader("video.mp4")
reader.seek(100)  # Jump to frame 100
frame_data = reader.read_frame()
```

#### Processing Every Nth Frame

For faster processing, analyze every Nth frame:

```python
skip_frames = 2  # Process every other frame

frame_count = 0
while True:
    frame_data = reader.read_frame()
    if frame_data is None:
        break

    if frame_count % skip_frames == 0:
        # Process this frame
        pass

    frame_count += 1
```

### Handling Missing Detections

Not all frames will have successful pose detections:

```python
landmarks_sequence = []
missing_frames = []

for frame_num in range(reader.get_frame_count()):
    frame_data = reader.read_frame()
    if not frame_data:
        break

    rgb_frame = cv2.cvtColor(frame_data.image, cv2.COLOR_BGR2RGB)
    landmarks = estimator.estimate(rgb_frame, frame_number=frame_num)

    if landmarks:
        landmarks_sequence.append(landmarks)
    else:
        missing_frames.append(frame_num)

print(f"Detection rate: {len(landmarks_sequence)/frame_num*100:.1f}%")
print(f"Missing frames: {len(missing_frames)}")
```

---

## Analyzing Gait

### Stride Analysis

Detect heel strikes and toe offs:

```python
stride_analyzer = StrideAnalyzer(
    fps=30.0,
    min_stride_time=0.3,  # Minimum 0.3s per stride
    max_stride_time=2.0   # Maximum 2.0s per stride
)

stride_results = stride_analyzer.calculate(landmarks_sequence)

print(f"Total strides: {stride_results['total_strides']}")
print(f"Average stride time: {stride_results['stride_time']:.3f} s")
print(f"Average stride length: {stride_results['stride_length']:.3f}")

# Access detected events
events = stride_results['events']
heel_strikes = [e for e in events if e.event_type == GaitEventType.HEEL_STRIKE]
toe_offs = [e for e in events if e.event_type == GaitEventType.TOE_OFF]

print(f"Heel strikes: {len(heel_strikes)}")
print(f"Toe offs: {len(toe_offs)}")
```

### Cadence Analysis

Calculate running cadence:

```python
cadence_analyzer = CadenceAnalyzer(fps=30.0)
cadence_results = cadence_analyzer.calculate(landmarks_sequence, events)

print(f"Overall cadence: {cadence_results['cadence']:.1f} steps/min")
print(f"Left foot: {cadence_results['left_cadence']:.1f} steps/min")
print(f"Right foot: {cadence_results['right_cadence']:.1f} steps/min")
print(f"Average step time: {cadence_results['avg_step_time']:.3f} s")
```

#### Instantaneous Cadence

Track cadence over time:

```python
inst_cadence = cadence_analyzer.calculate_instantaneous_cadence(
    events,
    window_size=10.0  # 10-second windows
)

# Plot cadence over time
import matplotlib.pyplot as plt

times = [c['timestamp'] for c in inst_cadence]
cadences = [c['cadence'] for c in inst_cadence]

plt.figure(figsize=(10, 4))
plt.plot(times, cadences)
plt.xlabel('Time (s)')
plt.ylabel('Cadence (steps/min)')
plt.title('Instantaneous Cadence')
plt.grid(True)
plt.show()
```

#### Cadence Variability

Assess rhythm consistency:

```python
variability = cadence_analyzer.analyze_cadence_variability(events)

print(f"Mean cadence: {variability['mean_cadence']:.1f} steps/min")
print(f"Standard deviation: {variability['std_cadence']:.3f} s")
print(f"Coefficient of variation: {variability['cv_cadence']:.1f}%")
print(f"Variability index: {variability['variability_index']:.3f}")
```

### Symmetry Analysis

Evaluate left-right balance:

```python
symmetry_analyzer = SymmetryAnalyzer(fps=30.0)
symmetry_results = symmetry_analyzer.calculate(landmarks_sequence, events)

print(f"Overall symmetry: {symmetry_results['symmetry_index']:.3f}")
print(f"Temporal symmetry: {symmetry_results['temporal_symmetry']:.3f}")
print(f"Spatial symmetry: {symmetry_results['spatial_symmetry']:.3f}")
print(f"Kinematic symmetry: {symmetry_results['kinematic_symmetry']:.3f}")
```

### Using Individual Calculators vs GaitAnalyzer

**Option 1: Individual calculators** (more control)
```python
stride_analyzer = StrideAnalyzer(fps=30.0)
cadence_analyzer = CadenceAnalyzer(fps=30.0)

stride_results = stride_analyzer.calculate(landmarks_sequence)
cadence_results = cadence_analyzer.calculate(
    landmarks_sequence,
    events=stride_results['events']
)
```

**Option 2: GaitAnalyzer** (simpler, recommended)
```python
analyzer = GaitAnalyzer(fps=30.0)
analyzer.add_calculator(StrideAnalyzer(fps=30.0))
analyzer.add_calculator(CadenceAnalyzer(fps=30.0))

metrics = analyzer.analyze(landmarks_sequence)
# All metrics in one place
```

---

## Visualization

### Drawing Pose Overlays

Visualize detected pose on frames:

```python
from asdrp.visualization import PoseOverlay

overlay = PoseOverlay(
    landmark_color=(0, 255, 0),      # Green landmarks
    connection_color=(255, 255, 255), # White skeleton
    landmark_radius=5,
    connection_thickness=2,
    visibility_threshold=0.5
)

# Process video with overlay
reader.reset()  # Go back to start
while True:
    frame_data = reader.read_frame()
    if frame_data is None:
        break

    rgb_frame = cv2.cvtColor(frame_data.image, cv2.COLOR_BGR2RGB)
    landmarks = estimator.estimate(rgb_frame)

    if landmarks:
        # Convert landmarks to LandmarkPoint objects
        landmark_points = [
            LandmarkPoint(
                x=landmarks.landmarks[i, 0],
                y=landmarks.landmarks[i, 1],
                z=landmarks.landmarks[i, 2],
                visibility=landmarks.visibility[i]
            )
            for i in range(landmarks.num_landmarks)
        ]

        # Draw pose
        frame_with_pose = overlay.draw_pose(
            frame_data.image,
            landmark_points,
            draw_landmarks=True,
            draw_connections=True
        )

        cv2.imshow('Pose', frame_with_pose)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cv2.destroyAllWindows()
```

### Visualizing Gait Events

Highlight heel strikes and toe offs:

```python
# Determine current events for this frame
current_events = {
    'left_foot': None,
    'right_foot': None
}

for event in metrics.events:
    if event.frame_number == frame_data.frame_number:
        if event.foot == Foot.LEFT:
            current_events['left_foot'] = GaitEvent.FOOT_STRIKE if event.event_type == GaitEventType.HEEL_STRIKE else GaitEvent.TOE_OFF
        else:
            current_events['right_foot'] = GaitEvent.FOOT_STRIKE if event.event_type == GaitEventType.HEEL_STRIKE else GaitEvent.TOE_OFF

frame_with_events = overlay.draw_gait_events(
    frame_with_pose,
    current_events,
    landmark_points
)
```

### Adding Information Panels

Display metrics on frames:

```python
info = {
    'Frame': frame_data.frame_number,
    'Cadence': f"{metrics.cadence:.1f} spm",
    'Stride Time': f"{metrics.stride_time:.3f} s",
    'Symmetry': f"{metrics.symmetry_index:.3f}"
}

frame_with_info = overlay.add_info_panel(
    frame_with_events,
    info,
    position="top-left"
)
```

### Plotting Metrics

Create time-series plots:

```python
import matplotlib.pyplot as plt
import numpy as np

# Extract stride times
stride_times = []
stride_timestamps = []

for i in range(len(metrics.events) - 1):
    e1 = metrics.events[i]
    e2 = metrics.events[i + 1]
    if e1.foot == e2.foot and e1.event_type == GaitEventType.HEEL_STRIKE:
        stride_times.append(e2.timestamp - e1.timestamp)
        stride_timestamps.append(e1.timestamp)

# Plot
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

# Stride time over time
ax1.plot(stride_timestamps, stride_times, 'o-')
ax1.axhline(np.mean(stride_times), color='r', linestyle='--', label='Mean')
ax1.set_xlabel('Time (s)')
ax1.set_ylabel('Stride Time (s)')
ax1.set_title('Stride Time Over Duration')
ax1.legend()
ax1.grid(True)

# Distribution
ax2.hist(stride_times, bins=20, edgecolor='black')
ax2.axvline(np.mean(stride_times), color='r', linestyle='--', label='Mean')
ax2.set_xlabel('Stride Time (s)')
ax2.set_ylabel('Count')
ax2.set_title('Stride Time Distribution')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('stride_analysis.png', dpi=300)
plt.show()
```

---

## Advanced Usage

### Custom Metric Calculators

Create your own metric calculator:

```python
from asdrp.analysis import BaseMetricCalculator

class CustomMetricCalculator(BaseMetricCalculator):
    def __init__(self, fps: float = 30.0):
        super().__init__(fps)

    def calculate(self, landmarks_sequence, events=None):
        # Your custom analysis logic
        results = {
            'custom_metric': 0.0,
            # Add more metrics
        }
        return results

# Use it
analyzer = GaitAnalyzer(fps=30.0)
analyzer.add_calculator(CustomMetricCalculator(fps=30.0))
metrics = analyzer.analyze(landmarks_sequence)
```

### Landmark Utilities

Use helper functions for landmark operations:

```python
from asdrp.pose import LandmarkProcessor, PoseLandmarkIndex

# Calculate knee angle
knee_angle = LandmarkProcessor.get_joint_angle(
    landmarks,
    PoseLandmarkIndex.LEFT_HIP,
    PoseLandmarkIndex.LEFT_KNEE,
    PoseLandmarkIndex.LEFT_ANKLE,
    use_world_coordinates=True
)

# Calculate stride length
hip_to_ankle = LandmarkProcessor.get_distance(
    landmarks,
    PoseLandmarkIndex.LEFT_HIP,
    PoseLandmarkIndex.LEFT_ANKLE,
    use_world_coordinates=True
)

# Check if leg is visible
leg_visible = LandmarkProcessor.check_visibility(
    landmarks,
    [
        PoseLandmarkIndex.LEFT_HIP,
        PoseLandmarkIndex.LEFT_KNEE,
        PoseLandmarkIndex.LEFT_ANKLE
    ],
    threshold=0.7
)
```

### Batch Processing

Process multiple videos:

```python
import glob
from pathlib import Path

video_files = glob.glob("data/videos/*.mp4")

results = {}
for video_path in video_files:
    print(f"Processing {video_path}...")

    try:
        # Process video
        reader = VideoFileReader(video_path)
        # ... (pose detection and analysis)
        metrics = analyzer.analyze(landmarks_sequence)

        # Store results
        video_name = Path(video_path).stem
        results[video_name] = metrics.to_dict()

        reader.close()

    except Exception as e:
        print(f"Error processing {video_path}: {e}")
        continue

# Save all results
import json
with open("batch_results.json", "w") as f:
    json.dump(results, f, indent=2)
```

### Exporting Results

Export to different formats:

```python
import pandas as pd
import csv

# Export to CSV
metrics_dict = metrics.to_dict()
df = pd.DataFrame([metrics_dict])
df.to_csv('gait_metrics.csv', index=False)

# Export events to CSV
events_data = []
for event in metrics.events:
    events_data.append({
        'timestamp': event.timestamp,
        'frame': event.frame_number,
        'foot': event.foot.value,
        'event_type': event.event_type.value
    })

events_df = pd.DataFrame(events_data)
events_df.to_csv('gait_events.csv', index=False)

# Export to JSON with pretty printing
with open('gait_analysis.json', 'w') as f:
    json.dump({
        'metrics': metrics_dict,
        'events': events_data
    }, f, indent=2)
```

---

## Tips and Best Practices

### Video Recording

For best results when recording running videos:

1. **Camera position:** Side view, perpendicular to running direction
2. **Distance:** 3-5 meters from runner
3. **Height:** Camera at hip level
4. **Lighting:** Good, even lighting, avoid shadows
5. **Background:** Simple, contrasting background
6. **Duration:** At least 10 seconds of continuous running
7. **Frame rate:** 30 fps minimum, 60 fps preferred
8. **Resolution:** 1080p or higher

### Pose Detection

1. **Model selection:**
   - Use `heavy` model for best accuracy
   - Use `lite` for real-time processing
   - Use `full` for balanced performance

2. **Confidence thresholds:**
   - Start with 0.5
   - Increase to 0.7 for cleaner results
   - Decrease to 0.3 if missing too many frames

3. **Running mode:**
   - Use "VIDEO" mode for video files (better tracking)
   - Use "IMAGE" mode for individual images

### Analysis

1. **Frame rate:**
   - Ensure correct FPS is passed to analyzers
   - Use `reader.get_fps()` to get actual video FPS

2. **Stride time constraints:**
   - Adjust `min_stride_time` and `max_stride_time` based on runner
   - Recreational runners: 0.4-1.5s
   - Elite runners: 0.3-1.0s

3. **Data quality:**
   - Aim for >80% detection rate
   - Check for consistent visibility of key landmarks (hips, knees, ankles)

### Performance

1. **Memory usage:**
   - Process videos in chunks for long videos
   - Clear landmark sequences after analysis

2. **Speed:**
   - Skip frames for faster processing (every 2nd or 3rd frame)
   - Use GPU if available (configure MediaPipe)
   - Process multiple videos in parallel

---

## Troubleshooting

### Common Issues

#### No pose detected

**Symptoms:** Many frames return `None` for landmarks

**Solutions:**
- Lower `min_detection_confidence` to 0.3
- Ensure runner is fully visible in frame
- Check lighting and image quality
- Verify video format is supported

#### Incorrect gait events

**Symptoms:** Wrong heel strikes or toe offs detected

**Solutions:**
- Adjust `min_stride_time` and `max_stride_time`
- Check that runner is moving consistently
- Ensure side view of runner
- Verify FPS is correct

#### Low symmetry index

**Symptoms:** Symmetry index much lower than expected

**Solutions:**
- Check for camera angle issues
- Verify both feet are visible
- Ensure consistent detection on both sides
- May indicate actual asymmetry in gait

#### Memory errors

**Symptoms:** Out of memory errors during processing

**Solutions:**
- Process video in smaller chunks
- Skip frames (analyze every 2nd or 3rd frame)
- Reduce video resolution
- Close unused applications

#### Slow processing

**Symptoms:** Takes too long to process video

**Solutions:**
- Use `lite` model instead of `heavy`
- Skip frames
- Reduce video resolution
- Enable GPU acceleration
- Process shorter video clips

### Getting Help

If you encounter issues:

1. Check the error message and traceback
2. Verify input data format and parameters
3. Review examples in `examples/` directory
4. Check API documentation
5. Open an issue on GitHub with:
   - Error message
   - Code snippet
   - Video characteristics (if applicable)
   - System information

---

## Next Steps

- Explore the [Examples](examples.md) for more code samples
- Read the [API Reference](api_reference.md) for detailed documentation
- Check out the [Architecture](architecture.md) to understand system design
- See [Contributing](contributing.md) to help improve the project
