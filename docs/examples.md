# Code Examples and Recipes

A collection of practical examples demonstrating various use cases of the Running Gait Analysis system.

## Table of Contents

- [Basic Examples](#basic-examples)
- [Video Processing](#video-processing)
- [Pose Estimation](#pose-estimation)
- [Gait Analysis](#gait-analysis)
- [Visualization](#visualization)
- [Advanced Techniques](#advanced-techniques)
- [Real-World Applications](#real-world-applications)

---

## Basic Examples

### Minimal Working Example

The simplest possible gait analysis:

```python
from asdrp.video import VideoFileReader
from asdrp.pose import MediaPipePoseEstimator
from asdrp.analysis import GaitAnalyzer, StrideAnalyzer, CadenceAnalyzer
import cv2

# Load video
reader = VideoFileReader("running_video.mp4")

# Initialize pose estimator
estimator = MediaPipePoseEstimator("data/models/pose_landmarker_heavy.task")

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

# Analyze
analyzer = GaitAnalyzer(fps=reader.get_fps())
analyzer.add_calculator(StrideAnalyzer(fps=reader.get_fps()))
analyzer.add_calculator(CadenceAnalyzer(fps=reader.get_fps()))

metrics = analyzer.analyze(landmarks_sequence)

# Results
print(f"Cadence: {metrics.cadence:.1f} steps/min")
print(f"Stride Time: {metrics.stride_time:.3f} s")

# Cleanup
reader.close()
estimator.close()
```

### Using Context Managers

Recommended approach with automatic cleanup:

```python
from asdrp.video import VideoFileReader
from asdrp.pose import MediaPipePoseEstimator
from asdrp.analysis import GaitAnalyzer, StrideAnalyzer
import cv2

with VideoFileReader("running_video.mp4") as reader:
    with MediaPipePoseEstimator("data/models/pose_landmarker_heavy.task") as estimator:
        landmarks_sequence = []

        for _ in range(reader.get_frame_count()):
            frame_data = reader.read_frame()
            if not frame_data:
                break

            rgb_frame = cv2.cvtColor(frame_data.image, cv2.COLOR_BGR2RGB)
            landmarks = estimator.estimate(rgb_frame)

            if landmarks:
                landmarks_sequence.append(landmarks)

        analyzer = GaitAnalyzer(fps=reader.get_fps())
        analyzer.add_calculator(StrideAnalyzer(fps=reader.get_fps()))
        metrics = analyzer.analyze(landmarks_sequence)

        print(f"Analyzed {len(landmarks_sequence)} frames")
        print(f"Detected {metrics.total_strides} strides")
```

---

## Video Processing

### Reading Video Information

Extract video metadata:

```python
from asdrp.video import VideoFileReader

with VideoFileReader("running_video.mp4") as reader:
    print(f"Resolution: {reader.get_resolution()}")
    print(f"FPS: {reader.get_fps()}")
    print(f"Total frames: {reader.get_frame_count()}")
    print(f"Duration: {reader.get_duration():.2f} seconds")
    print(f"Status: {'Opened' if reader.is_opened() else 'Closed'}")
```

### Processing Specific Time Range

Analyze only a portion of the video:

```python
from asdrp.video import VideoFileReader
import cv2

with VideoFileReader("running_video.mp4") as reader:
    fps = reader.get_fps()

    # Process frames 300-600 (10-20 seconds at 30fps)
    start_frame = int(10 * fps)
    end_frame = int(20 * fps)

    reader.seek(start_frame)

    for frame_num in range(start_frame, end_frame):
        frame_data = reader.read_frame()
        if not frame_data:
            break

        # Process frame
        print(f"Processing frame {frame_data.frame_number}")
```

### Extracting Frames as Images

Save specific frames:

```python
from asdrp.video import VideoFileReader
import cv2
from pathlib import Path

output_dir = Path("output/frames")
output_dir.mkdir(parents=True, exist_ok=True)

with VideoFileReader("running_video.mp4") as reader:
    fps = reader.get_fps()

    # Extract one frame per second
    frame_interval = int(fps)

    frame_count = 0
    while True:
        frame_data = reader.read_frame()
        if not frame_data:
            break

        if frame_count % frame_interval == 0:
            output_path = output_dir / f"frame_{frame_count:04d}.jpg"
            cv2.imwrite(str(output_path), frame_data.image)
            print(f"Saved {output_path}")

        frame_count += 1
```

### Frame Skipping for Speed

Process every Nth frame:

```python
from asdrp.video import VideoFileReader
from asdrp.pose import MediaPipePoseEstimator
import cv2

skip_frames = 3  # Process every 3rd frame

with VideoFileReader("running_video.mp4") as reader:
    with MediaPipePoseEstimator("data/models/pose_landmarker_lite.task") as estimator:
        frame_count = 0
        landmarks_sequence = []

        while True:
            frame_data = reader.read_frame()
            if not frame_data:
                break

            if frame_count % skip_frames == 0:
                rgb_frame = cv2.cvtColor(frame_data.image, cv2.COLOR_BGR2RGB)
                landmarks = estimator.estimate(rgb_frame)

                if landmarks:
                    landmarks_sequence.append(landmarks)

            frame_count += 1

        print(f"Processed {len(landmarks_sequence)} of {frame_count} frames")
```

---

## Pose Estimation

### Basic Pose Detection

Detect pose in a single image:

```python
from asdrp.pose import MediaPipePoseEstimator
import cv2

# Load image
image = cv2.imread("runner.jpg")
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Detect pose
with MediaPipePoseEstimator("data/models/pose_landmarker_heavy.task") as estimator:
    landmarks = estimator.estimate(rgb_image)

    if landmarks:
        print(f"Detected {landmarks.num_landmarks} landmarks")
        print(f"Timestamp: {landmarks.timestamp}")

        # Access specific landmark
        from asdrp.pose import PoseLandmarkIndex
        left_knee = landmarks.get_landmark(PoseLandmarkIndex.LEFT_KNEE)
        print(f"Left knee position: {left_knee}")
    else:
        print("No pose detected")
```

### Batch Processing Images

Process multiple images efficiently:

```python
from asdrp.pose import MediaPipePoseEstimator
import cv2
import glob

image_paths = glob.glob("images/*.jpg")

# Load images
images = []
for path in image_paths:
    img = cv2.imread(path)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    images.append(rgb)

# Batch process
with MediaPipePoseEstimator("data/models/pose_landmarker_heavy.task") as estimator:
    results = estimator.estimate_batch(images)

    for i, landmarks in enumerate(results):
        if landmarks:
            print(f"Image {i}: Pose detected")
        else:
            print(f"Image {i}: No pose detected")
```

### Calculating Joint Angles

Measure angles at joints:

```python
from asdrp.pose import MediaPipePoseEstimator, LandmarkProcessor, PoseLandmarkIndex
import cv2

image = cv2.imread("runner.jpg")
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

with MediaPipePoseEstimator("data/models/pose_landmarker_heavy.task") as estimator:
    landmarks = estimator.estimate(rgb_image)

    if landmarks:
        # Calculate left knee angle
        left_knee_angle = LandmarkProcessor.get_joint_angle(
            landmarks,
            PoseLandmarkIndex.LEFT_HIP,
            PoseLandmarkIndex.LEFT_KNEE,
            PoseLandmarkIndex.LEFT_ANKLE,
            use_world_coordinates=True
        )

        # Calculate right knee angle
        right_knee_angle = LandmarkProcessor.get_joint_angle(
            landmarks,
            PoseLandmarkIndex.RIGHT_HIP,
            PoseLandmarkIndex.RIGHT_KNEE,
            PoseLandmarkIndex.RIGHT_ANKLE,
            use_world_coordinates=True
        )

        print(f"Left knee angle: {left_knee_angle:.1f}°")
        print(f"Right knee angle: {right_knee_angle:.1f}°")

        # Calculate hip angle
        left_hip_angle = LandmarkProcessor.get_joint_angle(
            landmarks,
            PoseLandmarkIndex.LEFT_SHOULDER,
            PoseLandmarkIndex.LEFT_HIP,
            PoseLandmarkIndex.LEFT_KNEE,
            use_world_coordinates=True
        )

        print(f"Left hip angle: {left_hip_angle:.1f}°")
```

### Measuring Distances

Calculate distances between landmarks:

```python
from asdrp.pose import LandmarkProcessor, PoseLandmarkIndex

# Assuming 'landmarks' is already obtained

# Calculate stride width (hip to hip)
hip_width = LandmarkProcessor.get_distance(
    landmarks,
    PoseLandmarkIndex.LEFT_HIP,
    PoseLandmarkIndex.RIGHT_HIP,
    use_world_coordinates=True
)

# Calculate leg length (hip to ankle)
left_leg_length = LandmarkProcessor.get_distance(
    landmarks,
    PoseLandmarkIndex.LEFT_HIP,
    PoseLandmarkIndex.LEFT_ANKLE,
    use_world_coordinates=True
)

print(f"Hip width: {hip_width:.3f} m")
print(f"Left leg length: {left_leg_length:.3f} m")

# Normalize measurements to hip width
normalized_leg_length = left_leg_length / hip_width
print(f"Normalized leg length: {normalized_leg_length:.3f}")
```

### Checking Landmark Visibility

Verify landmark quality:

```python
from asdrp.pose import LandmarkProcessor, PoseLandmarkIndex

# Check if all leg landmarks are visible
leg_landmarks = [
    PoseLandmarkIndex.LEFT_HIP,
    PoseLandmarkIndex.LEFT_KNEE,
    PoseLandmarkIndex.LEFT_ANKLE,
    PoseLandmarkIndex.LEFT_HEEL,
    PoseLandmarkIndex.LEFT_FOOT_INDEX
]

is_visible = LandmarkProcessor.check_visibility(
    landmarks,
    leg_landmarks,
    threshold=0.7
)

if is_visible:
    print("All leg landmarks are clearly visible")
else:
    print("Some landmarks are occluded or uncertain")

    # Check individual visibility
    for idx in leg_landmarks:
        visibility = landmarks.get_visibility(idx)
        print(f"  {idx.name}: {visibility:.3f}")
```

---

## Gait Analysis

### Stride Analysis

Detailed stride detection and analysis:

```python
from asdrp.analysis import StrideAnalyzer, GaitEventType, Foot

# Assuming landmarks_sequence is already collected

stride_analyzer = StrideAnalyzer(
    fps=30.0,
    min_stride_time=0.4,
    max_stride_time=1.5
)

results = stride_analyzer.calculate(landmarks_sequence)

# Print summary
print(f"Total strides: {results['total_strides']}")
print(f"Average stride time: {results['stride_time']:.3f} s")
print(f"Average stride length: {results['stride_length']:.3f}")
print(f"Stance phase: {results['stance_phase_duration']:.3f} s")
print(f"Swing phase: {results['swing_phase_duration']:.3f} s")

# Analyze events
events = results['events']
heel_strikes = [e for e in events if e.event_type == GaitEventType.HEEL_STRIKE]
toe_offs = [e for e in events if e.event_type == GaitEventType.TOE_OFF]

print(f"\nDetected {len(heel_strikes)} heel strikes")
print(f"Detected {len(toe_offs)} toe offs")

# Left vs right comparison
left_heel_strikes = [e for e in heel_strikes if e.foot == Foot.LEFT]
right_heel_strikes = [e for e in heel_strikes if e.foot == Foot.RIGHT]

print(f"\nLeft foot: {len(left_heel_strikes)} contacts")
print(f"Right foot: {len(right_heel_strikes)} contacts")

# Print first few events
print("\nFirst 5 events:")
for event in events[:5]:
    print(f"  {event}")
```

### Cadence Analysis with Variability

Analyze cadence and its consistency:

```python
from asdrp.analysis import CadenceAnalyzer

cadence_analyzer = CadenceAnalyzer(fps=30.0)

# Calculate basic cadence
cadence_results = cadence_analyzer.calculate(landmarks_sequence, events)

print(f"Overall cadence: {cadence_results['cadence']:.1f} steps/min")
print(f"Left foot: {cadence_results['left_cadence']:.1f} steps/min")
print(f"Right foot: {cadence_results['right_cadence']:.1f} steps/min")
print(f"Average step time: {cadence_results['avg_step_time']:.3f} s")

# Analyze variability
variability = cadence_analyzer.analyze_cadence_variability(events)

print(f"\nCadence Variability:")
print(f"  Mean: {variability['mean_cadence']:.1f} spm")
print(f"  Std Dev: {variability['std_cadence']:.3f} s")
print(f"  CV: {variability['cv_cadence']:.1f}%")
print(f"  Variability Index: {variability['variability_index']:.3f}")

# Interpret
if variability['cv_cadence'] < 3:
    print("  Interpretation: Excellent rhythm consistency")
elif variability['cv_cadence'] < 5:
    print("  Interpretation: Good rhythm consistency")
else:
    print("  Interpretation: Variable rhythm (may indicate fatigue)")
```

### Instantaneous Cadence Tracking

Track how cadence changes over time:

```python
from asdrp.analysis import CadenceAnalyzer
import matplotlib.pyplot as plt

cadence_analyzer = CadenceAnalyzer(fps=30.0)

# Calculate instantaneous cadence
inst_cadence = cadence_analyzer.calculate_instantaneous_cadence(
    events,
    window_size=5.0  # 5-second sliding window
)

# Extract data
times = [c['timestamp'] for c in inst_cadence]
cadences = [c['cadence'] for c in inst_cadence]

# Plot
plt.figure(figsize=(12, 6))
plt.plot(times, cadences, 'b-', linewidth=2)
plt.axhline(y=180, color='r', linestyle='--', label='Target: 180 spm')
plt.xlabel('Time (seconds)', fontsize=12)
plt.ylabel('Cadence (steps/min)', fontsize=12)
plt.title('Instantaneous Cadence Over Time', fontsize=14)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('cadence_timeline.png', dpi=300)
plt.show()
```

### Symmetry Analysis

Evaluate left-right balance:

```python
from asdrp.analysis import SymmetryAnalyzer

symmetry_analyzer = SymmetryAnalyzer(fps=30.0)
symmetry_results = symmetry_analyzer.calculate(landmarks_sequence, events)

print("Symmetry Analysis:")
print(f"  Overall Index: {symmetry_results['symmetry_index']:.3f}")
print(f"  Temporal Symmetry: {symmetry_results['temporal_symmetry']:.3f}")
print(f"  Spatial Symmetry: {symmetry_results['spatial_symmetry']:.3f}")
print(f"  Kinematic Symmetry: {symmetry_results['kinematic_symmetry']:.3f}")

# Interpret
overall = symmetry_results['symmetry_index']
if overall > 0.95:
    print("  Interpretation: Excellent symmetry")
elif overall > 0.90:
    print("  Interpretation: Good symmetry")
elif overall > 0.85:
    print("  Interpretation: Moderate asymmetry")
else:
    print("  Interpretation: Significant asymmetry detected")

# Detailed metrics
print("\nDetailed Metrics:")
for key, value in symmetry_results.items():
    if key not in ['symmetry_index', 'temporal_symmetry', 'spatial_symmetry', 'kinematic_symmetry']:
        print(f"  {key}: {value}")
```

---

## Visualization

### Drawing Pose on Video

Create annotated video with pose overlay:

```python
from asdrp.video import VideoFileReader
from asdrp.pose import MediaPipePoseEstimator
from asdrp.visualization import PoseOverlay, LandmarkPoint
import cv2

output_path = "output/annotated_video.mp4"

with VideoFileReader("running_video.mp4") as reader:
    with MediaPipePoseEstimator("data/models/pose_landmarker_heavy.task") as estimator:
        # Set up video writer
        fps = reader.get_fps()
        width, height = reader.get_resolution()

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # Set up overlay
        overlay = PoseOverlay(
            landmark_color=(0, 255, 0),
            connection_color=(255, 255, 255),
            landmark_radius=5,
            connection_thickness=2
        )

        while True:
            frame_data = reader.read_frame()
            if not frame_data:
                break

            rgb_frame = cv2.cvtColor(frame_data.image, cv2.COLOR_BGR2RGB)
            landmarks = estimator.estimate(rgb_frame)

            if landmarks:
                # Convert to LandmarkPoint objects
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
                annotated = overlay.draw_pose(
                    frame_data.image,
                    landmark_points
                )

                writer.write(annotated)
            else:
                writer.write(frame_data.image)

        writer.release()

print(f"Saved annotated video to {output_path}")
```

### Adding Gait Event Markers

Highlight foot strikes and toe offs:

```python
from asdrp.visualization import GaitEvent as VisGaitEvent
from asdrp.analysis import GaitEventType, Foot

# Assuming we have landmarks, events, and overlay already set up

for frame_num in range(len(landmarks_sequence)):
    # Find events for this frame
    current_events = {
        'left_foot': None,
        'right_foot': None
    }

    for event in events:
        if event.frame_number == frame_num:
            vis_event = (
                VisGaitEvent.FOOT_STRIKE
                if event.event_type == GaitEventType.HEEL_STRIKE
                else VisGaitEvent.TOE_OFF
            )

            if event.foot == Foot.LEFT:
                current_events['left_foot'] = vis_event
            else:
                current_events['right_foot'] = vis_event

    # Draw events
    frame_with_events = overlay.draw_gait_events(
        frame,
        current_events,
        landmark_points
    )
```

### Creating Information Panels

Add metrics display to video:

```python
# After computing metrics

info = {
    'Frame': frame_num,
    'Time': f"{frame_num/fps:.2f}s",
    'Cadence': f"{metrics.cadence:.1f} spm",
    'Stride': f"{metrics.stride_time:.2f}s",
    'Symmetry': f"{metrics.symmetry_index:.3f}"
}

frame_with_info = overlay.add_info_panel(
    frame,
    info,
    position="top-left"
)
```

### Plotting Joint Angles Over Time

Visualize knee flexion during running:

```python
from asdrp.pose import LandmarkProcessor, PoseLandmarkIndex
import matplotlib.pyplot as plt
import numpy as np

# Calculate knee angles for all frames
left_knee_angles = []
right_knee_angles = []
timestamps = []

for landmarks in landmarks_sequence:
    # Left knee
    left_angle = LandmarkProcessor.get_joint_angle(
        landmarks,
        PoseLandmarkIndex.LEFT_HIP,
        PoseLandmarkIndex.LEFT_KNEE,
        PoseLandmarkIndex.LEFT_ANKLE
    )
    left_knee_angles.append(left_angle)

    # Right knee
    right_angle = LandmarkProcessor.get_joint_angle(
        landmarks,
        PoseLandmarkIndex.RIGHT_HIP,
        PoseLandmarkIndex.RIGHT_KNEE,
        PoseLandmarkIndex.RIGHT_ANKLE
    )
    right_knee_angles.append(right_angle)

    timestamps.append(landmarks.timestamp / 1000.0)  # Convert to seconds

# Plot
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

# Time series
ax1.plot(timestamps, left_knee_angles, 'b-', label='Left Knee', linewidth=1.5)
ax1.plot(timestamps, right_knee_angles, 'r-', label='Right Knee', linewidth=1.5)
ax1.set_xlabel('Time (s)')
ax1.set_ylabel('Knee Angle (degrees)')
ax1.set_title('Knee Flexion During Running')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Distribution
ax2.hist(left_knee_angles, bins=30, alpha=0.5, label='Left', color='blue')
ax2.hist(right_knee_angles, bins=30, alpha=0.5, label='Right', color='red')
ax2.set_xlabel('Knee Angle (degrees)')
ax2.set_ylabel('Frequency')
ax2.set_title('Knee Angle Distribution')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('knee_angles.png', dpi=300)
plt.show()

# Print statistics
print(f"Left Knee - Mean: {np.mean(left_knee_angles):.1f}°, "
      f"Min: {np.min(left_knee_angles):.1f}°, "
      f"Max: {np.max(left_knee_angles):.1f}°")
print(f"Right Knee - Mean: {np.mean(right_knee_angles):.1f}°, "
      f"Min: {np.min(right_knee_angles):.1f}°, "
      f"Max: {np.max(right_knee_angles):.1f}°")
```

---

## Advanced Techniques

### Custom Metric Calculator

Create a custom analyzer for vertical oscillation:

```python
from asdrp.analysis import BaseMetricCalculator, GaitEvent
from asdrp.pose import PoseLandmarkIndex
import numpy as np
from typing import List, Dict, Any, Optional

class VerticalOscillationCalculator(BaseMetricCalculator):
    """Calculate vertical oscillation of center of mass."""

    def calculate(
        self,
        landmarks_sequence: List[Dict[str, Any]],
        events: Optional[List[GaitEvent]] = None
    ) -> Dict[str, Any]:
        """Calculate vertical oscillation metrics."""

        # Extract hip center vertical position over time
        hip_heights = []

        for landmarks in landmarks_sequence:
            # Get midpoint between hips
            left_hip = landmarks.get_world_landmark(PoseLandmarkIndex.LEFT_HIP)
            right_hip = landmarks.get_world_landmark(PoseLandmarkIndex.RIGHT_HIP)

            hip_center_y = (left_hip[1] + right_hip[1]) / 2
            hip_heights.append(hip_center_y)

        hip_heights = np.array(hip_heights)

        # Calculate oscillation metrics
        oscillation = np.max(hip_heights) - np.min(hip_heights)
        mean_height = np.mean(hip_heights)
        std_height = np.std(hip_heights)

        return {
            'vertical_oscillation': float(oscillation),
            'mean_height': float(mean_height),
            'std_height': float(std_height),
            'oscillation_ratio': float(oscillation / mean_height) if mean_height > 0 else 0.0
        }

# Use it
from asdrp.analysis import GaitAnalyzer

analyzer = GaitAnalyzer(fps=30.0)
analyzer.add_calculator(VerticalOscillationCalculator(fps=30.0))
metrics = analyzer.analyze(landmarks_sequence)

print(f"Vertical oscillation: {metrics.vertical_oscillation:.3f} m")
```

### Parallel Video Processing

Process multiple videos concurrently:

```python
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import glob

def process_video(video_path):
    """Process a single video and return metrics."""
    from asdrp.video import VideoFileReader
    from asdrp.pose import MediaPipePoseEstimator
    from asdrp.analysis import GaitAnalyzer, StrideAnalyzer
    import cv2

    try:
        with VideoFileReader(video_path) as reader:
            with MediaPipePoseEstimator("data/models/pose_landmarker_lite.task") as estimator:
                landmarks_sequence = []

                while True:
                    frame_data = reader.read_frame()
                    if not frame_data:
                        break

                    rgb_frame = cv2.cvtColor(frame_data.image, cv2.COLOR_BGR2RGB)
                    landmarks = estimator.estimate(rgb_frame)

                    if landmarks:
                        landmarks_sequence.append(landmarks)

                analyzer = GaitAnalyzer(fps=reader.get_fps())
                analyzer.add_calculator(StrideAnalyzer(fps=reader.get_fps()))
                metrics = analyzer.analyze(landmarks_sequence)

                return {
                    'video': Path(video_path).name,
                    'success': True,
                    'metrics': metrics.to_dict()
                }

    except Exception as e:
        return {
            'video': Path(video_path).name,
            'success': False,
            'error': str(e)
        }

# Process videos in parallel
video_files = glob.glob("data/videos/*.mp4")

with ProcessPoolExecutor(max_workers=4) as executor:
    futures = [executor.submit(process_video, vf) for vf in video_files]

    for future in as_completed(futures):
        result = future.result()
        if result['success']:
            print(f"✓ {result['video']}: "
                  f"Cadence={result['metrics']['cadence']:.1f} spm")
        else:
            print(f"✗ {result['video']}: {result['error']}")
```

### Exporting to Different Formats

Export analysis results:

```python
import json
import csv
import pandas as pd
from pathlib import Path

# Create output directory
output_dir = Path("output/analysis")
output_dir.mkdir(parents=True, exist_ok=True)

# 1. Export metrics to JSON
with open(output_dir / "metrics.json", "w") as f:
    json.dump(metrics.to_dict(), f, indent=2)

# 2. Export events to CSV
with open(output_dir / "events.csv", "w", newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Timestamp', 'Frame', 'Foot', 'Event Type'])

    for event in metrics.events:
        writer.writerow([
            event.timestamp,
            event.frame_number,
            event.foot.value,
            event.event_type.value
        ])

# 3. Export using pandas for more complex data
events_df = pd.DataFrame([
    {
        'timestamp': e.timestamp,
        'frame': e.frame_number,
        'foot': e.foot.value,
        'event_type': e.event_type.value
    }
    for e in metrics.events
])

events_df.to_csv(output_dir / "events_pandas.csv", index=False)
events_df.to_excel(output_dir / "events.xlsx", index=False)

# 4. Export summary report as text
with open(output_dir / "summary.txt", "w") as f:
    f.write("GAIT ANALYSIS SUMMARY\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"Cadence: {metrics.cadence:.1f} steps/min\n")
    f.write(f"Stride Time: {metrics.stride_time:.3f} s\n")
    f.write(f"Stride Length: {metrics.stride_length:.3f}\n")
    f.write(f"Stance Phase: {metrics.stance_phase_duration:.3f} s\n")
    f.write(f"Swing Phase: {metrics.swing_phase_duration:.3f} s\n")
    f.write(f"Symmetry Index: {metrics.symmetry_index:.3f}\n")
    f.write(f"Total Strides: {metrics.total_strides}\n")

print(f"Exported results to {output_dir}")
```

---

## Real-World Applications

### Complete Pipeline Script

A production-ready script:

```python
#!/usr/bin/env python3
"""
Complete gait analysis pipeline.

Usage:
    python analyze_gait.py input_video.mp4 --output output/ --model data/models/pose_landmarker_heavy.task
"""

import argparse
import json
import sys
from pathlib import Path
import cv2

from asdrp.video import VideoFileReader
from asdrp.pose import MediaPipePoseEstimator
from asdrp.analysis import GaitAnalyzer, StrideAnalyzer, CadenceAnalyzer, SymmetryAnalyzer

def main():
    parser = argparse.ArgumentParser(description="Analyze running gait from video")
    parser.add_argument("video", help="Path to input video file")
    parser.add_argument("--output", default="output", help="Output directory")
    parser.add_argument("--model", required=True, help="Path to MediaPipe model")
    parser.add_argument("--skip-frames", type=int, default=1, help="Process every Nth frame")
    parser.add_argument("--annotate", action="store_true", help="Create annotated video")

    args = parser.parse_args()

    # Validate inputs
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}")
        sys.exit(1)

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: Model file not found: {model_path}")
        sys.exit(1)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Processing: {video_path}")
    print(f"Output directory: {output_dir}")
    print(f"Skip frames: {args.skip_frames}")

    # Process video
    try:
        with VideoFileReader(str(video_path)) as reader:
            with MediaPipePoseEstimator(str(model_path)) as estimator:
                fps = reader.get_fps()
                print(f"Video FPS: {fps}")
                print(f"Total frames: {reader.get_frame_count()}")

                landmarks_sequence = []
                frame_count = 0

                while True:
                    frame_data = reader.read_frame()
                    if not frame_data:
                        break

                    if frame_count % args.skip_frames == 0:
                        rgb_frame = cv2.cvtColor(frame_data.image, cv2.COLOR_BGR2RGB)
                        landmarks = estimator.estimate(rgb_frame)

                        if landmarks:
                            landmarks_sequence.append(landmarks)

                    frame_count += 1

                    if frame_count % 100 == 0:
                        print(f"Processed {frame_count} frames...")

                print(f"Detection rate: {len(landmarks_sequence)/frame_count*100:.1f}%")

                # Analyze
                print("Analyzing gait...")
                analyzer = GaitAnalyzer(fps=fps)
                analyzer.add_calculator(StrideAnalyzer(fps=fps))
                analyzer.add_calculator(CadenceAnalyzer(fps=fps))
                analyzer.add_calculator(SymmetryAnalyzer(fps=fps))

                metrics = analyzer.analyze(landmarks_sequence)

                # Print results
                print("\n" + "="*50)
                print("ANALYSIS RESULTS")
                print("="*50)
                print(f"Cadence: {metrics.cadence:.1f} steps/min")
                print(f"Stride Time: {metrics.stride_time:.3f} s")
                print(f"Stride Length: {metrics.stride_length:.3f}")
                print(f"Symmetry: {metrics.symmetry_index:.3f}")
                print(f"Total Strides: {metrics.total_strides}")
                print("="*50)

                # Export results
                metrics_file = output_dir / f"{video_path.stem}_metrics.json"
                with open(metrics_file, "w") as f:
                    json.dump(metrics.to_dict(), f, indent=2)

                print(f"\nSaved metrics to: {metrics_file}")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
```

Save as `analyze_gait.py` and run:
```bash
python analyze_gait.py running_video.mp4 --model data/models/pose_landmarker_heavy.task --output results/
```

---

These examples cover the most common use cases. For more advanced scenarios, refer to the [API Reference](api_reference.md) and [User Guide](user_guide.md).
