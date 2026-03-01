"""
Example usage of the pose estimation module.

This script demonstrates how to use the core pose estimation components
for running gait analysis.
"""

import numpy as np
from asdrp.pose import (
    MediaPipePoseEstimator,
    PoseTracker,
    LandmarkProcessor,
    PoseLandmarkIndex,
)


def example_basic_estimation():
    """Example: Basic pose estimation from a single image."""
    print("=" * 60)
    print("Example 1: Basic Pose Estimation")
    print("=" * 60)

    # Initialize the estimator
    # Note: You need to download the model file from:
    # https://developers.google.com/mediapipe/solutions/vision/pose_landmarker
    model_path = "models/pose_landmarker.task"

    try:
        with MediaPipePoseEstimator(
            model_path=model_path,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as estimator:
            # Create a dummy image (replace with actual image loading)
            image = np.zeros((480, 640, 3), dtype=np.uint8)

            # Estimate pose
            landmarks = estimator.estimate(image, timestamp=0.0, frame_number=0)

            if landmarks:
                print(f"✓ Detected pose with {landmarks.num_landmarks} landmarks")
                print(f"  Frame: {landmarks.frame_number}")
                print(f"  Timestamp: {landmarks.timestamp}ms")
            else:
                print("✗ No pose detected")

    except FileNotFoundError:
        print(f"✗ Model file not found: {model_path}")
        print("  Download from: https://developers.google.com/mediapipe/solutions/vision/pose_landmarker")


def example_temporal_tracking():
    """Example: Multi-frame tracking with temporal smoothing."""
    print("\n" + "=" * 60)
    print("Example 2: Temporal Tracking with Smoothing")
    print("=" * 60)

    # Initialize tracker with 5-frame history
    tracker = PoseTracker(window_size=5, sigma=1.0)

    print(f"Tracker initialized:")
    print(f"  Window size: {tracker.window_size}")
    print(f"  Sigma: {tracker.sigma}")
    print(f"  Is tracking: {tracker.is_tracking}")

    # Simulate adding detections (replace with actual detections)
    # In real usage, you would get these from MediaPipePoseEstimator
    print("\nSimulating frame additions...")
    for i in range(3):
        # Create dummy landmarks
        from asdrp.pose import PoseLandmarks

        dummy_landmarks = PoseLandmarks(
            landmarks=np.random.rand(33, 3).astype(np.float32),
            visibility=np.random.rand(33).astype(np.float32),
            world_landmarks=np.random.rand(33, 3).astype(np.float32),
            timestamp=float(i * 33.33),  # ~30fps
            frame_number=i,
        )
        tracker.add_detection(dummy_landmarks)
        print(f"  Frame {i}: History size = {tracker.history_size}")

    # Get smoothed result
    smoothed = tracker.get_smoothed_landmarks(mode="gaussian")
    if smoothed:
        print(f"\n✓ Smoothed landmarks obtained")
        print(f"  Frame: {smoothed.frame_number}")
        print(f"  Timestamp: {smoothed.timestamp}ms")


def example_landmark_analysis():
    """Example: Analyzing landmarks (angles, distances, etc.)."""
    print("\n" + "=" * 60)
    print("Example 3: Landmark Analysis")
    print("=" * 60)

    # Create dummy landmarks for demonstration
    from asdrp.pose import PoseLandmarks

    # Simulate realistic pose data
    landmarks = PoseLandmarks(
        landmarks=np.random.rand(33, 3).astype(np.float32),
        visibility=np.ones(33, dtype=np.float32) * 0.9,
        world_landmarks=np.random.rand(33, 3).astype(np.float32),
        timestamp=0.0,
        frame_number=0,
    )

    # Calculate knee angle (hip -> knee -> ankle)
    try:
        left_knee_angle = LandmarkProcessor.get_joint_angle(
            landmarks,
            PoseLandmarkIndex.LEFT_HIP,
            PoseLandmarkIndex.LEFT_KNEE,
            PoseLandmarkIndex.LEFT_ANKLE,
            use_world_coordinates=True,
        )
        print(f"✓ Left knee angle: {left_knee_angle:.2f}°")
    except Exception as e:
        print(f"✗ Knee angle calculation: {e}")

    # Calculate distance between hips
    try:
        hip_width = LandmarkProcessor.get_distance(
            landmarks,
            PoseLandmarkIndex.LEFT_HIP,
            PoseLandmarkIndex.RIGHT_HIP,
            use_world_coordinates=True,
        )
        print(f"✓ Hip width: {hip_width:.4f}m")
    except Exception as e:
        print(f"✗ Hip width calculation: {e}")

    # Calculate hip center (midpoint)
    try:
        hip_center = LandmarkProcessor.get_midpoint(
            landmarks,
            PoseLandmarkIndex.LEFT_HIP,
            PoseLandmarkIndex.RIGHT_HIP,
            use_world_coordinates=True,
        )
        print(f"✓ Hip center: ({hip_center[0]:.4f}, {hip_center[1]:.4f}, {hip_center[2]:.4f})")
    except Exception as e:
        print(f"✗ Hip center calculation: {e}")

    # Check visibility of leg landmarks
    leg_landmarks = [
        PoseLandmarkIndex.LEFT_HIP,
        PoseLandmarkIndex.LEFT_KNEE,
        PoseLandmarkIndex.LEFT_ANKLE,
    ]
    is_visible = LandmarkProcessor.check_visibility(
        landmarks, leg_landmarks, threshold=0.7
    )
    print(f"✓ Left leg visible (>0.7): {is_visible}")

    # Normalize landmarks
    try:
        normalized = LandmarkProcessor.normalize_to_reference(
            landmarks, PoseLandmarkIndex.LEFT_HIP, PoseLandmarkIndex.RIGHT_HIP
        )
        print(f"✓ Landmarks normalized to hip width")
    except Exception as e:
        print(f"✗ Normalization: {e}")


def example_gait_analysis():
    """Example: Running gait analysis workflow."""
    print("\n" + "=" * 60)
    print("Example 4: Running Gait Analysis Workflow")
    print("=" * 60)

    print("\nTypical workflow for running gait analysis:")
    print("\n1. Initialize components")
    print("   - MediaPipePoseEstimator for detection")
    print("   - PoseTracker for temporal smoothing")

    print("\n2. Process video frames")
    print("   - Estimate pose for each frame")
    print("   - Add detections to tracker")
    print("   - Get smoothed landmarks")

    print("\n3. Extract gait metrics")
    print("   - Knee angles (flexion/extension)")
    print("   - Hip angles")
    print("   - Ankle angles")
    print("   - Step length")
    print("   - Stride length")
    print("   - Cadence")

    print("\n4. Analyze gait patterns")
    print("   - Identify strike/swing phases")
    print("   - Detect anomalies")
    print("   - Generate visualizations")

    print("\n5. Generate reports")
    print("   - Statistical summaries")
    print("   - Temporal plots")
    print("   - Comparative analysis")


def main():
    """Run all examples."""
    print("\n" + "=" * 60)
    print("POSE ESTIMATION MODULE EXAMPLES")
    print("=" * 60)

    example_basic_estimation()
    example_temporal_tracking()
    example_landmark_analysis()
    example_gait_analysis()

    print("\n" + "=" * 60)
    print("Examples completed!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
