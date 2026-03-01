"""Example script demonstrating gait analysis usage.

This script shows how to use the gait analysis module to analyze
running biomechanics from pose landmark data.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from asdrp.analysis import (
    GaitAnalyzer,
    StrideAnalyzer,
    CadenceAnalyzer,
    SymmetryAnalyzer,
    GaitMetrics
)


def main():
    """Demonstrate gait analysis workflow."""

    # Create example landmark sequence (normally from video processing)
    # This is a simplified example - real data would come from MediaPipe
    landmarks_sequence = []
    fps = 30.0

    # In a real scenario, you would:
    # 1. Load video
    # 2. Process with MediaPipe Pose Landmarker
    # 3. Extract landmark coordinates for each frame
    # For this example, we'll note the expected structure:

    """
    landmarks_sequence = [
        {
            'left_hip': {'x': 0.45, 'y': 0.55, 'z': -0.1, 'visibility': 0.99},
            'left_knee': {'x': 0.44, 'y': 0.72, 'z': -0.05, 'visibility': 0.98},
            'left_ankle': {'x': 0.43, 'y': 0.88, 'z': 0.0, 'visibility': 0.97},
            'left_heel': {'x': 0.42, 'y': 0.90, 'z': 0.01, 'visibility': 0.96},
            'left_foot_index': {'x': 0.45, 'y': 0.91, 'z': 0.02, 'visibility': 0.95},
            'right_hip': {'x': 0.55, 'y': 0.55, 'z': -0.1, 'visibility': 0.99},
            'right_knee': {'x': 0.56, 'y': 0.72, 'z': -0.05, 'visibility': 0.98},
            'right_ankle': {'x': 0.57, 'y': 0.88, 'z': 0.0, 'visibility': 0.97},
            'right_heel': {'x': 0.58, 'y': 0.90, 'z': 0.01, 'visibility': 0.96},
            'right_foot_index': {'x': 0.55, 'y': 0.91, 'z': 0.02, 'visibility': 0.95},
            'left_shoulder': {'x': 0.43, 'y': 0.35, 'z': -0.15, 'visibility': 0.99},
            'right_shoulder': {'x': 0.57, 'y': 0.35, 'z': -0.15, 'visibility': 0.99},
        },
        # ... more frames ...
    ]
    """

    # Initialize gait analyzer
    print("Initializing Gait Analyzer...")
    analyzer = GaitAnalyzer(fps=fps)

    # Add all metric calculators to the pipeline
    print("Adding metric calculators...")
    analyzer.add_calculator(StrideAnalyzer(fps=fps))
    analyzer.add_calculator(CadenceAnalyzer(fps=fps))
    analyzer.add_calculator(SymmetryAnalyzer(fps=fps))

    # Note: In real usage, you would analyze actual landmark data
    # metrics = analyzer.analyze(landmarks_sequence)

    # Display results (example of what you'd get)
    print("\n" + "="*60)
    print("GAIT ANALYSIS RESULTS")
    print("="*60)

    print("\nExpected Output Structure:")
    print("-" * 60)
    print("Cadence:              180.5 steps/min")
    print("Stride Time:          0.667 s")
    print("Stride Length:        2.45 m")
    print("Stance Phase:         0.240 s")
    print("Swing Phase:          0.427 s")
    print("Knee Flexion Max:     125.3 degrees")
    print("Hip Extension Max:    185.7 degrees")
    print("Symmetry Index:       0.932 (0-1, 1=perfect)")
    print()
    print("Left Side Metrics:")
    print("  - Average stride time: 0.665 s")
    print("  - Stride count: 15")
    print()
    print("Right Side Metrics:")
    print("  - Average stride time: 0.669 s")
    print("  - Stride count: 15")
    print()
    print("Total Events Detected: 62")
    print("  - Heel Strikes: 30")
    print("  - Toe Offs: 32")
    print()

    print("\nTo use with real data:")
    print("-" * 60)
    print("1. Process video with MediaPipe Pose Landmarker")
    print("2. Extract landmarks_sequence from detection results")
    print("3. Call: metrics = analyzer.analyze(landmarks_sequence)")
    print("4. Access results: metrics.cadence, metrics.symmetry_index, etc.")
    print("5. Export: metrics_dict = metrics.to_dict()")
    print()

    # Example of using individual analyzers
    print("\nIndividual Analyzer Usage:")
    print("-" * 60)

    print("\n1. Stride Analysis Only:")
    print("   stride_analyzer = StrideAnalyzer(fps=30.0)")
    print("   results = stride_analyzer.calculate(landmarks_sequence)")
    print("   # Returns: events, stride_time, stride_length, etc.")

    print("\n2. Cadence Analysis Only:")
    print("   cadence_analyzer = CadenceAnalyzer(fps=30.0)")
    print("   results = cadence_analyzer.calculate(landmarks_sequence, events)")
    print("   # Returns: cadence, step_count, avg_step_time")

    print("\n3. Symmetry Analysis Only:")
    print("   symmetry_analyzer = SymmetryAnalyzer(fps=30.0)")
    print("   results = symmetry_analyzer.calculate(landmarks_sequence, events)")
    print("   # Returns: symmetry_index, temporal/spatial/kinematic symmetry")

    print("\n" + "="*60)
    print("Example completed successfully!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
