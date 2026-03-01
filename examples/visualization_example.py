"""
Example usage of the visualization module.

This script demonstrates how to use the visualization classes for:
- Drawing pose overlays on video frames
- Creating gait metric plots
- Generating analysis reports
"""

import numpy as np
import pandas as pd
import cv2
from pathlib import Path

# Import visualization classes
from asdrp.visualization import (
    PoseOverlay,
    LandmarkPoint,
    GaitEvent,
    MetricsPlotter,
    ReportGenerator,
    POSE_LANDMARKS,
)


def create_sample_landmarks():
    """Create sample pose landmarks for demonstration."""
    landmarks = []
    # Create 33 landmarks (MediaPipe Pose standard)
    for i in range(33):
        # Random normalized coordinates
        x = 0.3 + np.random.rand() * 0.4
        y = 0.2 + np.random.rand() * 0.6
        z = np.random.rand() * 0.1
        visibility = 0.8 + np.random.rand() * 0.2
        landmarks.append(LandmarkPoint(x, y, z, visibility))
    return landmarks


def example_pose_overlay():
    """Demonstrate pose overlay visualization."""
    print("Example 1: Pose Overlay")
    print("-" * 50)

    # Create a sample frame
    frame = np.ones((720, 1280, 3), dtype=np.uint8) * 255

    # Create pose overlay
    overlay = PoseOverlay(
        landmark_color=(0, 255, 0),
        connection_color=(255, 255, 255),
        landmark_radius=5,
    )

    # Generate sample landmarks
    landmarks = create_sample_landmarks()

    # Draw pose
    output_frame = overlay.draw_pose(frame, landmarks)

    # Draw gait events
    events = {
        'left_foot': GaitEvent.FOOT_STRIKE,
        'right_foot': GaitEvent.TOE_OFF,
    }
    output_frame = overlay.draw_gait_events(output_frame, events, landmarks)

    # Draw angle measurement (knee angle)
    knee_angle = 145.0
    joint_indices = (
        POSE_LANDMARKS['left_hip'],
        POSE_LANDMARKS['left_knee'],
        POSE_LANDMARKS['left_ankle']
    )
    output_frame = overlay.draw_angle(
        output_frame,
        landmarks,
        joint_indices,
        knee_angle,
        label="Left Knee"
    )

    # Add info panel
    info = {
        'Frame': 100,
        'Time': '3.33s',
        'Cadence': '180 spm',
    }
    output_frame = overlay.add_info_panel(output_frame, info, position="top-left")

    # Save the result
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    cv2.imwrite(str(output_dir / "pose_overlay_example.png"), output_frame)

    print(f"Pose overlay saved to: {output_dir / 'pose_overlay_example.png'}")
    print()


def example_plots():
    """Demonstrate metric plotting."""
    print("Example 2: Metric Plotting")
    print("-" * 50)

    # Create sample data
    time = np.linspace(0, 10, 300)
    left_knee = 140 + 20 * np.sin(2 * np.pi * 1.5 * time) + np.random.randn(300) * 2
    right_knee = 138 + 20 * np.sin(2 * np.pi * 1.5 * time + 0.5) + np.random.randn(300) * 2
    left_hip = 165 + 15 * np.sin(2 * np.pi * 1.5 * time) + np.random.randn(300) * 1.5
    right_hip = 163 + 15 * np.sin(2 * np.pi * 1.5 * time + 0.5) + np.random.randn(300) * 1.5

    data = pd.DataFrame({
        'time': time,
        'left_knee_angle': left_knee,
        'right_knee_angle': right_knee,
        'left_hip_angle': left_hip,
        'right_hip_angle': right_hip,
    })

    # Create plotter
    plotter = MetricsPlotter(figsize=(12, 8), dpi=150)

    # Plot 1: Angles over time
    fig1 = plotter.plot_angles_over_time(
        data,
        angles=['left_knee_angle', 'right_knee_angle', 'left_hip_angle', 'right_hip_angle'],
        title="Joint Angles During Running",
        save_path=Path("output/angles_over_time.png"),
    )

    # Create gait cycle data
    cycle_percent = np.linspace(0, 100, 100)
    cycle_data = pd.DataFrame({
        'cycle_percent': cycle_percent,
        'left_knee_angle': 140 + 25 * np.sin(2 * np.pi * cycle_percent / 100),
        'right_knee_angle': 138 + 25 * np.sin(2 * np.pi * cycle_percent / 100),
    })
    cycle_data['cycle_id'] = 0

    # Plot 2: Gait cycle
    fig2 = plotter.plot_gait_cycle(
        cycle_data,
        angle_columns=['left_knee_angle', 'right_knee_angle'],
        title="Knee Angles Across Gait Cycle",
        save_path=Path("output/gait_cycle.png"),
    )

    # Plot 3: Symmetry
    fig3 = plotter.plot_symmetry(
        data,
        left_column='left_knee_angle',
        right_column='right_knee_angle',
        title="Knee Angle Symmetry Analysis",
        save_path=Path("output/symmetry_analysis.png"),
    )

    # Plot 4: Stride metrics
    stride_metrics = {
        'Stride Time (s)': np.random.normal(0.72, 0.05, 20),
        'Stride Length (m)': np.random.normal(2.1, 0.1, 20),
        'Cadence (spm)': np.random.normal(175, 5, 20),
    }

    fig4 = plotter.plot_stride_metrics(
        stride_metrics,
        title="Stride Metrics Summary",
        save_path=Path("output/stride_metrics.png"),
    )

    # Close all figures
    plotter.close_all()

    print("Plots saved to: output/")
    print("  - angles_over_time.png")
    print("  - gait_cycle.png")
    print("  - symmetry_analysis.png")
    print("  - stride_metrics.png")
    print()


def example_report():
    """Demonstrate report generation."""
    print("Example 3: Report Generation")
    print("-" * 50)

    # Create sample metrics
    metrics = {
        'temporal': {
            'stride_time': {'mean': 0.72, 'std': 0.05, 'min': 0.65, 'max': 0.82},
            'stride_length': {'mean': 2.1, 'std': 0.1, 'min': 1.95, 'max': 2.3},
            'cadence': {'mean': 175.5, 'std': 4.2, 'min': 168, 'max': 185},
            'speed': {'mean': 3.5, 'std': 0.15, 'min': 3.2, 'max': 3.8},
        },
        'kinematics': {
            'left_knee_angle': {'mean': 142.5, 'std': 8.3, 'min': 125, 'max': 165},
            'right_knee_angle': {'mean': 141.8, 'std': 8.5, 'min': 123, 'max': 164},
            'left_hip_angle': {'mean': 165.2, 'std': 6.1, 'min': 150, 'max': 178},
            'right_hip_angle': {'mean': 164.8, 'std': 6.3, 'min': 149, 'max': 177},
        },
        'symmetry': {
            'overall_symmetry_index': {'mean': 96.5, 'std': 1.2},
            'knee_symmetry': 97.2,
            'hip_symmetry': 98.1,
        },
    }

    # Create report generator
    report_gen = ReportGenerator(
        project_name="Running Gait Analysis",
        author="Example User",
    )

    # Generate text summary
    summary_text = report_gen.generate_summary(
        metrics,
        output_path=Path("output/analysis_summary.txt"),
    )

    print("Text Summary:")
    print(summary_text[:500] + "...")
    print()

    # Generate HTML report
    html_content = report_gen.generate_html(
        metrics,
        summary_text="This analysis shows good running form with minimal asymmetry and optimal cadence.",
        output_path=Path("output/analysis_report.html"),
    )

    print("Reports saved to: output/")
    print("  - analysis_summary.txt")
    print("  - analysis_report.html")
    print()


def main():
    """Run all examples."""
    print("\n" + "=" * 50)
    print("Visualization Module Examples")
    print("=" * 50 + "\n")

    # Create output directory
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    # Run examples
    example_pose_overlay()
    example_plots()
    example_report()

    print("=" * 50)
    print("All examples completed successfully!")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
