#!/usr/bin/env python3
"""
Quick Demo - Running Gait Analysis
==================================

This script demonstrates a quick gait analysis on the new portrait video.
Perfect for testing and demonstration purposes.

Usage:
    python quick_demo.py
"""

from pathlib import Path
from asdrp import GaitAnalysisPipeline
from asdrp.utils import create_default_config


def main():
    """Run quick gait analysis demo."""

    print("=" * 60)
    print("Running Gait Analysis - Quick Demo")
    print("=" * 60)
    print()

    # Configuration
    video_path = "data/running_gait_example2.mp4"
    model_path = "data/models/pose_landmarker_heavy.task"
    output_dir = "data/outputs/quick_demo"

    # Verify files exist
    if not Path(video_path).exists():
        print(f"❌ Error: Video not found at {video_path}")
        print("Please download the video first.")
        return

    if not Path(model_path).exists():
        print(f"❌ Error: Model not found at {model_path}")
        print("Please download the MediaPipe model first.")
        return

    print(f"📹 Video: {video_path}")
    print(f"🤖 Model: {model_path}")
    print(f"📁 Output: {output_dir}")
    print()

    # Create configuration
    print("⚙️  Creating pipeline configuration...")
    config = create_default_config(
        video_path=video_path,
        model_path=model_path,
        output_dir=output_dir
    )

    # Run analysis
    print("🚀 Starting gait analysis pipeline...")
    print()

    try:
        pipeline = GaitAnalysisPipeline(config)
        results = pipeline.run()

        # Display results
        print()
        print("=" * 60)
        print("✅ Analysis Complete!")
        print("=" * 60)
        print()
        print("📊 Gait Metrics:")
        print("-" * 60)
        print(f"  Cadence:           {results.metrics.cadence:.1f} steps/min")
        print(f"  Stride Time:       {results.metrics.stride_time:.3f} seconds")
        print(f"  Stride Length:     {results.metrics.stride_length:.3f} (normalized)")
        print(f"  Stance Phase:      {results.metrics.stance_phase_duration:.3f} seconds")
        print(f"  Swing Phase:       {results.metrics.swing_phase_duration:.3f} seconds")
        print(f"  Max Knee Flexion:  {results.metrics.knee_flexion_max:.1f}°")
        print(f"  Max Hip Extension: {results.metrics.hip_extension_max:.1f}°")
        print(f"  Symmetry Index:    {results.metrics.symmetry_index:.3f}")
        print()
        print("📁 Output Files:")
        print("-" * 60)
        output_path = Path(output_dir)
        if output_path.exists():
            for file in sorted(output_path.glob("*")):
                print(f"  ✓ {file.name}")
        print()
        print("🎉 Demo complete! Check the output folder for visualizations.")
        print()

    except Exception as e:
        print()
        print("=" * 60)
        print("❌ Error during analysis:")
        print("=" * 60)
        print(f"{e}")
        print()
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
