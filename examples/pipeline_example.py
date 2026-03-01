"""Example script demonstrating the complete gait analysis pipeline.

This script shows how to use the GaitAnalysisPipeline class to process
a running video and generate comprehensive analysis results.
"""

from pathlib import Path
import logging

# Import the pipeline and configuration utilities
from asdrp import GaitAnalysisPipeline
from asdrp.utils import create_default_config, PipelineConfig, VideoConfig, PoseEstimationConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


def main():
    """Main function to run the gait analysis pipeline."""

    # Define paths
    video_path = Path("data/videos/running_sample.mp4")
    model_path = Path("data/models/pose_landmarker.task")
    output_dir = Path("output/pipeline_example")

    logger.info("Starting gait analysis pipeline example")

    # Method 1: Using the default configuration helper
    logger.info("Method 1: Using default configuration")
    config = create_default_config(
        video_path=video_path,
        model_path=model_path,
        output_directory=output_dir,
    )

    # Method 2: Creating custom configuration (commented out for demonstration)
    # logger.info("Method 2: Using custom configuration")
    # config = PipelineConfig(
    #     video=VideoConfig(
    #         input_path=video_path,
    #         start_time=5.0,  # Start analysis at 5 seconds
    #         end_time=20.0,   # End at 20 seconds
    #         max_frames=450,  # Process at most 450 frames
    #     ),
    #     pose=PoseEstimationConfig(
    #         model_path=model_path,
    #         min_detection_confidence=0.7,
    #         min_tracking_confidence=0.7,
    #         smooth_landmarks=True,
    #         smoothing_window=5,
    #     ),
    #     analysis=GaitAnalysisConfig(
    #         fps=30.0,
    #         calculate_cadence=True,
    #         calculate_stride=True,
    #         calculate_symmetry=True,
    #         calculate_kinematics=True,
    #     ),
    #     visualization=VisualizationConfig(
    #         create_overlay_video=True,
    #         create_plots=True,
    #         create_report=True,
    #     ),
    #     project_name="Running Gait Analysis Example",
    #     output_directory=output_dir,
    #     verbose=True,
    # )

    # Print configuration
    logger.info(f"Configuration:\n{config}")

    # Method 1: Run pipeline directly
    logger.info("Running pipeline...")
    pipeline = GaitAnalysisPipeline(config)

    try:
        results = pipeline.run()

        # Access and display results
        metrics = results["metrics"]
        logger.info("\n" + "=" * 60)
        logger.info("GAIT ANALYSIS RESULTS")
        logger.info("=" * 60)
        logger.info(f"Cadence: {metrics.cadence:.1f} steps/min")
        logger.info(f"Stride Length: {metrics.stride_length:.2f} m")
        logger.info(f"Stride Time: {metrics.stride_time:.3f} s")
        logger.info(f"Stance Phase Duration: {metrics.stance_phase_duration:.3f} s")
        logger.info(f"Swing Phase Duration: {metrics.swing_phase_duration:.3f} s")
        logger.info(f"Symmetry Index: {metrics.symmetry_index:.3f}")
        logger.info(f"Total Strides: {metrics.total_strides}")
        logger.info(f"Analysis Duration: {metrics.analysis_duration:.2f} s")
        logger.info("=" * 60)

        # Display output paths
        if results["report_path"]:
            logger.info(f"\nReport generated: {results['report_path']}")

        if results["visualizations"]:
            logger.info("\nVisualizations created:")
            for viz_type, path in results["visualizations"].items():
                logger.info(f"  {viz_type}: {path}")

        logger.info(f"\nAll outputs saved to: {output_dir}")

    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        return 1

    # Method 2: Using context manager for automatic cleanup
    logger.info("\nAlternative: Using context manager")
    # with GaitAnalysisPipeline(config) as pipeline:
    #     results = pipeline.run()
    #     # Results are available here
    #     # Resources are automatically cleaned up on exit

    logger.info("Pipeline example complete!")
    return 0


def minimal_example():
    """Minimal example with just the essential code."""
    from asdrp import GaitAnalysisPipeline
    from asdrp.utils import create_default_config
    from pathlib import Path

    # Create configuration
    config = create_default_config(
        video_path=Path("data/videos/running_sample.mp4"),
        model_path=Path("data/models/pose_landmarker.task"),
        output_directory=Path("output/results"),
    )

    # Run pipeline
    pipeline = GaitAnalysisPipeline(config)
    results = pipeline.run()

    # Access results
    print(f"Cadence: {results['metrics'].cadence:.1f} steps/min")
    print(f"Symmetry: {results['metrics'].symmetry_index:.3f}")
    print(f"Report: {results['report_path']}")


def advanced_example():
    """Advanced example showing step-by-step pipeline control."""
    from asdrp import GaitAnalysisPipeline
    from asdrp.utils import create_default_config
    from pathlib import Path

    config = create_default_config(
        video_path=Path("data/videos/running_sample.mp4"),
        model_path=Path("data/models/pose_landmarker.task"),
    )

    # Create pipeline
    pipeline = GaitAnalysisPipeline(config)

    # Step 1: Setup
    pipeline.setup()
    logger.info("Pipeline components initialized")

    # Step 2: Process video
    pipeline.process_video()
    logger.info(f"Processed {len(pipeline.landmarks_sequence)} frames")

    # Step 3: Analyze gait
    pipeline.analyze_gait()
    logger.info(f"Detected {len(pipeline.metrics.events)} gait events")

    # Step 4: Create visualizations (optional)
    viz_paths = pipeline.create_visualizations()
    logger.info(f"Created {len(viz_paths)} visualizations")

    # Step 5: Generate report (optional)
    report_path = pipeline.generate_report()
    logger.info(f"Report saved to {report_path}")

    # Step 6: Cleanup
    pipeline.cleanup()
    logger.info("Resources released")

    return pipeline.metrics


if __name__ == "__main__":
    import sys

    # Check command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == "minimal":
            minimal_example()
        elif sys.argv[1] == "advanced":
            advanced_example()
        else:
            print("Usage: python pipeline_example.py [minimal|advanced]")
            sys.exit(1)
    else:
        # Run the full example
        sys.exit(main())
