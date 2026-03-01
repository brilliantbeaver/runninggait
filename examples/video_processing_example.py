"""Example usage of the video processing module.

This script demonstrates how to use the video module to read a video file,
process frames, and write annotated output.
"""

from pathlib import Path

from asdrp.video import AnnotatedVideoWriter, VideoFileReader


def basic_video_reading_example(video_path: str) -> None:
    """Demonstrate basic video reading.

    Args:
        video_path: Path to input video file.
    """
    print("=== Basic Video Reading Example ===")

    with VideoFileReader(video_path) as reader:
        print(f"Video: {reader.video_path}")
        print(f"FPS: {reader.get_fps()}")
        print(f"Total frames: {reader.get_frame_count()}")
        print(f"Resolution: {reader.get_resolution()}")
        print(f"Duration: {reader.get_duration():.2f} seconds")
        print()

        # Read first 5 frames
        print("Reading first 5 frames:")
        for i in range(5):
            frame = reader.read_frame()
            if frame is None:
                break
            print(f"  Frame {frame.frame_number}: "
                  f"timestamp={frame.timestamp:.3f}s, "
                  f"shape={frame.shape}")


def annotated_video_output_example(input_path: str, output_path: str) -> None:
    """Demonstrate reading a video and writing annotated output.

    Args:
        input_path: Path to input video file.
        output_path: Path for output annotated video.
    """
    print("\n=== Annotated Video Output Example ===")

    with VideoFileReader(input_path) as reader:
        fps = reader.get_fps()
        resolution = reader.get_resolution()

        print(f"Processing {input_path}")
        print(f"Output will be saved to: {output_path}")

        with AnnotatedVideoWriter(
            output_path=output_path,
            fps=fps,
            frame_size=resolution,
            show_frame_number=True,
            show_timestamp=True,
        ) as writer:
            frame_count = 0
            while True:
                frame = reader.read_frame()
                if frame is None:
                    break

                # Here you could add pose detection, gait analysis, etc.
                # frame.add_metadata('pose_detected', True)

                writer.write_annotated_frame(frame)
                frame_count += 1

                if frame_count % 30 == 0:
                    print(f"  Processed {frame_count} frames...")

            print(f"Done! Wrote {frame_count} frames to {output_path}")


def frame_seeking_example(video_path: str) -> None:
    """Demonstrate seeking to specific frames.

    Args:
        video_path: Path to input video file.
    """
    print("\n=== Frame Seeking Example ===")

    with VideoFileReader(video_path) as reader:
        total_frames = reader.get_frame_count()

        # Seek to middle of video
        middle_frame = total_frames // 2
        print(f"Seeking to frame {middle_frame} (middle of video)...")

        if reader.seek(middle_frame):
            frame = reader.read_frame()
            if frame:
                print(f"  Successfully read frame {frame.frame_number} "
                      f"at timestamp {frame.timestamp:.2f}s")
        else:
            print("  Seek failed!")

        # Reset to beginning
        print("Resetting to beginning...")
        if reader.reset():
            frame = reader.read_frame()
            if frame:
                print(f"  Successfully read frame {frame.frame_number}")


def main() -> None:
    """Run all examples."""
    # Note: Update this path to point to an actual video file
    video_path = "path/to/your/video.mp4"

    # Check if file exists
    if not Path(video_path).exists():
        print("Please update the video_path variable to point to a valid video file.")
        print("\nModule structure is correctly installed!")
        print("\nAvailable classes:")
        print("  - FrameData: Data structure for video frames")
        print("  - VideoFileReader: Read video files frame-by-frame")
        print("  - VideoWriter: Write frames to video files")
        print("  - AnnotatedVideoWriter: Write videos with annotations")
        return

    # Run examples
    basic_video_reading_example(video_path)
    frame_seeking_example(video_path)

    # Uncomment to test video writing (creates output file)
    # output_path = "output_annotated.mp4"
    # annotated_video_output_example(video_path, output_path)


if __name__ == "__main__":
    main()
