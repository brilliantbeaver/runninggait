"""
Tests for VideoWriter.

This module tests video writing functionality including basic writing,
annotated writing, and various codecs.
"""

import pytest
import numpy as np
import cv2
from pathlib import Path
from asdrp.video.writer import VideoWriter, AnnotatedVideoWriter
from asdrp.video.frame import FrameData


class TestVideoWriterInit:
    """Test VideoWriter initialization."""

    def test_init_success(self, tmp_path):
        """Test successful initialization."""
        output_path = tmp_path / "output.mp4"
        writer = VideoWriter(output_path, fps=30.0, frame_size=(640, 480))

        assert writer.output_path == output_path
        assert writer.fps == 30.0
        assert writer.frame_size == (640, 480)
        assert writer.is_opened()
        assert writer.frames_written == 0

        writer.close()

    def test_init_invalid_fps(self, tmp_path):
        """Test initialization with invalid FPS."""
        output_path = tmp_path / "output.mp4"

        with pytest.raises(ValueError, match="fps"):
            VideoWriter(output_path, fps=0.0, frame_size=(640, 480))

        with pytest.raises(ValueError, match="fps"):
            VideoWriter(output_path, fps=-10.0, frame_size=(640, 480))

    def test_init_invalid_frame_size(self, tmp_path):
        """Test initialization with invalid frame size."""
        output_path = tmp_path / "output.mp4"

        with pytest.raises(ValueError, match="frame_size"):
            VideoWriter(output_path, fps=30.0, frame_size=(0, 480))

        with pytest.raises(ValueError, match="frame_size"):
            VideoWriter(output_path, fps=30.0, frame_size=(-640, 480))

    def test_init_auto_codec_detection(self, tmp_path):
        """Test automatic codec detection from file extension."""
        test_cases = [
            ("output.mp4", "mp4v"),
            ("output.avi", "XVID"),
            ("output.mov", "mp4v"),
        ]

        for filename, expected_codec in test_cases:
            output_path = tmp_path / filename
            writer = VideoWriter(output_path, fps=30.0, frame_size=(640, 480))
            assert writer.fourcc == expected_codec
            writer.close()

    def test_init_custom_codec(self, tmp_path):
        """Test initialization with custom codec."""
        output_path = tmp_path / "output.mp4"
        writer = VideoWriter(output_path, fps=30.0, frame_size=(640, 480), fourcc="H264")

        assert writer.fourcc == "H264"
        writer.close()

    def test_init_creates_directory(self, tmp_path):
        """Test that initialization creates output directory if needed."""
        output_path = tmp_path / "subdir" / "nested" / "output.mp4"
        writer = VideoWriter(output_path, fps=30.0, frame_size=(640, 480))

        assert output_path.parent.exists()
        writer.close()


class TestVideoWriterWriteFrame:
    """Test frame writing functionality."""

    def test_write_numpy_array(self, tmp_path):
        """Test writing numpy array frame."""
        output_path = tmp_path / "output.mp4"
        writer = VideoWriter(output_path, fps=30.0, frame_size=(640, 480))

        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        success = writer.write_frame(frame)

        assert success
        assert writer.frames_written == 1

        writer.close()

    def test_write_frame_data(self, tmp_path, sample_frame_data):
        """Test writing FrameData object."""
        output_path = tmp_path / "output.mp4"
        writer = VideoWriter(output_path, fps=30.0, frame_size=(640, 480))

        success = writer.write_frame(sample_frame_data)

        assert success
        assert writer.frames_written == 1

        writer.close()

    def test_write_multiple_frames(self, tmp_path):
        """Test writing multiple frames."""
        output_path = tmp_path / "output.mp4"
        writer = VideoWriter(output_path, fps=30.0, frame_size=(640, 480))

        for i in range(10):
            frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            writer.write_frame(frame)

        assert writer.frames_written == 10

        writer.close()

    def test_write_wrong_dimensions(self, tmp_path):
        """Test writing frame with wrong dimensions."""
        output_path = tmp_path / "output.mp4"
        writer = VideoWriter(output_path, fps=30.0, frame_size=(640, 480))

        # Wrong size frame
        frame = np.random.randint(0, 255, (360, 480, 3), dtype=np.uint8)

        with pytest.raises(ValueError, match="dimensions"):
            writer.write_frame(frame)

        writer.close()

    def test_write_wrong_channels(self, tmp_path):
        """Test writing frame with wrong number of channels."""
        output_path = tmp_path / "output.mp4"
        writer = VideoWriter(output_path, fps=30.0, frame_size=(640, 480), is_color=True)

        # Grayscale frame when color expected
        frame = np.random.randint(0, 255, (480, 640), dtype=np.uint8)

        with pytest.raises(ValueError, match="channels"):
            writer.write_frame(frame)

        writer.close()

    def test_write_after_close(self, tmp_path):
        """Test writing after closing writer."""
        output_path = tmp_path / "output.mp4"
        writer = VideoWriter(output_path, fps=30.0, frame_size=(640, 480))
        writer.close()

        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        with pytest.raises(RuntimeError, match="not opened"):
            writer.write_frame(frame)


class TestVideoWriterBatch:
    """Test batch writing functionality."""

    def test_write_frames_list(self, tmp_path):
        """Test writing list of frames."""
        output_path = tmp_path / "output.mp4"
        writer = VideoWriter(output_path, fps=30.0, frame_size=(640, 480))

        frames = [np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(5)]
        count = writer.write_frames(frames)

        assert count == 5
        assert writer.frames_written == 5

        writer.close()

    def test_write_frames_empty_list(self, tmp_path):
        """Test writing empty list."""
        output_path = tmp_path / "output.mp4"
        writer = VideoWriter(output_path, fps=30.0, frame_size=(640, 480))

        count = writer.write_frames([])

        assert count == 0
        assert writer.frames_written == 0

        writer.close()


class TestVideoWriterProperties:
    """Test property methods."""

    def test_is_opened(self, tmp_path):
        """Test is_opened method."""
        output_path = tmp_path / "output.mp4"
        writer = VideoWriter(output_path, fps=30.0, frame_size=(640, 480))

        assert writer.is_opened()

        writer.close()
        assert not writer.is_opened()

    def test_get_expected_duration(self, tmp_path):
        """Test calculating expected duration."""
        output_path = tmp_path / "output.mp4"
        writer = VideoWriter(output_path, fps=30.0, frame_size=(640, 480))

        # Write 90 frames at 30 fps = 3 seconds
        for _ in range(90):
            frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            writer.write_frame(frame)

        duration = writer.get_expected_duration()
        assert duration == pytest.approx(3.0, abs=0.1)

        writer.close()


class TestVideoWriterContextManager:
    """Test context manager functionality."""

    def test_context_manager(self, tmp_path):
        """Test using writer as context manager."""
        output_path = tmp_path / "output.mp4"

        with VideoWriter(output_path, fps=30.0, frame_size=(640, 480)) as writer:
            assert writer.is_opened()
            frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            writer.write_frame(frame)

        # Should be closed after exiting context
        assert not writer.is_opened()
        assert output_path.exists()


class TestVideoWriterRepr:
    """Test string representation."""

    def test_repr(self, tmp_path):
        """Test repr output."""
        output_path = tmp_path / "output.mp4"
        writer = VideoWriter(output_path, fps=30.0, frame_size=(640, 480))

        repr_str = repr(writer)
        assert "VideoWriter" in repr_str
        assert "fps=30.00" in repr_str
        assert "opened" in repr_str

        writer.close()


class TestAnnotatedVideoWriter:
    """Test AnnotatedVideoWriter functionality."""

    def test_init(self, tmp_path):
        """Test annotated writer initialization."""
        output_path = tmp_path / "output.mp4"
        writer = AnnotatedVideoWriter(
            output_path,
            fps=30.0,
            frame_size=(640, 480),
            show_frame_number=True,
            show_timestamp=True
        )

        assert writer.show_frame_number
        assert writer.show_timestamp
        writer.close()

    def test_write_annotated_frame(self, tmp_path, sample_frame_data):
        """Test writing frame with annotations."""
        output_path = tmp_path / "output.mp4"
        writer = AnnotatedVideoWriter(
            output_path,
            fps=30.0,
            frame_size=(640, 480),
            show_frame_number=True,
            show_timestamp=True
        )

        success = writer.write_annotated_frame(sample_frame_data)
        assert success
        assert writer.frames_written == 1

        writer.close()

    def test_write_annotated_multiple_frames(self, tmp_path):
        """Test writing multiple annotated frames."""
        output_path = tmp_path / "output.mp4"
        writer = AnnotatedVideoWriter(
            output_path,
            fps=30.0,
            frame_size=(640, 480),
            show_frame_number=True
        )

        for i in range(5):
            frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            frame_data = FrameData(
                frame_number=i,
                timestamp=i / 30.0,
                image=frame
            )
            writer.write_annotated_frame(frame_data)

        assert writer.frames_written == 5
        writer.close()

    def test_custom_annotation_colors(self, tmp_path):
        """Test custom annotation colors."""
        output_path = tmp_path / "output.mp4"
        writer = AnnotatedVideoWriter(
            output_path,
            fps=30.0,
            frame_size=(640, 480),
            text_color=(255, 0, 0),  # Red
            bg_color=(0, 0, 255)     # Blue
        )

        assert writer.text_color == (255, 0, 0)
        assert writer.bg_color == (0, 0, 255)
        writer.close()


class TestGrayscaleVideo:
    """Test writing grayscale videos."""

    def test_write_grayscale(self, tmp_path):
        """Test writing grayscale video."""
        output_path = tmp_path / "output.mp4"
        writer = VideoWriter(output_path, fps=30.0, frame_size=(640, 480), is_color=False)

        frame = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
        success = writer.write_frame(frame)

        assert success
        writer.close()

    def test_write_color_frame_to_grayscale_video(self, tmp_path):
        """Test writing color frame to grayscale video fails."""
        output_path = tmp_path / "output.mp4"
        writer = VideoWriter(output_path, fps=30.0, frame_size=(640, 480), is_color=False)

        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        with pytest.raises(ValueError, match="grayscale"):
            writer.write_frame(frame)

        writer.close()


def test_full_write_read_cycle(tmp_path):
    """Test writing and then reading back a video."""
    output_path = tmp_path / "test_video.mp4"

    # Write video
    with VideoWriter(output_path, fps=30.0, frame_size=(320, 240)) as writer:
        for i in range(30):
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            frame[:, :, i % 3] = (i * 8) % 256  # Vary colors
            writer.write_frame(frame)

    # Verify file exists and has size
    assert output_path.exists()
    assert output_path.stat().st_size > 0

    # Try to read back
    cap = cv2.VideoCapture(str(output_path))
    assert cap.isOpened()

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

    cap.release()

    # Should have read approximately the same number of frames
    # (codec may adjust slightly)
    assert frame_count >= 25


@pytest.mark.parametrize("fps", [15.0, 24.0, 30.0, 60.0])
def test_different_fps_values(tmp_path, fps):
    """Test writing videos with different FPS values."""
    output_path = tmp_path / f"output_{int(fps)}fps.mp4"
    writer = VideoWriter(output_path, fps=fps, frame_size=(640, 480))

    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    writer.write_frame(frame)

    assert writer.fps == fps
    writer.close()


@pytest.mark.parametrize("resolution", [(320, 240), (640, 480), (1280, 720), (1920, 1080)])
def test_different_resolutions(tmp_path, resolution):
    """Test writing videos with different resolutions."""
    output_path = tmp_path / f"output_{resolution[0]}x{resolution[1]}.mp4"
    writer = VideoWriter(output_path, fps=30.0, frame_size=resolution)

    frame = np.random.randint(0, 255, (resolution[1], resolution[0], 3), dtype=np.uint8)
    writer.write_frame(frame)

    assert writer.frame_size == resolution
    writer.close()
