"""
Tests for VideoFileReader.

This module tests video file reading functionality including frame extraction,
seeking, and metadata retrieval.
"""

import pytest
import numpy as np
import cv2
from pathlib import Path
from asdrp.video.reader import VideoFileReader
from asdrp.video.frame import FrameData


class TestVideoFileReaderInit:
    """Test VideoFileReader initialization."""

    def test_init_nonexistent_file(self, tmp_path):
        """Test initialization with nonexistent file."""
        video_path = tmp_path / "nonexistent.mp4"

        with pytest.raises(FileNotFoundError):
            VideoFileReader(video_path)

    def test_init_invalid_video_file(self, tmp_path):
        """Test initialization with invalid video file."""
        # Create a text file pretending to be a video
        video_path = tmp_path / "fake_video.mp4"
        video_path.write_text("not a video")

        with pytest.raises(ValueError, match="Failed to open"):
            VideoFileReader(video_path)

    def test_init_success(self, temp_video_file):
        """Test successful initialization."""
        reader = VideoFileReader(temp_video_file)

        assert reader.is_opened()
        assert reader.current_frame_number == 0
        assert reader.get_fps() > 0
        assert reader.get_frame_count() > 0

        reader.close()

    def test_init_with_string_path(self, temp_video_file):
        """Test initialization with string path instead of Path object."""
        reader = VideoFileReader(str(temp_video_file))

        assert reader.is_opened()
        reader.close()


class TestVideoFileReaderProperties:
    """Test VideoFileReader property methods."""

    def test_get_fps(self, temp_video_file):
        """Test getting FPS."""
        reader = VideoFileReader(temp_video_file)
        fps = reader.get_fps()

        assert fps == 30.0
        reader.close()

    def test_get_frame_count(self, temp_video_file):
        """Test getting frame count."""
        reader = VideoFileReader(temp_video_file)
        count = reader.get_frame_count()

        assert count == 60  # We created 60 frames
        reader.close()

    def test_get_resolution(self, temp_video_file):
        """Test getting video resolution."""
        reader = VideoFileReader(temp_video_file)
        width, height = reader.get_resolution()

        assert width == 640
        assert height == 480
        reader.close()

    def test_get_duration(self, temp_video_file):
        """Test getting video duration."""
        reader = VideoFileReader(temp_video_file)
        duration = reader.get_duration()

        # 60 frames at 30 fps = 2 seconds
        assert duration == pytest.approx(2.0, rel=0.1)
        reader.close()


class TestVideoFileReaderReadFrame:
    """Test frame reading functionality."""

    def test_read_first_frame(self, temp_video_file):
        """Test reading the first frame."""
        reader = VideoFileReader(temp_video_file)
        frame = reader.read_frame()

        assert frame is not None
        assert isinstance(frame, FrameData)
        assert frame.frame_number == 0
        assert frame.timestamp == 0.0
        assert frame.image.shape == (480, 640, 3)
        assert 'source' in frame.metadata

        reader.close()

    def test_read_multiple_frames(self, temp_video_file):
        """Test reading multiple frames sequentially."""
        reader = VideoFileReader(temp_video_file)

        frames = []
        for i in range(5):
            frame = reader.read_frame()
            assert frame is not None
            assert frame.frame_number == i
            frames.append(frame)

        assert len(frames) == 5
        reader.close()

    def test_read_all_frames(self, temp_video_file):
        """Test reading all frames until end."""
        reader = VideoFileReader(temp_video_file)

        frame_count = 0
        while True:
            frame = reader.read_frame()
            if frame is None:
                break
            frame_count += 1

        assert frame_count == reader.get_frame_count()
        reader.close()

    def test_read_after_end(self, temp_video_file):
        """Test reading after reaching end of video."""
        reader = VideoFileReader(temp_video_file)

        # Read all frames
        while reader.read_frame() is not None:
            pass

        # Try to read one more
        frame = reader.read_frame()
        assert frame is None

        reader.close()

    def test_frame_timestamp_progression(self, temp_video_file):
        """Test that frame timestamps progress correctly."""
        reader = VideoFileReader(temp_video_file)

        frames = []
        for _ in range(10):
            frame = reader.read_frame()
            if frame:
                frames.append(frame)

        # Check timestamps are increasing
        for i in range(len(frames) - 1):
            assert frames[i + 1].timestamp > frames[i].timestamp

        reader.close()


class TestVideoFileReaderSeek:
    """Test seeking functionality."""

    def test_seek_to_frame(self, temp_video_file):
        """Test seeking to specific frame."""
        reader = VideoFileReader(temp_video_file)

        success = reader.seek(10)
        assert success
        assert reader.current_frame_number == 10

        frame = reader.read_frame()
        assert frame is not None
        assert frame.frame_number == 10

        reader.close()

    def test_seek_to_start(self, temp_video_file):
        """Test seeking back to start."""
        reader = VideoFileReader(temp_video_file)

        # Read some frames
        for _ in range(5):
            reader.read_frame()

        # Seek back to start
        success = reader.seek(0)
        assert success
        assert reader.current_frame_number == 0

        frame = reader.read_frame()
        assert frame.frame_number == 0

        reader.close()

    def test_seek_negative_frame(self, temp_video_file):
        """Test seeking to negative frame number."""
        reader = VideoFileReader(temp_video_file)

        success = reader.seek(-1)
        assert not success

        reader.close()

    def test_seek_beyond_end(self, temp_video_file):
        """Test seeking beyond video end."""
        reader = VideoFileReader(temp_video_file)

        frame_count = reader.get_frame_count()
        success = reader.seek(frame_count + 10)
        assert not success

        reader.close()

    def test_reset(self, temp_video_file):
        """Test reset method."""
        reader = VideoFileReader(temp_video_file)

        # Read some frames
        for _ in range(10):
            reader.read_frame()

        # Reset
        success = reader.reset()
        assert success
        assert reader.current_frame_number == 0

        reader.close()


class TestVideoFileReaderContextManager:
    """Test context manager functionality."""

    def test_context_manager(self, temp_video_file):
        """Test using reader as context manager."""
        with VideoFileReader(temp_video_file) as reader:
            assert reader.is_opened()
            frame = reader.read_frame()
            assert frame is not None

        # Should be closed after exiting context
        assert not reader.is_opened()

    def test_exception_in_context(self, temp_video_file):
        """Test that reader is closed even with exception."""
        try:
            with VideoFileReader(temp_video_file) as reader:
                assert reader.is_opened()
                raise ValueError("Test exception")
        except ValueError:
            pass

        assert not reader.is_opened()


class TestVideoFileReaderCleanup:
    """Test resource cleanup."""

    def test_close(self, temp_video_file):
        """Test closing reader."""
        reader = VideoFileReader(temp_video_file)
        assert reader.is_opened()

        reader.close()
        assert not reader.is_opened()

    def test_read_after_close(self, temp_video_file):
        """Test reading after closing."""
        reader = VideoFileReader(temp_video_file)
        reader.close()

        frame = reader.read_frame()
        assert frame is None

    def test_double_close(self, temp_video_file):
        """Test closing twice doesn't cause error."""
        reader = VideoFileReader(temp_video_file)
        reader.close()
        reader.close()  # Should not raise error


class TestVideoFileReaderRepr:
    """Test string representation."""

    def test_repr_opened(self, temp_video_file):
        """Test repr for opened reader."""
        reader = VideoFileReader(temp_video_file)
        repr_str = repr(reader)

        assert "VideoFileReader" in repr_str
        assert "opened" in repr_str
        assert "fps" in repr_str

        reader.close()

    def test_repr_closed(self, temp_video_file):
        """Test repr for closed reader."""
        reader = VideoFileReader(temp_video_file)
        reader.close()

        repr_str = repr(reader)
        assert "closed" in repr_str


@pytest.mark.parametrize("seek_frame", [0, 10, 20, 30, 40, 50])
def test_seek_to_various_frames(temp_video_file, seek_frame):
    """Test seeking to various frame positions."""
    reader = VideoFileReader(temp_video_file)

    success = reader.seek(seek_frame)
    assert success

    frame = reader.read_frame()
    assert frame is not None
    assert frame.frame_number == seek_frame

    reader.close()


def test_read_write_cycle(tmp_path):
    """Test reading frames from a video we just created."""
    video_path = tmp_path / "test_video.mp4"

    # Create video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (320, 240))

    test_frames = []
    for i in range(10):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:, :, 0] = i * 25  # Increasing blue channel
        test_frames.append(frame)
        writer.write(frame)

    writer.release()

    # Read video
    reader = VideoFileReader(video_path)

    for i in range(10):
        frame_data = reader.read_frame()
        assert frame_data is not None
        assert frame_data.frame_number == i

    reader.close()
