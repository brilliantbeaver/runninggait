"""
Pytest fixtures for running gait analysis tests.

This module provides shared fixtures for testing all components of the
gait analysis system, including mock objects, sample data, and utilities.
"""

import numpy as np
import pytest
from pathlib import Path
from unittest.mock import Mock, MagicMock
import cv2
import tempfile


@pytest.fixture
def sample_frame():
    """Provide a sample video frame (640x480 BGR image)."""
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    return frame


@pytest.fixture
def sample_rgb_frame():
    """Provide a sample RGB frame for pose estimation."""
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    return frame


@pytest.fixture
def sample_landmarks():
    """Provide sample pose landmarks (33 MediaPipe landmarks)."""
    from asdrp.pose.base import PoseLandmarks

    # Create 33 landmarks with normalized coordinates
    num_landmarks = 33
    landmarks = np.random.rand(num_landmarks, 3).astype(np.float32)
    visibility = np.random.uniform(0.5, 1.0, num_landmarks).astype(np.float32)
    world_landmarks = np.random.randn(num_landmarks, 3).astype(np.float32)

    return PoseLandmarks(
        landmarks=landmarks,
        visibility=visibility,
        world_landmarks=world_landmarks,
        timestamp=0.0,
        frame_number=0
    )


@pytest.fixture
def sample_landmarks_sequence(sample_landmarks):
    """Provide a sequence of pose landmarks over multiple frames."""
    from asdrp.pose.base import PoseLandmarks

    sequence = []
    for i in range(10):
        landmarks = PoseLandmarks(
            landmarks=sample_landmarks.landmarks.copy() + np.random.randn(33, 3).astype(np.float32) * 0.01,
            visibility=sample_landmarks.visibility.copy(),
            world_landmarks=sample_landmarks.world_landmarks.copy() + np.random.randn(33, 3).astype(np.float32) * 0.01,
            timestamp=i * 33.33,  # ~30 fps
            frame_number=i
        )
        sequence.append(landmarks)

    return sequence


@pytest.fixture
def mock_video_reader():
    """Provide a mock video reader."""
    mock = Mock()
    mock.get_fps.return_value = 30.0
    mock.get_frame_count.return_value = 300
    mock.get_resolution.return_value = (1280, 720)
    mock.get_duration.return_value = 10.0
    mock.is_opened.return_value = True
    mock.current_frame_number = 0

    return mock


@pytest.fixture
def sample_video_path(tmp_path):
    """Create a temporary sample video file for testing."""
    video_path = tmp_path / "sample_video.mp4"

    # Create a simple video file using OpenCV
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(video_path), fourcc, 30.0, (640, 480))

    # Write 30 frames (1 second of video)
    for i in range(30):
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        out.write(frame)

    out.release()

    return video_path


@pytest.fixture
def mock_pose_estimator():
    """Provide a mock pose estimator."""
    from asdrp.pose.base import PoseLandmarks

    mock = Mock()

    # Create sample landmarks to return
    def estimate_side_effect(image, timestamp=0.0, frame_number=0):
        landmarks = np.random.rand(33, 3).astype(np.float32)
        visibility = np.random.uniform(0.5, 1.0, 33).astype(np.float32)
        world_landmarks = np.random.randn(33, 3).astype(np.float32)

        return PoseLandmarks(
            landmarks=landmarks,
            visibility=visibility,
            world_landmarks=world_landmarks,
            timestamp=timestamp,
            frame_number=frame_number
        )

    mock.estimate.side_effect = estimate_side_effect
    mock.estimate_batch.return_value = [estimate_side_effect(None, i * 33.33, i) for i in range(5)]
    mock.close.return_value = None

    return mock


@pytest.fixture
def mock_mediapipe_model(tmp_path):
    """Create a mock MediaPipe model file for testing."""
    model_path = tmp_path / "pose_landmarker.task"
    # Create an empty file to simulate the model
    model_path.write_bytes(b"mock model data")
    return model_path


@pytest.fixture
def sample_gait_events():
    """Provide sample gait events for testing."""
    from asdrp.analysis.metrics import GaitEvent, GaitEventType, Foot

    events = [
        GaitEvent(
            event_type=GaitEventType.HEEL_STRIKE,
            timestamp=0.5,
            frame_number=15,
            foot=Foot.LEFT,
            landmark_data={}
        ),
        GaitEvent(
            event_type=GaitEventType.TOE_OFF,
            timestamp=0.7,
            frame_number=21,
            foot=Foot.LEFT,
            landmark_data={}
        ),
        GaitEvent(
            event_type=GaitEventType.HEEL_STRIKE,
            timestamp=0.9,
            frame_number=27,
            foot=Foot.RIGHT,
            landmark_data={}
        ),
        GaitEvent(
            event_type=GaitEventType.TOE_OFF,
            timestamp=1.1,
            frame_number=33,
            foot=Foot.RIGHT,
            landmark_data={}
        ),
    ]

    return events


@pytest.fixture
def sample_landmarks_dict_sequence():
    """Provide a sequence of landmarks as dictionaries (for analysis modules)."""
    sequence = []

    for i in range(100):
        frame_landmarks = {
            'left_hip': {'x': 0.4 + np.random.randn() * 0.01, 'y': 0.5 + np.random.randn() * 0.01, 'z': 0.0, 'visibility': 0.9},
            'right_hip': {'x': 0.6 + np.random.randn() * 0.01, 'y': 0.5 + np.random.randn() * 0.01, 'z': 0.0, 'visibility': 0.9},
            'left_knee': {'x': 0.4 + np.random.randn() * 0.01, 'y': 0.7 + np.random.randn() * 0.01, 'z': 0.0, 'visibility': 0.9},
            'right_knee': {'x': 0.6 + np.random.randn() * 0.01, 'y': 0.7 + np.random.randn() * 0.01, 'z': 0.0, 'visibility': 0.9},
            'left_ankle': {'x': 0.4 + np.random.randn() * 0.01, 'y': 0.9 + np.sin(i * 0.2) * 0.05, 'z': 0.0, 'visibility': 0.9},
            'right_ankle': {'x': 0.6 + np.random.randn() * 0.01, 'y': 0.9 + np.sin(i * 0.2 + np.pi) * 0.05, 'z': 0.0, 'visibility': 0.9},
            'left_heel': {'x': 0.39 + np.random.randn() * 0.01, 'y': 0.95 + np.sin(i * 0.2) * 0.05, 'z': 0.0, 'visibility': 0.8},
            'right_heel': {'x': 0.61 + np.random.randn() * 0.01, 'y': 0.95 + np.sin(i * 0.2 + np.pi) * 0.05, 'z': 0.0, 'visibility': 0.8},
            'left_foot_index': {'x': 0.41 + np.random.randn() * 0.01, 'y': 0.95 + np.sin(i * 0.2) * 0.05, 'z': 0.0, 'visibility': 0.8},
            'right_foot_index': {'x': 0.59 + np.random.randn() * 0.01, 'y': 0.95 + np.sin(i * 0.2 + np.pi) * 0.05, 'z': 0.0, 'visibility': 0.8},
            'left_shoulder': {'x': 0.4, 'y': 0.3, 'z': 0.0, 'visibility': 0.9},
            'right_shoulder': {'x': 0.6, 'y': 0.3, 'z': 0.0, 'visibility': 0.9},
        }
        sequence.append(frame_landmarks)

    return sequence


@pytest.fixture
def temp_output_dir(tmp_path):
    """Provide a temporary directory for test outputs."""
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    return output_dir


@pytest.fixture
def sample_frame_data():
    """Provide a FrameData object for testing."""
    from asdrp.video.frame import FrameData

    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    return FrameData(
        frame_number=42,
        timestamp=1.4,
        image=frame,
        metadata={'source': 'test'}
    )


@pytest.fixture
def temp_video_file(tmp_path):
    """Create a temporary video file for testing."""
    video_path = tmp_path / "test_video.mp4"

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (640, 480))

    # Write 60 frames
    for i in range(60):
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        # Add a white circle that moves
        center = (320 + int(100 * np.sin(i * 0.1)), 240)
        cv2.circle(frame, center, 50, (255, 255, 255), -1)
        writer.write(frame)

    writer.release()

    return video_path
