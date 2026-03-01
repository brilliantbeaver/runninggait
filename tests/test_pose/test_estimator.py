"""
Tests for MediaPipePoseEstimator.

This module tests the MediaPipe pose estimation functionality including
initialization, estimation, and batch processing.
"""

import pytest
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from asdrp.pose.estimator import MediaPipePoseEstimator
from asdrp.pose.base import PoseLandmarks


class TestMediaPipePoseEstimatorInit:
    """Test initialization of MediaPipePoseEstimator."""

    def test_init_with_nonexistent_model(self, tmp_path):
        """Test that initialization fails with nonexistent model file."""
        model_path = tmp_path / "nonexistent_model.task"

        with pytest.raises(FileNotFoundError):
            MediaPipePoseEstimator(model_path)

    def test_init_with_invalid_confidence_low(self, mock_mediapipe_model):
        """Test initialization with confidence < 0."""
        with pytest.raises(ValueError, match="min_detection_confidence"):
            MediaPipePoseEstimator(
                mock_mediapipe_model,
                min_detection_confidence=-0.1
            )

    def test_init_with_invalid_confidence_high(self, mock_mediapipe_model):
        """Test initialization with confidence > 1."""
        with pytest.raises(ValueError, match="min_detection_confidence"):
            MediaPipePoseEstimator(
                mock_mediapipe_model,
                min_detection_confidence=1.5
            )

    def test_init_with_invalid_tracking_confidence(self, mock_mediapipe_model):
        """Test initialization with invalid tracking confidence."""
        with pytest.raises(ValueError, match="min_tracking_confidence"):
            MediaPipePoseEstimator(
                mock_mediapipe_model,
                min_tracking_confidence=-0.5
            )

    def test_init_with_invalid_running_mode(self, mock_mediapipe_model):
        """Test initialization with invalid running mode."""
        with pytest.raises(ValueError, match="running_mode"):
            MediaPipePoseEstimator(
                mock_mediapipe_model,
                running_mode="INVALID"
            )

    @patch('asdrp.pose.estimator.vision.PoseLandmarker')
    def test_init_success(self, mock_landmarker, mock_mediapipe_model):
        """Test successful initialization."""
        mock_landmarker.create_from_options.return_value = MagicMock()

        estimator = MediaPipePoseEstimator(
            mock_mediapipe_model,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
            running_mode="IMAGE"
        )

        assert estimator.min_detection_confidence == 0.6
        assert estimator.min_tracking_confidence == 0.6
        assert estimator.running_mode == "IMAGE"


class TestMediaPipePoseEstimatorEstimate:
    """Test pose estimation on single images."""

    @patch('asdrp.pose.estimator.vision.PoseLandmarker')
    def test_estimate_invalid_image_shape(self, mock_landmarker, mock_mediapipe_model):
        """Test estimation with invalid image shape."""
        mock_landmarker.create_from_options.return_value = MagicMock()
        estimator = MediaPipePoseEstimator(mock_mediapipe_model)

        # 2D image (should be 3D)
        invalid_image = np.zeros((480, 640), dtype=np.uint8)

        with pytest.raises(ValueError, match="shape"):
            estimator.estimate(invalid_image)

    @patch('asdrp.pose.estimator.vision.PoseLandmarker')
    def test_estimate_invalid_image_dtype(self, mock_landmarker, mock_mediapipe_model):
        """Test estimation with invalid image dtype."""
        mock_landmarker.create_from_options.return_value = MagicMock()
        estimator = MediaPipePoseEstimator(mock_mediapipe_model)

        # Float image (should be uint8)
        invalid_image = np.zeros((480, 640, 3), dtype=np.float32)

        with pytest.raises(ValueError, match="uint8"):
            estimator.estimate(invalid_image)

    @patch('asdrp.pose.estimator.vision.PoseLandmarker')
    @patch('asdrp.pose.estimator.mp.Image')
    def test_estimate_no_pose_detected(self, mock_mp_image, mock_landmarker, mock_mediapipe_model):
        """Test estimation when no pose is detected."""
        # Setup mock
        mock_landmarker_instance = MagicMock()
        mock_landmarker.create_from_options.return_value = mock_landmarker_instance

        # Mock detection result with no poses
        mock_result = MagicMock()
        mock_result.pose_landmarks = []
        mock_landmarker_instance.detect.return_value = mock_result

        estimator = MediaPipePoseEstimator(mock_mediapipe_model)

        image = np.zeros((480, 640, 3), dtype=np.uint8)
        result = estimator.estimate(image)

        assert result is None

    @patch('asdrp.pose.estimator.vision.PoseLandmarker')
    @patch('asdrp.pose.estimator.mp.Image')
    def test_estimate_success(self, mock_mp_image, mock_landmarker, mock_mediapipe_model):
        """Test successful pose estimation."""
        # Setup mock
        mock_landmarker_instance = MagicMock()
        mock_landmarker.create_from_options.return_value = mock_landmarker_instance

        # Create mock landmarks
        mock_landmark = MagicMock()
        mock_landmark.x = 0.5
        mock_landmark.y = 0.5
        mock_landmark.z = 0.0
        mock_landmark.visibility = 0.9

        mock_result = MagicMock()
        mock_result.pose_landmarks = [[mock_landmark] * 33]
        mock_result.pose_world_landmarks = [[mock_landmark] * 33]
        mock_landmarker_instance.detect.return_value = mock_result

        estimator = MediaPipePoseEstimator(mock_mediapipe_model)

        image = np.zeros((480, 640, 3), dtype=np.uint8)
        result = estimator.estimate(image, timestamp=100.0, frame_number=3)

        assert result is not None
        assert isinstance(result, PoseLandmarks)
        assert result.num_landmarks == 33
        assert result.timestamp == 100.0
        assert result.frame_number == 3


class TestMediaPipePoseEstimatorBatch:
    """Test batch pose estimation."""

    @patch('asdrp.pose.estimator.vision.PoseLandmarker')
    def test_estimate_batch_empty_list(self, mock_landmarker, mock_mediapipe_model):
        """Test batch estimation with empty list."""
        mock_landmarker.create_from_options.return_value = MagicMock()
        estimator = MediaPipePoseEstimator(mock_mediapipe_model)

        result = estimator.estimate_batch([])
        assert result == []

    @patch('asdrp.pose.estimator.vision.PoseLandmarker')
    def test_estimate_batch_mismatched_timestamps(self, mock_landmarker, mock_mediapipe_model):
        """Test batch estimation with mismatched timestamp count."""
        mock_landmarker.create_from_options.return_value = MagicMock()
        estimator = MediaPipePoseEstimator(mock_mediapipe_model)

        images = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(3)]
        timestamps = [0.0, 1.0]  # Wrong count

        with pytest.raises(ValueError, match="timestamps"):
            estimator.estimate_batch(images, timestamps=timestamps)

    @patch('asdrp.pose.estimator.vision.PoseLandmarker')
    def test_estimate_batch_mismatched_frame_numbers(self, mock_landmarker, mock_mediapipe_model):
        """Test batch estimation with mismatched frame number count."""
        mock_landmarker.create_from_options.return_value = MagicMock()
        estimator = MediaPipePoseEstimator(mock_mediapipe_model)

        images = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(3)]
        frame_numbers = [0, 1]  # Wrong count

        with pytest.raises(ValueError, match="frame_numbers"):
            estimator.estimate_batch(images, frame_numbers=frame_numbers)

    @patch('asdrp.pose.estimator.vision.PoseLandmarker')
    @patch('asdrp.pose.estimator.mp.Image')
    def test_estimate_batch_success(self, mock_mp_image, mock_landmarker, mock_mediapipe_model):
        """Test successful batch estimation."""
        # Setup mock
        mock_landmarker_instance = MagicMock()
        mock_landmarker.create_from_options.return_value = mock_landmarker_instance

        # Create mock landmarks
        mock_landmark = MagicMock()
        mock_landmark.x = 0.5
        mock_landmark.y = 0.5
        mock_landmark.z = 0.0
        mock_landmark.visibility = 0.9

        mock_result = MagicMock()
        mock_result.pose_landmarks = [[mock_landmark] * 33]
        mock_result.pose_world_landmarks = [[mock_landmark] * 33]
        mock_landmarker_instance.detect.return_value = mock_result

        estimator = MediaPipePoseEstimator(mock_mediapipe_model)

        images = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(5)]
        results = estimator.estimate_batch(images)

        assert len(results) == 5
        assert all(isinstance(r, PoseLandmarks) for r in results)


class TestMediaPipePoseEstimatorVideoMode:
    """Test video mode estimation."""

    @patch('asdrp.pose.estimator.vision.PoseLandmarker')
    @patch('asdrp.pose.estimator.mp.Image')
    def test_estimate_video_mode(self, mock_mp_image, mock_landmarker, mock_mediapipe_model):
        """Test estimation in VIDEO mode."""
        mock_landmarker_instance = MagicMock()
        mock_landmarker.create_from_options.return_value = mock_landmarker_instance

        # Create mock landmarks
        mock_landmark = MagicMock()
        mock_landmark.x = 0.5
        mock_landmark.y = 0.5
        mock_landmark.z = 0.0
        mock_landmark.visibility = 0.9

        mock_result = MagicMock()
        mock_result.pose_landmarks = [[mock_landmark] * 33]
        mock_result.pose_world_landmarks = [[mock_landmark] * 33]
        mock_landmarker_instance.detect_for_video.return_value = mock_result

        estimator = MediaPipePoseEstimator(mock_mediapipe_model, running_mode="VIDEO")

        image = np.zeros((480, 640, 3), dtype=np.uint8)
        result = estimator.estimate(image, timestamp=1000.0)

        # Verify detect_for_video was called instead of detect
        mock_landmarker_instance.detect_for_video.assert_called_once()
        assert result is not None


class TestMediaPipePoseEstimatorCleanup:
    """Test resource cleanup."""

    @patch('asdrp.pose.estimator.vision.PoseLandmarker')
    def test_close(self, mock_landmarker, mock_mediapipe_model):
        """Test closing the estimator."""
        mock_landmarker_instance = MagicMock()
        mock_landmarker.create_from_options.return_value = mock_landmarker_instance

        estimator = MediaPipePoseEstimator(mock_mediapipe_model)
        estimator.close()

        mock_landmarker_instance.close.assert_called_once()

    @patch('asdrp.pose.estimator.vision.PoseLandmarker')
    def test_context_manager(self, mock_landmarker, mock_mediapipe_model):
        """Test using estimator as context manager."""
        mock_landmarker_instance = MagicMock()
        mock_landmarker.create_from_options.return_value = mock_landmarker_instance

        with MediaPipePoseEstimator(mock_mediapipe_model) as estimator:
            assert estimator is not None

        mock_landmarker_instance.close.assert_called_once()


@pytest.mark.parametrize("confidence", [0.0, 0.3, 0.5, 0.7, 1.0])
def test_valid_confidence_values(mock_mediapipe_model, confidence):
    """Test valid confidence value range."""
    with patch('asdrp.pose.estimator.vision.PoseLandmarker'):
        estimator = MediaPipePoseEstimator(
            mock_mediapipe_model,
            min_detection_confidence=confidence,
            min_tracking_confidence=confidence
        )
        assert estimator.min_detection_confidence == confidence
        assert estimator.min_tracking_confidence == confidence
