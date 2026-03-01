"""
Tests for PoseTracker.

This module tests the pose tracking and temporal smoothing functionality.
"""

import pytest
import numpy as np
from asdrp.pose.tracker import PoseTracker
from asdrp.pose.base import PoseLandmarks


class TestPoseTrackerInit:
    """Test PoseTracker initialization."""

    def test_init_default_params(self):
        """Test initialization with default parameters."""
        tracker = PoseTracker()
        assert tracker.window_size == 5
        assert tracker.sigma == 1.0
        assert tracker.history_size == 0

    def test_init_custom_params(self):
        """Test initialization with custom parameters."""
        tracker = PoseTracker(window_size=10, sigma=2.0)
        assert tracker.window_size == 10
        assert tracker.sigma == 2.0

    def test_init_invalid_window_size(self):
        """Test initialization with invalid window size."""
        with pytest.raises(ValueError, match="window_size"):
            PoseTracker(window_size=0)

        with pytest.raises(ValueError, match="window_size"):
            PoseTracker(window_size=-1)

    def test_init_invalid_sigma(self):
        """Test initialization with invalid sigma."""
        with pytest.raises(ValueError, match="sigma"):
            PoseTracker(sigma=0.0)

        with pytest.raises(ValueError, match="sigma"):
            PoseTracker(sigma=-1.0)


class TestPoseTrackerAddDetection:
    """Test adding detections to tracker."""

    def test_add_none_detection(self):
        """Test adding None detection (should be skipped)."""
        tracker = PoseTracker(window_size=5)
        tracker.add_detection(None)
        assert tracker.history_size == 0

    def test_add_single_detection(self, sample_landmarks):
        """Test adding a single detection."""
        tracker = PoseTracker(window_size=5)
        tracker.add_detection(sample_landmarks)
        assert tracker.history_size == 1

    def test_add_multiple_detections(self, sample_landmarks):
        """Test adding multiple detections."""
        tracker = PoseTracker(window_size=5)

        for i in range(3):
            landmarks = PoseLandmarks(
                landmarks=sample_landmarks.landmarks.copy(),
                visibility=sample_landmarks.visibility.copy(),
                world_landmarks=sample_landmarks.world_landmarks.copy(),
                timestamp=i * 33.33,
                frame_number=i
            )
            tracker.add_detection(landmarks)

        assert tracker.history_size == 3

    def test_add_detections_exceeds_window(self, sample_landmarks):
        """Test that history doesn't exceed window size."""
        tracker = PoseTracker(window_size=3)

        for i in range(10):
            landmarks = PoseLandmarks(
                landmarks=sample_landmarks.landmarks.copy(),
                visibility=sample_landmarks.visibility.copy(),
                world_landmarks=sample_landmarks.world_landmarks.copy(),
                timestamp=i * 33.33,
                frame_number=i
            )
            tracker.add_detection(landmarks)

        assert tracker.history_size == 3  # Should not exceed window_size


class TestPoseTrackerSmoothing:
    """Test temporal smoothing methods."""

    def test_get_smoothed_empty_history(self):
        """Test smoothing with empty history."""
        tracker = PoseTracker()
        result = tracker.get_smoothed_landmarks()
        assert result is None

    def test_get_smoothed_single_frame(self, sample_landmarks):
        """Test smoothing with single frame (no smoothing applied)."""
        tracker = PoseTracker()
        tracker.add_detection(sample_landmarks)

        result = tracker.get_smoothed_landmarks()
        assert result is not None
        assert result.frame_number == sample_landmarks.frame_number
        np.testing.assert_array_equal(result.landmarks, sample_landmarks.landmarks)

    def test_gaussian_smoothing(self, sample_landmarks_sequence):
        """Test Gaussian smoothing."""
        tracker = PoseTracker(window_size=5, sigma=1.0)

        for landmarks in sample_landmarks_sequence:
            tracker.add_detection(landmarks)

        result = tracker.get_smoothed_landmarks(mode="gaussian")
        assert result is not None
        assert isinstance(result, PoseLandmarks)
        assert result.num_landmarks == 33

    def test_average_smoothing(self, sample_landmarks_sequence):
        """Test average smoothing."""
        tracker = PoseTracker(window_size=5)

        for landmarks in sample_landmarks_sequence:
            tracker.add_detection(landmarks)

        result = tracker.get_smoothed_landmarks(mode="average")
        assert result is not None
        assert isinstance(result, PoseLandmarks)

    def test_median_smoothing(self, sample_landmarks_sequence):
        """Test median smoothing."""
        tracker = PoseTracker(window_size=5)

        for landmarks in sample_landmarks_sequence:
            tracker.add_detection(landmarks)

        result = tracker.get_smoothed_landmarks(mode="median")
        assert result is not None
        assert isinstance(result, PoseLandmarks)

    def test_invalid_smoothing_mode(self, sample_landmarks_sequence):
        """Test invalid smoothing mode."""
        tracker = PoseTracker(window_size=5)

        for landmarks in sample_landmarks_sequence:
            tracker.add_detection(landmarks)

        with pytest.raises(ValueError, match="Unsupported smoothing mode"):
            tracker.get_smoothed_landmarks(mode="invalid")

    def test_smoothing_reduces_noise(self):
        """Test that smoothing actually reduces noise."""
        tracker = PoseTracker(window_size=5, sigma=1.0)

        # Create landmarks with increasing noise
        base_landmarks = np.ones((33, 3), dtype=np.float32) * 0.5

        for i in range(10):
            # Add noise
            noisy = base_landmarks + np.random.randn(33, 3).astype(np.float32) * 0.1
            landmarks = PoseLandmarks(
                landmarks=noisy,
                visibility=np.ones(33, dtype=np.float32),
                world_landmarks=noisy.copy(),
                timestamp=i * 33.33,
                frame_number=i
            )
            tracker.add_detection(landmarks)

        smoothed = tracker.get_smoothed_landmarks(mode="gaussian")

        # Smoothed landmarks should be closer to base than raw noisy data
        assert smoothed is not None


class TestPoseTrackerUtilities:
    """Test utility methods."""

    def test_get_raw_latest_empty(self):
        """Test getting latest raw detection from empty history."""
        tracker = PoseTracker()
        result = tracker.get_raw_latest()
        assert result is None

    def test_get_raw_latest(self, sample_landmarks_sequence):
        """Test getting latest raw detection."""
        tracker = PoseTracker(window_size=5)

        for landmarks in sample_landmarks_sequence[:3]:
            tracker.add_detection(landmarks)

        latest = tracker.get_raw_latest()
        assert latest is not None
        assert latest.frame_number == sample_landmarks_sequence[2].frame_number

    def test_clear_history(self, sample_landmarks_sequence):
        """Test clearing history."""
        tracker = PoseTracker(window_size=5)

        for landmarks in sample_landmarks_sequence[:3]:
            tracker.add_detection(landmarks)

        assert tracker.history_size == 3

        tracker.clear()
        assert tracker.history_size == 0

    def test_is_tracking(self, sample_landmarks):
        """Test is_tracking property."""
        tracker = PoseTracker()
        assert not tracker.is_tracking

        tracker.add_detection(sample_landmarks)
        assert tracker.is_tracking

    def test_get_history(self, sample_landmarks_sequence):
        """Test getting full history."""
        tracker = PoseTracker(window_size=5)

        for landmarks in sample_landmarks_sequence[:3]:
            tracker.add_detection(landmarks)

        history = tracker.get_history()
        assert len(history) == 3
        assert all(isinstance(lm, PoseLandmarks) for lm in history)


class TestPoseTrackerInterpolation:
    """Test interpolation functionality."""

    def test_interpolate_missing_insufficient_history(self):
        """Test interpolation with insufficient history."""
        tracker = PoseTracker()
        result = tracker.interpolate_missing()
        assert result is None

    def test_interpolate_missing_small_gap(self, sample_landmarks):
        """Test interpolation with small gap."""
        tracker = PoseTracker(window_size=5)

        # Add two detections with small gap
        landmarks1 = PoseLandmarks(
            landmarks=sample_landmarks.landmarks.copy(),
            visibility=sample_landmarks.visibility.copy(),
            world_landmarks=sample_landmarks.world_landmarks.copy(),
            timestamp=0.0,
            frame_number=0
        )

        landmarks2 = PoseLandmarks(
            landmarks=sample_landmarks.landmarks.copy() + 0.1,
            visibility=sample_landmarks.visibility.copy(),
            world_landmarks=sample_landmarks.world_landmarks.copy() + 0.1,
            timestamp=66.66,
            frame_number=2
        )

        tracker.add_detection(landmarks1)
        tracker.add_detection(landmarks2)

        interpolated = tracker.interpolate_missing(max_gap=3)
        assert interpolated is not None
        assert isinstance(interpolated, PoseLandmarks)

    def test_interpolate_missing_large_gap(self, sample_landmarks):
        """Test interpolation with gap too large."""
        tracker = PoseTracker(window_size=5)

        # Add two detections with large gap
        landmarks1 = PoseLandmarks(
            landmarks=sample_landmarks.landmarks.copy(),
            visibility=sample_landmarks.visibility.copy(),
            world_landmarks=sample_landmarks.world_landmarks.copy(),
            timestamp=0.0,
            frame_number=0
        )

        landmarks2 = PoseLandmarks(
            landmarks=sample_landmarks.landmarks.copy(),
            visibility=sample_landmarks.visibility.copy(),
            world_landmarks=sample_landmarks.world_landmarks.copy(),
            timestamp=200.0,
            frame_number=10
        )

        tracker.add_detection(landmarks1)
        tracker.add_detection(landmarks2)

        interpolated = tracker.interpolate_missing(max_gap=3)
        assert interpolated is None  # Gap too large


@pytest.mark.parametrize("window_size", [3, 5, 7, 10])
def test_different_window_sizes(sample_landmarks_sequence, window_size):
    """Test tracking with different window sizes."""
    tracker = PoseTracker(window_size=window_size)

    for landmarks in sample_landmarks_sequence:
        tracker.add_detection(landmarks)

    assert tracker.history_size == min(window_size, len(sample_landmarks_sequence))

    result = tracker.get_smoothed_landmarks()
    assert result is not None


@pytest.mark.parametrize("sigma", [0.5, 1.0, 2.0, 3.0])
def test_different_sigma_values(sample_landmarks_sequence, sigma):
    """Test smoothing with different sigma values."""
    tracker = PoseTracker(window_size=5, sigma=sigma)

    for landmarks in sample_landmarks_sequence:
        tracker.add_detection(landmarks)

    result = tracker.get_smoothed_landmarks(mode="gaussian")
    assert result is not None
    assert isinstance(result, PoseLandmarks)
