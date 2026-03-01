"""
Tests for LandmarkProcessor.

This module tests landmark processing utilities including angle calculations,
distance measurements, and normalization.
"""

import pytest
import numpy as np
from asdrp.pose.landmarker import LandmarkProcessor
from asdrp.pose.base import PoseLandmarks, PoseLandmarkIndex


@pytest.fixture
def standing_landmarks():
    """Create landmarks for a person in standing position."""
    landmarks = np.array([
        [0.5, 0.1, 0.0],  # 0: nose
        *[[0.5, 0.1, 0.0]] * 10,  # 1-10: face landmarks
        [0.4, 0.3, 0.0],  # 11: left shoulder
        [0.6, 0.3, 0.0],  # 12: right shoulder
        *[[0.5, 0.4, 0.0]] * 10,  # 13-22: arms
        [0.4, 0.5, 0.0],  # 23: left hip
        [0.6, 0.5, 0.0],  # 24: right hip
        [0.4, 0.7, 0.0],  # 25: left knee
        [0.6, 0.7, 0.0],  # 26: right knee
        [0.4, 0.9, 0.0],  # 27: left ankle
        [0.6, 0.9, 0.0],  # 28: right ankle
        *[[0.5, 0.95, 0.0]] * 4,  # 29-32: feet
    ], dtype=np.float32)

    visibility = np.ones(33, dtype=np.float32)
    world_landmarks = landmarks.copy() * 2.0  # Scale for world coords

    return PoseLandmarks(
        landmarks=landmarks,
        visibility=visibility,
        world_landmarks=world_landmarks,
        timestamp=0.0,
        frame_number=0
    )


class TestGetJointAngle:
    """Test joint angle calculations."""

    def test_straight_leg_angle(self, standing_landmarks):
        """Test angle calculation for straight leg (should be ~180 degrees)."""
        angle = LandmarkProcessor.get_joint_angle(
            standing_landmarks,
            PoseLandmarkIndex.LEFT_HIP,
            PoseLandmarkIndex.LEFT_KNEE,
            PoseLandmarkIndex.LEFT_ANKLE
        )

        # Straight leg should be close to 180 degrees
        assert 170 <= angle <= 180

    def test_right_angle(self):
        """Test 90-degree angle calculation."""
        # Create landmarks forming a right angle
        landmarks = np.zeros((33, 3), dtype=np.float32)
        landmarks[23] = [0.0, 0.0, 0.0]  # Left hip
        landmarks[25] = [0.0, 1.0, 0.0]  # Left knee (vertex)
        landmarks[27] = [1.0, 1.0, 0.0]  # Left ankle

        visibility = np.ones(33, dtype=np.float32)
        world_landmarks = landmarks.copy()

        lm = PoseLandmarks(
            landmarks=landmarks,
            visibility=visibility,
            world_landmarks=world_landmarks,
            timestamp=0.0,
            frame_number=0
        )

        angle = LandmarkProcessor.get_joint_angle(
            lm,
            PoseLandmarkIndex.LEFT_HIP,
            PoseLandmarkIndex.LEFT_KNEE,
            PoseLandmarkIndex.LEFT_ANKLE
        )

        # Should be approximately 90 degrees
        assert 88 <= angle <= 92

    def test_use_world_coordinates(self, standing_landmarks):
        """Test angle calculation using world coordinates."""
        angle = LandmarkProcessor.get_joint_angle(
            standing_landmarks,
            PoseLandmarkIndex.LEFT_HIP,
            PoseLandmarkIndex.LEFT_KNEE,
            PoseLandmarkIndex.LEFT_ANKLE,
            use_world_coordinates=True
        )

        # Should still calculate angle correctly
        assert 0 <= angle <= 180

    def test_invalid_landmark_index(self, standing_landmarks):
        """Test with invalid landmark index."""
        with pytest.raises(IndexError):
            LandmarkProcessor.get_joint_angle(
                standing_landmarks,
                100,  # Invalid index
                PoseLandmarkIndex.LEFT_KNEE,
                PoseLandmarkIndex.LEFT_ANKLE
            )


class TestGetDistance:
    """Test distance calculations."""

    def test_hip_width(self, standing_landmarks):
        """Test calculating hip width."""
        distance = LandmarkProcessor.get_distance(
            standing_landmarks,
            PoseLandmarkIndex.LEFT_HIP,
            PoseLandmarkIndex.RIGHT_HIP
        )

        # Hips are at x=0.4 and x=0.6, so distance should be ~0.2
        assert 0.15 <= distance <= 0.25

    def test_leg_length(self, standing_landmarks):
        """Test calculating leg length."""
        distance = LandmarkProcessor.get_distance(
            standing_landmarks,
            PoseLandmarkIndex.LEFT_HIP,
            PoseLandmarkIndex.LEFT_ANKLE
        )

        # Hip at y=0.5, ankle at y=0.9, so distance should be ~0.4
        assert 0.35 <= distance <= 0.45

    def test_world_coordinates_distance(self, standing_landmarks):
        """Test distance in world coordinates."""
        distance = LandmarkProcessor.get_distance(
            standing_landmarks,
            PoseLandmarkIndex.LEFT_HIP,
            PoseLandmarkIndex.RIGHT_HIP,
            use_world_coordinates=True
        )

        # World coords are scaled by 2, so distance should be ~0.4
        assert 0.3 <= distance <= 0.5

    def test_zero_distance(self):
        """Test distance between same point."""
        landmarks = np.ones((33, 3), dtype=np.float32) * 0.5
        visibility = np.ones(33, dtype=np.float32)

        lm = PoseLandmarks(
            landmarks=landmarks,
            visibility=visibility,
            world_landmarks=landmarks.copy(),
            timestamp=0.0,
            frame_number=0
        )

        distance = LandmarkProcessor.get_distance(
            lm,
            PoseLandmarkIndex.LEFT_HIP,
            PoseLandmarkIndex.LEFT_HIP
        )

        assert distance == pytest.approx(0.0, abs=1e-6)


class TestNormalizeToReference:
    """Test landmark normalization."""

    def test_normalize_to_hip_width(self, standing_landmarks):
        """Test normalization using hip width as reference."""
        normalized = LandmarkProcessor.normalize_to_reference(
            standing_landmarks,
            PoseLandmarkIndex.LEFT_HIP,
            PoseLandmarkIndex.RIGHT_HIP
        )

        # Check that hip width is now 1.0 in world coordinates
        distance = LandmarkProcessor.get_distance(
            normalized,
            PoseLandmarkIndex.LEFT_HIP,
            PoseLandmarkIndex.RIGHT_HIP,
            use_world_coordinates=True
        )

        assert distance == pytest.approx(1.0, rel=1e-2)

    def test_normalize_preserves_image_coords(self, standing_landmarks):
        """Test that normalization doesn't affect image coordinates."""
        normalized = LandmarkProcessor.normalize_to_reference(
            standing_landmarks,
            PoseLandmarkIndex.LEFT_HIP,
            PoseLandmarkIndex.RIGHT_HIP
        )

        # Image coordinates should be unchanged
        np.testing.assert_array_equal(
            normalized.landmarks,
            standing_landmarks.landmarks
        )

    def test_normalize_zero_reference_distance(self):
        """Test normalization with zero reference distance."""
        # Create landmarks where reference points are the same
        landmarks = np.ones((33, 3), dtype=np.float32) * 0.5
        visibility = np.ones(33, dtype=np.float32)

        lm = PoseLandmarks(
            landmarks=landmarks,
            visibility=visibility,
            world_landmarks=landmarks.copy(),
            timestamp=0.0,
            frame_number=0
        )

        with pytest.raises(ValueError, match="Reference distance too small"):
            LandmarkProcessor.normalize_to_reference(
                lm,
                PoseLandmarkIndex.LEFT_HIP,
                PoseLandmarkIndex.RIGHT_HIP
            )


class TestGetMidpoint:
    """Test midpoint calculations."""

    def test_hip_center(self, standing_landmarks):
        """Test calculating hip center."""
        midpoint = LandmarkProcessor.get_midpoint(
            standing_landmarks,
            PoseLandmarkIndex.LEFT_HIP,
            PoseLandmarkIndex.RIGHT_HIP
        )

        # Left hip at x=0.4, right hip at x=0.6, center should be 0.5
        assert midpoint[0] == pytest.approx(0.5, abs=0.01)
        assert midpoint[1] == pytest.approx(0.5, abs=0.01)

    def test_shoulder_center(self, standing_landmarks):
        """Test calculating shoulder center."""
        midpoint = LandmarkProcessor.get_midpoint(
            standing_landmarks,
            PoseLandmarkIndex.LEFT_SHOULDER,
            PoseLandmarkIndex.RIGHT_SHOULDER
        )

        assert midpoint[0] == pytest.approx(0.5, abs=0.01)
        assert midpoint[1] == pytest.approx(0.3, abs=0.01)

    def test_world_coordinates_midpoint(self, standing_landmarks):
        """Test midpoint in world coordinates."""
        midpoint = LandmarkProcessor.get_midpoint(
            standing_landmarks,
            PoseLandmarkIndex.LEFT_HIP,
            PoseLandmarkIndex.RIGHT_HIP,
            use_world_coordinates=True
        )

        # World coords are scaled by 2
        assert midpoint[0] == pytest.approx(1.0, abs=0.01)


class TestCalculateVelocity:
    """Test velocity calculations."""

    def test_calculate_velocity_moving_landmark(self):
        """Test velocity calculation for moving landmark."""
        # Create two frames with moving ankle
        landmarks1 = np.zeros((33, 3), dtype=np.float32)
        landmarks1[27] = [0.4, 0.9, 0.0]  # Left ankle at t=0

        landmarks2 = np.zeros((33, 3), dtype=np.float32)
        landmarks2[27] = [0.5, 0.9, 0.0]  # Left ankle at t=1000ms

        lm1 = PoseLandmarks(
            landmarks=landmarks1,
            visibility=np.ones(33, dtype=np.float32),
            world_landmarks=landmarks1.copy(),
            timestamp=0.0,
            frame_number=0
        )

        lm2 = PoseLandmarks(
            landmarks=landmarks2,
            visibility=np.ones(33, dtype=np.float32),
            world_landmarks=landmarks2.copy(),
            timestamp=1000.0,
            frame_number=30
        )

        velocity = LandmarkProcessor.calculate_velocity(
            lm1, lm2,
            PoseLandmarkIndex.LEFT_ANKLE,
            use_world_coordinates=True
        )

        # Moved 0.1 units in 1 second, so velocity should be 0.1 units/s
        assert velocity[0] == pytest.approx(0.1, abs=0.01)
        assert velocity[1] == pytest.approx(0.0, abs=0.01)

    def test_calculate_velocity_stationary(self):
        """Test velocity for stationary landmark."""
        landmarks = np.ones((33, 3), dtype=np.float32) * 0.5

        lm1 = PoseLandmarks(
            landmarks=landmarks.copy(),
            visibility=np.ones(33, dtype=np.float32),
            world_landmarks=landmarks.copy(),
            timestamp=0.0,
            frame_number=0
        )

        lm2 = PoseLandmarks(
            landmarks=landmarks.copy(),
            visibility=np.ones(33, dtype=np.float32),
            world_landmarks=landmarks.copy(),
            timestamp=1000.0,
            frame_number=30
        )

        velocity = LandmarkProcessor.calculate_velocity(
            lm1, lm2,
            PoseLandmarkIndex.LEFT_ANKLE,
            use_world_coordinates=True
        )

        # No movement, velocity should be zero
        assert all(abs(v) < 0.01 for v in velocity)

    def test_calculate_velocity_invalid_timestamps(self):
        """Test velocity calculation with invalid timestamps."""
        landmarks = np.ones((33, 3), dtype=np.float32) * 0.5

        lm1 = PoseLandmarks(
            landmarks=landmarks.copy(),
            visibility=np.ones(33, dtype=np.float32),
            world_landmarks=landmarks.copy(),
            timestamp=1000.0,
            frame_number=30
        )

        lm2 = PoseLandmarks(
            landmarks=landmarks.copy(),
            visibility=np.ones(33, dtype=np.float32),
            world_landmarks=landmarks.copy(),
            timestamp=1000.0,  # Same timestamp
            frame_number=30
        )

        with pytest.raises(ValueError, match="Invalid time difference"):
            LandmarkProcessor.calculate_velocity(
                lm1, lm2,
                PoseLandmarkIndex.LEFT_ANKLE
            )


class TestCheckVisibility:
    """Test visibility checking."""

    def test_all_visible(self, standing_landmarks):
        """Test checking visibility of all visible landmarks."""
        result = LandmarkProcessor.check_visibility(
            standing_landmarks,
            [PoseLandmarkIndex.LEFT_HIP, PoseLandmarkIndex.LEFT_KNEE, PoseLandmarkIndex.LEFT_ANKLE],
            threshold=0.5
        )

        assert result is True

    def test_some_invisible(self):
        """Test with some landmarks below threshold."""
        landmarks = np.ones((33, 3), dtype=np.float32) * 0.5
        visibility = np.ones(33, dtype=np.float32)
        visibility[27] = 0.2  # Left ankle not visible

        lm = PoseLandmarks(
            landmarks=landmarks,
            visibility=visibility,
            world_landmarks=landmarks.copy(),
            timestamp=0.0,
            frame_number=0
        )

        result = LandmarkProcessor.check_visibility(
            lm,
            [PoseLandmarkIndex.LEFT_HIP, PoseLandmarkIndex.LEFT_KNEE, PoseLandmarkIndex.LEFT_ANKLE],
            threshold=0.5
        )

        assert result is False

    def test_invalid_threshold(self, standing_landmarks):
        """Test with invalid threshold value."""
        with pytest.raises(ValueError, match="Threshold"):
            LandmarkProcessor.check_visibility(
                standing_landmarks,
                [PoseLandmarkIndex.LEFT_HIP],
                threshold=1.5
            )

        with pytest.raises(ValueError, match="Threshold"):
            LandmarkProcessor.check_visibility(
                standing_landmarks,
                [PoseLandmarkIndex.LEFT_HIP],
                threshold=-0.1
            )


@pytest.mark.parametrize("joint_indices", [
    (PoseLandmarkIndex.LEFT_HIP, PoseLandmarkIndex.LEFT_KNEE, PoseLandmarkIndex.LEFT_ANKLE),
    (PoseLandmarkIndex.RIGHT_HIP, PoseLandmarkIndex.RIGHT_KNEE, PoseLandmarkIndex.RIGHT_ANKLE),
    (PoseLandmarkIndex.LEFT_SHOULDER, PoseLandmarkIndex.LEFT_ELBOW, PoseLandmarkIndex.LEFT_WRIST),
])
def test_multiple_joint_angles(standing_landmarks, joint_indices):
    """Test angle calculation for multiple joints."""
    angle = LandmarkProcessor.get_joint_angle(
        standing_landmarks,
        joint_indices[0],
        joint_indices[1],
        joint_indices[2]
    )

    # All angles should be valid (0-180 degrees)
    assert 0 <= angle <= 180
