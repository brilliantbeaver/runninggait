"""Tests for PoseOverlay visualization."""

import pytest
import numpy as np
import cv2
from asdrp.visualization.overlay import PoseOverlay, LandmarkPoint, POSE_LANDMARKS


class TestLandmarkPoint:
    """Test LandmarkPoint dataclass."""

    def test_create_landmark_point(self):
        point = LandmarkPoint(x=0.5, y=0.7, z=0.1, visibility=0.9)
        assert point.x == 0.5
        assert point.y == 0.7
        assert point.visibility == 0.9

    def test_to_pixel_coords(self):
        point = LandmarkPoint(x=0.5, y=0.5, z=0.0, visibility=1.0)
        pixel_x, pixel_y = point.to_pixel_coords(640, 480)
        assert pixel_x == 320
        assert pixel_y == 240


class TestPoseOverlayInit:
    """Test PoseOverlay initialization."""

    def test_init_default(self):
        overlay = PoseOverlay()
        assert overlay.landmark_radius == 5
        assert overlay.connection_thickness == 2
        assert overlay.visibility_threshold == 0.5

    def test_init_custom_params(self):
        overlay = PoseOverlay(
            landmark_color=(255, 0, 0),
            landmark_radius=8,
            visibility_threshold=0.7
        )
        assert overlay.landmark_color == (255, 0, 0)
        assert overlay.landmark_radius == 8
        assert overlay.visibility_threshold == 0.7


class TestDrawLandmarks:
    """Test landmark drawing."""

    @pytest.fixture
    def test_frame(self):
        return np.zeros((480, 640, 3), dtype=np.uint8)

    @pytest.fixture
    def test_landmarks(self):
        landmarks = []
        for i in range(33):
            landmarks.append(LandmarkPoint(
                x=0.5 + (i * 0.01),
                y=0.5,
                z=0.0,
                visibility=0.9
            ))
        return landmarks

    def test_draw_landmarks(self, test_frame, test_landmarks):
        overlay = PoseOverlay()
        result = overlay.draw_landmarks(test_frame, test_landmarks)

        assert result.shape == test_frame.shape
        assert not np.array_equal(result, test_frame)  # Should be different

    def test_draw_landmarks_with_low_visibility(self, test_frame):
        landmarks = [LandmarkPoint(0.5, 0.5, 0.0, visibility=0.3)]  # Below threshold
        overlay = PoseOverlay(visibility_threshold=0.5)

        result = overlay.draw_landmarks(test_frame, landmarks)
        # Should not draw landmark with low visibility

    def test_draw_landmarks_highlight(self, test_frame, test_landmarks):
        overlay = PoseOverlay()
        result = overlay.draw_landmarks(
            test_frame,
            test_landmarks,
            highlight_indices=[0, 11, 12]
        )

        assert result.shape == test_frame.shape


class TestDrawConnections:
    """Test connection drawing."""

    @pytest.fixture
    def test_frame(self):
        return np.zeros((480, 640, 3), dtype=np.uint8)

    @pytest.fixture
    def test_landmarks(self):
        landmarks = []
        for i in range(33):
            landmarks.append(LandmarkPoint(
                x=np.random.rand(),
                y=np.random.rand(),
                z=0.0,
                visibility=0.9
            ))
        return landmarks

    def test_draw_connections(self, test_frame, test_landmarks):
        overlay = PoseOverlay()
        result = overlay.draw_connections(test_frame, test_landmarks)

        assert result.shape == test_frame.shape
        assert not np.array_equal(result, test_frame)

    def test_draw_custom_connections(self, test_frame, test_landmarks):
        overlay = PoseOverlay()
        custom_connections = [(0, 1), (1, 2), (2, 3)]

        result = overlay.draw_connections(
            test_frame,
            test_landmarks,
            connections=custom_connections
        )

        assert result.shape == test_frame.shape


class TestDrawPose:
    """Test complete pose drawing."""

    @pytest.fixture
    def test_frame(self):
        return np.zeros((480, 640, 3), dtype=np.uint8)

    @pytest.fixture
    def test_landmarks(self):
        landmarks = []
        for i in range(33):
            landmarks.append(LandmarkPoint(
                x=np.random.rand(),
                y=np.random.rand(),
                z=0.0,
                visibility=0.9
            ))
        return landmarks

    def test_draw_pose_complete(self, test_frame, test_landmarks):
        overlay = PoseOverlay()
        result = overlay.draw_pose(test_frame, test_landmarks)

        assert result.shape == test_frame.shape

    def test_draw_pose_landmarks_only(self, test_frame, test_landmarks):
        overlay = PoseOverlay()
        result = overlay.draw_pose(
            test_frame,
            test_landmarks,
            draw_landmarks=True,
            draw_connections=False
        )

        assert result.shape == test_frame.shape

    def test_draw_pose_connections_only(self, test_frame, test_landmarks):
        overlay = PoseOverlay()
        result = overlay.draw_pose(
            test_frame,
            test_landmarks,
            draw_landmarks=False,
            draw_connections=True
        )

        assert result.shape == test_frame.shape


class TestDrawAngle:
    """Test angle visualization."""

    @pytest.fixture
    def test_frame(self):
        return np.zeros((480, 640, 3), dtype=np.uint8)

    @pytest.fixture
    def test_landmarks(self):
        landmarks = []
        for i in range(33):
            landmarks.append(LandmarkPoint(
                x=0.3 + (i % 10) * 0.05,
                y=0.3 + (i // 10) * 0.2,
                z=0.0,
                visibility=0.9
            ))
        return landmarks

    def test_draw_angle(self, test_frame, test_landmarks):
        overlay = PoseOverlay()
        result = overlay.draw_angle(
            test_frame,
            test_landmarks,
            joint_indices=(23, 25, 27),  # Hip, knee, ankle
            angle_value=120.5
        )

        assert result.shape == test_frame.shape

    def test_draw_angle_with_label(self, test_frame, test_landmarks):
        overlay = PoseOverlay()
        result = overlay.draw_angle(
            test_frame,
            test_landmarks,
            joint_indices=(23, 25, 27),
            angle_value=120.5,
            label="Knee"
        )

        assert result.shape == test_frame.shape


class TestAddInfoPanel:
    """Test information panel."""

    @pytest.fixture
    def test_frame(self):
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def test_add_info_panel_default(self, test_frame):
        overlay = PoseOverlay()
        info = {
            'Frame': 42,
            'FPS': 30.0,
            'Cadence': 180
        }

        result = overlay.add_info_panel(test_frame, info)
        assert result.shape == test_frame.shape

    @pytest.mark.parametrize("position", ["top-left", "top-right", "bottom-left", "bottom-right"])
    def test_add_info_panel_positions(self, test_frame, position):
        overlay = PoseOverlay()
        info = {'Test': 'Value'}

        result = overlay.add_info_panel(test_frame, info, position=position)
        assert result.shape == test_frame.shape


@pytest.mark.parametrize("visibility_threshold", [0.3, 0.5, 0.7, 0.9])
def test_different_visibility_thresholds(visibility_threshold):
    """Test overlay with different visibility thresholds."""
    overlay = PoseOverlay(visibility_threshold=visibility_threshold)
    assert overlay.visibility_threshold == visibility_threshold


def test_pose_landmarks_dict():
    """Test that POSE_LANDMARKS dict has all expected landmarks."""
    assert 'nose' in POSE_LANDMARKS
    assert 'left_hip' in POSE_LANDMARKS
    assert 'right_ankle' in POSE_LANDMARKS
    assert len(POSE_LANDMARKS) == 33
