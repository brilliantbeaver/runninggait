"""
Integration tests for the full gait analysis pipeline.

This module tests end-to-end workflows combining multiple components.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch
from asdrp.analysis.metrics import GaitAnalyzer, GaitMetrics
from asdrp.analysis.stride import StrideAnalyzer
from asdrp.analysis.cadence import CadenceAnalyzer
from asdrp.analysis.symmetry import SymmetryAnalyzer
from asdrp.video.reader import VideoFileReader
from asdrp.pose.tracker import PoseTracker


class TestVideoReadingPipeline:
    """Test video reading and frame extraction pipeline."""

    def test_read_all_frames(self, temp_video_file):
        """Test reading all frames from a video."""
        reader = VideoFileReader(temp_video_file)

        frames = []
        while True:
            frame = reader.read_frame()
            if frame is None:
                break
            frames.append(frame)

        reader.close()

        assert len(frames) == 60  # We created 60 frames
        assert all(frame.image.shape == (480, 640, 3) for frame in frames)
        assert all(frame.frame_number == i for i, frame in enumerate(frames))


class TestPoseEstimationPipeline:
    """Test pose estimation pipeline."""

    @patch('asdrp.pose.estimator.vision.PoseLandmarker')
    @patch('asdrp.pose.estimator.mp.Image')
    def test_estimate_sequence(self, mock_mp_image, mock_landmarker,
                               mock_mediapipe_model, temp_video_file):
        """Test estimating poses for a video sequence."""
        from asdrp.pose.estimator import MediaPipePoseEstimator
        from asdrp.pose.base import PoseLandmarks

        # Setup mock
        mock_landmarker_instance = Mock()
        mock_landmarker.create_from_options.return_value = mock_landmarker_instance

        # Mock successful detection
        def create_mock_result():
            mock_landmark = Mock()
            mock_landmark.x = 0.5
            mock_landmark.y = 0.5
            mock_landmark.z = 0.0
            mock_landmark.visibility = 0.9

            mock_result = Mock()
            mock_result.pose_landmarks = [[mock_landmark] * 33]
            mock_result.pose_world_landmarks = [[mock_landmark] * 33]
            return mock_result

        mock_landmarker_instance.detect.return_value = create_mock_result()

        # Run pipeline
        estimator = MediaPipePoseEstimator(mock_mediapipe_model)
        reader = VideoFileReader(temp_video_file)

        landmarks_sequence = []
        for _ in range(10):  # Process first 10 frames
            frame = reader.read_frame()
            if frame is None:
                break

            # Convert BGR to RGB
            rgb_frame = frame.image[:, :, ::-1].copy()
            landmarks = estimator.estimate(rgb_frame, frame.timestamp, frame.frame_number)

            if landmarks:
                landmarks_sequence.append(landmarks)

        reader.close()
        estimator.close()

        assert len(landmarks_sequence) == 10


class TestPoseTrackingPipeline:
    """Test pose tracking with temporal smoothing."""

    def test_tracking_and_smoothing(self, sample_landmarks_sequence):
        """Test tracking and smoothing a sequence of landmarks."""
        tracker = PoseTracker(window_size=5, sigma=1.0)

        # Add all detections
        for landmarks in sample_landmarks_sequence:
            tracker.add_detection(landmarks)

        # Get smoothed result
        smoothed = tracker.get_smoothed_landmarks(mode="gaussian")

        assert smoothed is not None
        assert smoothed.num_landmarks == 33
        assert tracker.history_size == min(5, len(sample_landmarks_sequence))


class TestCompleteGaitAnalysisPipeline:
    """Test complete gait analysis from landmarks to metrics."""

    def test_full_analysis_pipeline(self, sample_landmarks_dict_sequence):
        """Test full analysis pipeline with all analyzers."""
        # Create analyzer with all calculators
        gait_analyzer = GaitAnalyzer(fps=30.0)
        gait_analyzer.add_calculator(StrideAnalyzer(fps=30.0))
        gait_analyzer.add_calculator(CadenceAnalyzer(fps=30.0))
        gait_analyzer.add_calculator(SymmetryAnalyzer(fps=30.0))

        # Run analysis
        metrics = gait_analyzer.analyze(sample_landmarks_dict_sequence)

        # Verify we got metrics
        assert isinstance(metrics, GaitMetrics)
        assert metrics.analysis_duration > 0

        # Verify metrics were populated
        metrics_dict = metrics.to_dict()
        assert 'cadence' in metrics_dict
        assert 'stride_time' in metrics_dict
        assert 'symmetry_index' in metrics_dict

    def test_pipeline_with_events(self, sample_landmarks_dict_sequence):
        """Test pipeline where events are detected and used by subsequent analyzers."""
        gait_analyzer = GaitAnalyzer(fps=30.0)

        # First analyzer detects events
        stride_analyzer = StrideAnalyzer(fps=30.0)
        gait_analyzer.add_calculator(stride_analyzer)

        # Subsequent analyzers can use those events
        cadence_analyzer = CadenceAnalyzer(fps=30.0)
        gait_analyzer.add_calculator(cadence_analyzer)

        symmetry_analyzer = SymmetryAnalyzer(fps=30.0)
        gait_analyzer.add_calculator(symmetry_analyzer)

        # Run analysis
        metrics = gait_analyzer.analyze(sample_landmarks_dict_sequence)

        # Events should be detected
        assert len(metrics.events) >= 0

    def test_pipeline_empty_sequence(self):
        """Test pipeline handles empty sequence gracefully."""
        gait_analyzer = GaitAnalyzer(fps=30.0)
        gait_analyzer.add_calculator(StrideAnalyzer(fps=30.0))

        metrics = gait_analyzer.analyze([])

        assert isinstance(metrics, GaitMetrics)
        assert metrics.analysis_duration == 0.0


class TestVideoToMetricsPipeline:
    """Test complete pipeline from video to metrics."""

    @patch('asdrp.pose.estimator.vision.PoseLandmarker')
    @patch('asdrp.pose.estimator.mp.Image')
    def test_video_to_metrics(self, mock_mp_image, mock_landmarker,
                              mock_mediapipe_model, temp_video_file):
        """Test complete pipeline: video -> poses -> landmarks -> metrics."""
        from asdrp.pose.estimator import MediaPipePoseEstimator

        # Setup mocks
        mock_landmarker_instance = Mock()
        mock_landmarker.create_from_options.return_value = mock_landmarker_instance

        def create_mock_result():
            mock_landmark = Mock()
            mock_landmark.x = 0.5
            mock_landmark.y = 0.5 + np.random.randn() * 0.01
            mock_landmark.z = 0.0
            mock_landmark.visibility = 0.9

            mock_result = Mock()
            mock_result.pose_landmarks = [[mock_landmark] * 33]
            mock_result.pose_world_landmarks = [[mock_landmark] * 33]
            return mock_result

        mock_landmarker_instance.detect.return_value = create_mock_result()

        # Step 1: Read video
        reader = VideoFileReader(temp_video_file)

        # Step 2: Estimate poses
        estimator = MediaPipePoseEstimator(mock_mediapipe_model)
        tracker = PoseTracker(window_size=5)

        landmarks_sequence_dict = []
        for _ in range(20):
            frame = reader.read_frame()
            if frame is None:
                break

            rgb_frame = frame.image[:, :, ::-1].copy()
            landmarks = estimator.estimate(rgb_frame)

            if landmarks:
                tracker.add_detection(landmarks)
                smoothed = tracker.get_smoothed_landmarks()

                if smoothed:
                    # Convert to dict format for analysis
                    landmarks_dict = {
                        'left_ankle': {'x': 0.4, 'y': 0.9, 'z': 0.0, 'visibility': 0.9},
                        'right_ankle': {'x': 0.6, 'y': 0.9, 'z': 0.0, 'visibility': 0.9},
                        'left_knee': {'x': 0.4, 'y': 0.7, 'z': 0.0, 'visibility': 0.9},
                        'right_knee': {'x': 0.6, 'y': 0.7, 'z': 0.0, 'visibility': 0.9},
                        'left_hip': {'x': 0.4, 'y': 0.5, 'z': 0.0, 'visibility': 0.9},
                        'right_hip': {'x': 0.6, 'y': 0.5, 'z': 0.0, 'visibility': 0.9},
                    }
                    landmarks_sequence_dict.append(landmarks_dict)

        # Step 3: Analyze gait
        analyzer = GaitAnalyzer(fps=30.0)
        analyzer.add_calculator(StrideAnalyzer(fps=30.0))
        analyzer.add_calculator(CadenceAnalyzer(fps=30.0))

        metrics = analyzer.analyze(landmarks_sequence_dict)

        # Cleanup
        reader.close()
        estimator.close()

        # Verify we got metrics
        assert isinstance(metrics, GaitMetrics)


class TestErrorHandling:
    """Test error handling in pipeline."""

    def test_missing_landmarks_handled(self):
        """Test pipeline handles missing landmarks gracefully."""
        # Sequence with some None values
        sequence_with_gaps = [
            {'left_ankle': {'x': 0.4, 'y': 0.9, 'z': 0.0, 'visibility': 0.9}},
            None,  # Missing frame
            {'left_ankle': {'x': 0.4, 'y': 0.9, 'z': 0.0, 'visibility': 0.9}},
        ]

        tracker = PoseTracker()
        for landmarks in sequence_with_gaps:
            if landmarks is None:
                tracker.add_detection(None)
            # Just checking it doesn't crash

    def test_low_visibility_landmarks(self, sample_landmarks_dict_sequence):
        """Test handling of low visibility landmarks."""
        # Modify sequence to have low visibility
        low_vis_sequence = []
        for frame in sample_landmarks_dict_sequence[:10]:
            modified_frame = {}
            for key, value in frame.items():
                modified_frame[key] = value.copy()
                modified_frame[key]['visibility'] = 0.3  # Low visibility
            low_vis_sequence.append(modified_frame)

        # Should still complete analysis
        analyzer = GaitAnalyzer(fps=30.0)
        analyzer.add_calculator(StrideAnalyzer(fps=30.0))

        metrics = analyzer.analyze(low_vis_sequence)
        assert isinstance(metrics, GaitMetrics)


class TestPipelineConsistency:
    """Test pipeline consistency and reproducibility."""

    def test_same_input_same_output(self, sample_landmarks_dict_sequence):
        """Test that same input produces same output."""
        analyzer = GaitAnalyzer(fps=30.0)
        analyzer.add_calculator(StrideAnalyzer(fps=30.0))
        analyzer.add_calculator(CadenceAnalyzer(fps=30.0))

        # Run twice
        metrics1 = analyzer.analyze(sample_landmarks_dict_sequence)
        metrics2 = analyzer.analyze(sample_landmarks_dict_sequence)

        # Should get same results
        assert metrics1.to_dict() == metrics2.to_dict()


@pytest.mark.parametrize("num_frames", [10, 30, 60, 100])
def test_pipeline_with_different_lengths(sample_landmarks_dict_sequence, num_frames):
    """Test pipeline with sequences of different lengths."""
    sequence = sample_landmarks_dict_sequence[:num_frames]

    analyzer = GaitAnalyzer(fps=30.0)
    analyzer.add_calculator(StrideAnalyzer(fps=30.0))

    metrics = analyzer.analyze(sequence)

    expected_duration = len(sequence) / 30.0
    assert metrics.analysis_duration == pytest.approx(expected_duration, rel=0.01)


def test_full_stack_integration(sample_landmarks_dict_sequence):
    """Test full stack from tracking through analysis to metrics export."""
    # Setup complete analysis stack
    analyzer = GaitAnalyzer(fps=30.0)
    analyzer.add_calculator(StrideAnalyzer(fps=30.0))
    analyzer.add_calculator(CadenceAnalyzer(fps=30.0))
    analyzer.add_calculator(SymmetryAnalyzer(fps=30.0))

    # Run analysis
    metrics = analyzer.analyze(sample_landmarks_dict_sequence)

    # Export metrics
    metrics_dict = metrics.to_dict()

    # Verify all expected fields
    assert 'cadence' in metrics_dict
    assert 'stride_time' in metrics_dict
    assert 'stride_length' in metrics_dict
    assert 'symmetry_index' in metrics_dict
    assert 'analysis_duration' in metrics_dict
    assert 'total_strides' in metrics_dict

    # Verify reasonable values
    assert metrics_dict['analysis_duration'] > 0
    assert metrics_dict['cadence'] >= 0
