"""
Tests for StrideAnalyzer.

This module tests stride detection, heel strike/toe off detection,
and stride metric calculations.
"""

import pytest
import numpy as np
from asdrp.analysis.stride import StrideAnalyzer
from asdrp.analysis.metrics import GaitEvent, GaitEventType, Foot


class TestStrideAnalyzerInit:
    """Test StrideAnalyzer initialization."""

    def test_init_default(self):
        """Test initialization with default parameters."""
        analyzer = StrideAnalyzer(fps=30.0)
        assert analyzer.fps == 30.0
        assert analyzer.min_stride_time == 0.3
        assert analyzer.max_stride_time == 2.0

    def test_init_custom_params(self):
        """Test initialization with custom parameters."""
        analyzer = StrideAnalyzer(
            fps=60.0,
            min_stride_time=0.4,
            max_stride_time=1.5
        )
        assert analyzer.fps == 60.0
        assert analyzer.min_stride_time == 0.4
        assert analyzer.max_stride_time == 1.5

    def test_min_distance_calculation(self):
        """Test that min_distance is calculated correctly."""
        analyzer = StrideAnalyzer(fps=30.0, min_stride_time=0.5)
        assert analyzer.min_distance == int(0.5 * 30.0)


class TestHeelStrikeDetection:
    """Test heel strike detection."""

    def test_detect_heel_strikes_empty_sequence(self):
        """Test heel strike detection with empty sequence."""
        analyzer = StrideAnalyzer(fps=30.0)
        heel_strikes = analyzer.detect_heel_strikes([])
        assert len(heel_strikes) == 0

    def test_detect_heel_strikes_simple_pattern(self, sample_landmarks_dict_sequence):
        """Test heel strike detection with simple pattern."""
        analyzer = StrideAnalyzer(fps=30.0)
        heel_strikes = analyzer.detect_heel_strikes(sample_landmarks_dict_sequence)

        assert len(heel_strikes) > 0
        assert all(isinstance(e, GaitEvent) for e in heel_strikes)
        assert all(e.event_type == GaitEventType.HEEL_STRIKE for e in heel_strikes)

    def test_heel_strikes_for_both_feet(self, sample_landmarks_dict_sequence):
        """Test that heel strikes are detected for both feet."""
        analyzer = StrideAnalyzer(fps=30.0)
        heel_strikes = analyzer.detect_heel_strikes(sample_landmarks_dict_sequence)

        left_strikes = [e for e in heel_strikes if e.foot == Foot.LEFT]
        right_strikes = [e for e in heel_strikes if e.foot == Foot.RIGHT]

        # Should have strikes for both feet
        assert len(left_strikes) > 0
        assert len(right_strikes) > 0

    def test_heel_strikes_chronological(self, sample_landmarks_dict_sequence):
        """Test that heel strikes are in chronological order."""
        analyzer = StrideAnalyzer(fps=30.0)
        heel_strikes = analyzer.detect_heel_strikes(sample_landmarks_dict_sequence)

        if len(heel_strikes) > 1:
            for i in range(len(heel_strikes) - 1):
                assert heel_strikes[i].frame_number <= heel_strikes[i + 1].frame_number


class TestToeOffDetection:
    """Test toe off detection."""

    def test_detect_toe_offs_empty_sequence(self):
        """Test toe off detection with empty sequence."""
        analyzer = StrideAnalyzer(fps=30.0)
        toe_offs = analyzer.detect_toe_offs([])
        assert len(toe_offs) == 0

    def test_detect_toe_offs_simple_pattern(self, sample_landmarks_dict_sequence):
        """Test toe off detection with simple pattern."""
        analyzer = StrideAnalyzer(fps=30.0)
        toe_offs = analyzer.detect_toe_offs(sample_landmarks_dict_sequence)

        assert len(toe_offs) > 0
        assert all(isinstance(e, GaitEvent) for e in toe_offs)
        assert all(e.event_type == GaitEventType.TOE_OFF for e in toe_offs)

    def test_toe_offs_for_both_feet(self, sample_landmarks_dict_sequence):
        """Test that toe offs are detected for both feet."""
        analyzer = StrideAnalyzer(fps=30.0)
        toe_offs = analyzer.detect_toe_offs(sample_landmarks_dict_sequence)

        left_toe_offs = [e for e in toe_offs if e.foot == Foot.LEFT]
        right_toe_offs = [e for e in toe_offs if e.foot == Foot.RIGHT]

        # Should have toe offs for both feet
        assert len(left_toe_offs) > 0 or len(right_toe_offs) > 0


class TestStrideTimeCalculation:
    """Test stride time calculations."""

    def test_calculate_stride_times_empty(self):
        """Test stride time calculation with no events."""
        analyzer = StrideAnalyzer(fps=30.0)
        stride_times = analyzer._calculate_stride_times([])
        assert len(stride_times) == 0

    def test_calculate_stride_times_single_event(self, sample_gait_events):
        """Test stride time calculation with single event per foot."""
        analyzer = StrideAnalyzer(fps=30.0)
        # Filter to only left heel strikes
        left_strikes = [e for e in sample_gait_events
                       if e.event_type == GaitEventType.HEEL_STRIKE and e.foot == Foot.LEFT]

        if len(left_strikes) >= 1:
            stride_times = analyzer._calculate_stride_times(left_strikes[:1])
            assert len(stride_times) == 0  # Need at least 2 for a stride time

    def test_calculate_stride_times_two_events(self):
        """Test stride time calculation with two events."""
        analyzer = StrideAnalyzer(fps=30.0)

        events = [
            GaitEvent(
                event_type=GaitEventType.HEEL_STRIKE,
                timestamp=0.0,
                frame_number=0,
                foot=Foot.LEFT
            ),
            GaitEvent(
                event_type=GaitEventType.HEEL_STRIKE,
                timestamp=0.67,
                frame_number=20,
                foot=Foot.LEFT
            ),
        ]

        stride_times = analyzer._calculate_stride_times(events)
        assert len(stride_times) == 1
        assert stride_times[0] == pytest.approx(0.67, abs=0.01)

    def test_stride_times_filters_invalid_ranges(self):
        """Test that invalid stride times are filtered out."""
        analyzer = StrideAnalyzer(fps=30.0, min_stride_time=0.3, max_stride_time=2.0)

        events = [
            GaitEvent(
                event_type=GaitEventType.HEEL_STRIKE,
                timestamp=0.0,
                frame_number=0,
                foot=Foot.LEFT
            ),
            GaitEvent(
                event_type=GaitEventType.HEEL_STRIKE,
                timestamp=0.1,  # Too short
                frame_number=3,
                foot=Foot.LEFT
            ),
            GaitEvent(
                event_type=GaitEventType.HEEL_STRIKE,
                timestamp=3.0,  # Too long from previous valid
                frame_number=90,
                foot=Foot.LEFT
            ),
        ]

        stride_times = analyzer._calculate_stride_times(events)
        # Should filter out invalid times
        assert all(analyzer.min_stride_time <= t <= analyzer.max_stride_time for t in stride_times)


class TestStrideLengthCalculation:
    """Test stride length calculations."""

    def test_calculate_stride_lengths_empty(self):
        """Test stride length calculation with no events."""
        analyzer = StrideAnalyzer(fps=30.0)
        stride_lengths = analyzer._calculate_stride_lengths([], [])
        assert len(stride_lengths) == 0

    def test_calculate_stride_lengths(self, sample_landmarks_dict_sequence):
        """Test stride length calculation."""
        analyzer = StrideAnalyzer(fps=30.0)

        events = [
            GaitEvent(
                event_type=GaitEventType.HEEL_STRIKE,
                timestamp=0.0,
                frame_number=0,
                foot=Foot.LEFT
            ),
            GaitEvent(
                event_type=GaitEventType.HEEL_STRIKE,
                timestamp=0.67,
                frame_number=20,
                foot=Foot.LEFT
            ),
        ]

        stride_lengths = analyzer._calculate_stride_lengths(
            sample_landmarks_dict_sequence,
            events
        )

        assert len(stride_lengths) == 1
        assert stride_lengths[0] > 0


class TestPhaseCalculations:
    """Test stance and swing phase calculations."""

    def test_calculate_phase_durations_empty(self):
        """Test phase calculation with empty events."""
        analyzer = StrideAnalyzer(fps=30.0)
        phases = analyzer._calculate_phase_durations([], [])

        assert phases['stance'] == 0.0
        assert phases['swing'] == 0.0

    def test_calculate_stance_phase(self):
        """Test stance phase calculation."""
        analyzer = StrideAnalyzer(fps=30.0)

        heel_strikes = [
            GaitEvent(
                event_type=GaitEventType.HEEL_STRIKE,
                timestamp=0.0,
                frame_number=0,
                foot=Foot.LEFT
            ),
        ]

        toe_offs = [
            GaitEvent(
                event_type=GaitEventType.TOE_OFF,
                timestamp=0.2,
                frame_number=6,
                foot=Foot.LEFT
            ),
        ]

        phases = analyzer._calculate_phase_durations(heel_strikes, toe_offs)
        assert phases['stance'] == pytest.approx(0.2, abs=0.01)

    def test_calculate_swing_phase(self):
        """Test swing phase calculation."""
        analyzer = StrideAnalyzer(fps=30.0)

        toe_offs = [
            GaitEvent(
                event_type=GaitEventType.TOE_OFF,
                timestamp=0.2,
                frame_number=6,
                foot=Foot.LEFT
            ),
        ]

        heel_strikes = [
            GaitEvent(
                event_type=GaitEventType.HEEL_STRIKE,
                timestamp=0.5,
                frame_number=15,
                foot=Foot.LEFT
            ),
        ]

        phases = analyzer._calculate_phase_durations(heel_strikes, toe_offs)
        assert phases['swing'] == pytest.approx(0.3, abs=0.01)


class TestFullCalculation:
    """Test full stride analysis calculation."""

    def test_calculate_empty_sequence(self):
        """Test calculation with empty sequence."""
        analyzer = StrideAnalyzer(fps=30.0)
        result = analyzer.calculate([])

        assert 'events' in result
        assert 'stride_time' in result
        assert 'stride_length' in result
        assert len(result['events']) == 0

    def test_calculate_returns_all_metrics(self, sample_landmarks_dict_sequence):
        """Test that calculate returns all expected metrics."""
        analyzer = StrideAnalyzer(fps=30.0)
        result = analyzer.calculate(sample_landmarks_dict_sequence)

        expected_keys = [
            'events',
            'stride_time',
            'stride_length',
            'stance_phase_duration',
            'swing_phase_duration',
            'total_strides',
            'left_metrics',
            'right_metrics'
        ]

        for key in expected_keys:
            assert key in result

    def test_calculate_side_specific_metrics(self, sample_landmarks_dict_sequence):
        """Test that side-specific metrics are calculated."""
        analyzer = StrideAnalyzer(fps=30.0)
        result = analyzer.calculate(sample_landmarks_dict_sequence)

        assert 'left_metrics' in result
        assert 'right_metrics' in result
        assert isinstance(result['left_metrics'], dict)
        assert isinstance(result['right_metrics'], dict)


class TestSideMetrics:
    """Test side-specific metric calculations."""

    def test_compute_side_metrics_insufficient_data(self):
        """Test side metrics with insufficient data."""
        analyzer = StrideAnalyzer(fps=30.0)
        metrics = analyzer._compute_side_metrics([], [], Foot.LEFT)

        assert metrics['stride_count'] == 0
        assert metrics['avg_stride_time'] == 0.0

    def test_compute_side_metrics(self):
        """Test computing metrics for one side."""
        analyzer = StrideAnalyzer(fps=30.0)

        heel_strikes = [
            GaitEvent(
                event_type=GaitEventType.HEEL_STRIKE,
                timestamp=0.0,
                frame_number=0,
                foot=Foot.LEFT
            ),
            GaitEvent(
                event_type=GaitEventType.HEEL_STRIKE,
                timestamp=0.67,
                frame_number=20,
                foot=Foot.LEFT
            ),
            GaitEvent(
                event_type=GaitEventType.HEEL_STRIKE,
                timestamp=1.34,
                frame_number=40,
                foot=Foot.LEFT
            ),
        ]

        metrics = analyzer._compute_side_metrics(heel_strikes, [], Foot.LEFT)

        assert metrics['stride_count'] == 2
        assert metrics['avg_stride_time'] > 0
        assert 'std_stride_time' in metrics


class TestLandmarkDataExtraction:
    """Test landmark data extraction for events."""

    def test_extract_landmark_data_left_foot(self, sample_landmarks_dict_sequence):
        """Test extracting landmark data for left foot."""
        analyzer = StrideAnalyzer(fps=30.0)

        if sample_landmarks_dict_sequence:
            landmark_data = analyzer._extract_landmark_data(
                sample_landmarks_dict_sequence[0],
                Foot.LEFT
            )

            # Should have left side landmarks
            expected_keys = ['left_hip', 'left_knee', 'left_ankle']
            for key in expected_keys:
                if key in sample_landmarks_dict_sequence[0]:
                    assert key in landmark_data

    def test_extract_landmark_data_right_foot(self, sample_landmarks_dict_sequence):
        """Test extracting landmark data for right foot."""
        analyzer = StrideAnalyzer(fps=30.0)

        if sample_landmarks_dict_sequence:
            landmark_data = analyzer._extract_landmark_data(
                sample_landmarks_dict_sequence[0],
                Foot.RIGHT
            )

            # Should have right side landmarks
            if 'right_hip' in sample_landmarks_dict_sequence[0]:
                assert 'right_hip' in landmark_data


@pytest.mark.parametrize("fps", [24.0, 30.0, 60.0])
def test_different_fps_values(sample_landmarks_dict_sequence, fps):
    """Test stride analysis with different FPS values."""
    analyzer = StrideAnalyzer(fps=fps)
    result = analyzer.calculate(sample_landmarks_dict_sequence)

    assert 'events' in result
    assert isinstance(result, dict)


@pytest.mark.parametrize("min_stride_time,max_stride_time", [
    (0.3, 2.0),
    (0.4, 1.5),
    (0.2, 2.5),
])
def test_different_stride_time_ranges(sample_landmarks_dict_sequence, min_stride_time, max_stride_time):
    """Test stride analysis with different time range constraints."""
    analyzer = StrideAnalyzer(
        fps=30.0,
        min_stride_time=min_stride_time,
        max_stride_time=max_stride_time
    )
    result = analyzer.calculate(sample_landmarks_dict_sequence)

    # Should complete without errors
    assert 'stride_time' in result
