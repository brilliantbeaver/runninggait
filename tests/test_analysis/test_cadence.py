"""Tests for CadenceAnalyzer."""

import pytest
import numpy as np
from asdrp.analysis.cadence import CadenceAnalyzer
from asdrp.analysis.metrics import GaitEvent, GaitEventType, Foot


class TestCadenceAnalyzerInit:
    """Test CadenceAnalyzer initialization."""

    def test_init_default(self):
        analyzer = CadenceAnalyzer(fps=30.0)
        assert analyzer.fps == 30.0


class TestCadenceFromEvents:
    """Test cadence calculation from gait events."""

    def test_calculate_from_empty_events(self):
        analyzer = CadenceAnalyzer(fps=30.0)
        result = analyzer._calculate_from_events([], [])

        assert result['cadence'] == 0.0
        assert result['step_count'] == 0

    def test_calculate_from_events(self, sample_gait_events, sample_landmarks_dict_sequence):
        analyzer = CadenceAnalyzer(fps=30.0)
        result = analyzer._calculate_from_events(sample_gait_events, sample_landmarks_dict_sequence)

        assert 'cadence' in result
        assert 'step_count' in result
        assert result['cadence'] >= 0
        assert result['step_count'] >= 0

    def test_cadence_reasonable_range(self):
        """Test that calculated cadence is in reasonable range for running."""
        analyzer = CadenceAnalyzer(fps=30.0)

        # Create 10 heel strikes over 4 seconds (150 spm)
        events = []
        for i in range(10):
            events.append(GaitEvent(
                event_type=GaitEventType.HEEL_STRIKE,
                timestamp=i * 0.4,
                frame_number=int(i * 12),
                foot=Foot.LEFT if i % 2 == 0 else Foot.RIGHT
            ))

        landmarks = [{}] * 120  # 4 seconds at 30fps
        result = analyzer._calculate_from_events(events, landmarks)

        # 10 steps in 4 seconds = 2.5 steps/sec = 150 spm
        assert 140 <= result['cadence'] <= 160


class TestCadenceFromLandmarks:
    """Test cadence estimation from landmarks."""

    def test_estimate_from_landmarks_empty(self):
        analyzer = CadenceAnalyzer(fps=30.0)
        result = analyzer._estimate_from_landmarks([])

        assert result['cadence'] == 0.0

    def test_estimate_from_landmarks(self, sample_landmarks_dict_sequence):
        analyzer = CadenceAnalyzer(fps=30.0)
        result = analyzer._estimate_from_landmarks(sample_landmarks_dict_sequence)

        assert 'cadence' in result
        assert 'step_count' in result
        assert result['cadence'] >= 0


class TestCadenceCalculate:
    """Test main calculate method."""

    def test_calculate_with_events(self, sample_gait_events, sample_landmarks_dict_sequence):
        analyzer = CadenceAnalyzer(fps=30.0)
        result = analyzer.calculate(sample_landmarks_dict_sequence, events=sample_gait_events)

        assert 'cadence' in result
        assert 'left_cadence' in result
        assert 'right_cadence' in result

    def test_calculate_without_events(self, sample_landmarks_dict_sequence):
        analyzer = CadenceAnalyzer(fps=30.0)
        result = analyzer.calculate(sample_landmarks_dict_sequence, events=None)

        assert 'cadence' in result


class TestInstantaneousCadence:
    """Test instantaneous cadence calculation."""

    def test_instantaneous_cadence_empty(self):
        analyzer = CadenceAnalyzer(fps=30.0)
        result = analyzer.calculate_instantaneous_cadence([])

        assert len(result) == 0

    def test_instantaneous_cadence(self):
        analyzer = CadenceAnalyzer(fps=30.0)

        events = [GaitEvent(
            event_type=GaitEventType.HEEL_STRIKE,
            timestamp=i * 0.33,
            frame_number=int(i * 10),
            foot=Foot.LEFT if i % 2 == 0 else Foot.RIGHT
        ) for i in range(20)]

        result = analyzer.calculate_instantaneous_cadence(events, window_size=5.0)

        assert len(result) > 0
        assert all('timestamp' in r and 'cadence' in r for r in result)


class TestCadenceVariability:
    """Test cadence variability analysis."""

    def test_variability_empty(self):
        analyzer = CadenceAnalyzer(fps=30.0)
        result = analyzer.analyze_cadence_variability([])

        assert result['mean_cadence'] == 0.0

    def test_variability_calculation(self):
        analyzer = CadenceAnalyzer(fps=30.0)

        events = [GaitEvent(
            event_type=GaitEventType.HEEL_STRIKE,
            timestamp=i * 0.33,
            frame_number=int(i * 10),
            foot=Foot.LEFT
        ) for i in range(10)]

        result = analyzer.analyze_cadence_variability(events)

        assert 'mean_cadence' in result
        assert 'std_cadence' in result
        assert 'cv_cadence' in result
        assert 'variability_index' in result


@pytest.mark.parametrize("fps", [24.0, 30.0, 60.0])
def test_different_fps(sample_landmarks_dict_sequence, fps):
    """Test cadence analysis with different FPS."""
    analyzer = CadenceAnalyzer(fps=fps)
    result = analyzer.calculate(sample_landmarks_dict_sequence)
    assert 'cadence' in result
