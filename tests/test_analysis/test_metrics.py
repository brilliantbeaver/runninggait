"""
Tests for GaitAnalyzer and core metrics functionality.

This module tests the orchestrator class and base metric calculator functionality.
"""

import pytest
import numpy as np
from asdrp.analysis.metrics import (
    GaitAnalyzer,
    GaitMetrics,
    GaitEvent,
    GaitEventType,
    Foot,
    BaseMetricCalculator
)


class TestGaitMetrics:
    """Test GaitMetrics dataclass."""

    def test_init_default_values(self):
        """Test initialization with default values."""
        metrics = GaitMetrics()

        assert metrics.cadence == 0.0
        assert metrics.stride_length == 0.0
        assert metrics.stride_time == 0.0
        assert metrics.total_strides == 0
        assert len(metrics.events) == 0

    def test_init_with_values(self):
        """Test initialization with specific values."""
        metrics = GaitMetrics(
            cadence=180.0,
            stride_length=1.5,
            stride_time=0.7,
            total_strides=10
        )

        assert metrics.cadence == 180.0
        assert metrics.stride_length == 1.5
        assert metrics.stride_time == 0.7
        assert metrics.total_strides == 10

    def test_to_dict(self):
        """Test converting metrics to dictionary."""
        metrics = GaitMetrics(
            cadence=175.0,
            stride_length=1.4,
            total_strides=8
        )

        metrics_dict = metrics.to_dict()

        assert isinstance(metrics_dict, dict)
        assert metrics_dict['cadence'] == 175.0
        assert metrics_dict['stride_length'] == 1.4
        assert metrics_dict['total_strides'] == 8
        assert 'analysis_duration' in metrics_dict

    def test_repr(self):
        """Test string representation."""
        metrics = GaitMetrics(
            cadence=180.0,
            stride_time=0.67,
            symmetry_index=0.95
        )

        repr_str = repr(metrics)
        assert "GaitMetrics" in repr_str
        assert "180" in repr_str


class TestGaitEvent:
    """Test GaitEvent dataclass."""

    def test_create_heel_strike(self):
        """Test creating heel strike event."""
        event = GaitEvent(
            event_type=GaitEventType.HEEL_STRIKE,
            timestamp=1.5,
            frame_number=45,
            foot=Foot.LEFT
        )

        assert event.event_type == GaitEventType.HEEL_STRIKE
        assert event.timestamp == 1.5
        assert event.frame_number == 45
        assert event.foot == Foot.LEFT

    def test_create_toe_off(self):
        """Test creating toe off event."""
        event = GaitEvent(
            event_type=GaitEventType.TOE_OFF,
            timestamp=2.0,
            frame_number=60,
            foot=Foot.RIGHT,
            landmark_data={'ankle': {'x': 0.5, 'y': 0.9}}
        )

        assert event.event_type == GaitEventType.TOE_OFF
        assert event.foot == Foot.RIGHT
        assert 'ankle' in event.landmark_data

    def test_repr(self):
        """Test event string representation."""
        event = GaitEvent(
            event_type=GaitEventType.HEEL_STRIKE,
            timestamp=1.0,
            frame_number=30,
            foot=Foot.LEFT
        )

        repr_str = repr(event)
        assert "heel_strike" in repr_str
        assert "left" in repr_str
        assert "frame=30" in repr_str


class TestBaseMetricCalculator:
    """Test BaseMetricCalculator utility methods."""

    class DummyCalculator(BaseMetricCalculator):
        """Dummy calculator for testing."""

        def calculate(self, landmarks_sequence, events=None):
            return {'test_metric': 1.0}

    def test_init(self):
        """Test calculator initialization."""
        calc = self.DummyCalculator(fps=30.0)
        assert calc.fps == 30.0

    def test_calculate_angle(self):
        """Test angle calculation utility."""
        calc = self.DummyCalculator(fps=30.0)

        # Create points forming a right angle
        point1 = np.array([0.0, 0.0, 0.0])
        point2 = np.array([0.0, 1.0, 0.0])  # Vertex
        point3 = np.array([1.0, 1.0, 0.0])

        angle = calc._calculate_angle(point1, point2, point3)
        assert 88 <= angle <= 92  # Should be ~90 degrees

    def test_calculate_straight_angle(self):
        """Test straight angle calculation."""
        calc = self.DummyCalculator(fps=30.0)

        # Create points forming straight line
        point1 = np.array([0.0, 0.0, 0.0])
        point2 = np.array([0.5, 0.0, 0.0])  # Vertex
        point3 = np.array([1.0, 0.0, 0.0])

        angle = calc._calculate_angle(point1, point2, point3)
        assert 178 <= angle <= 180  # Should be ~180 degrees

    def test_extract_landmark_coords(self):
        """Test extracting coordinates from landmark dict."""
        calc = self.DummyCalculator(fps=30.0)

        landmark = {'x': 0.5, 'y': 0.7, 'z': 0.1}
        coords = calc._extract_landmark_coords(landmark)

        np.testing.assert_array_almost_equal(coords, [0.5, 0.7, 0.1])


class TestGaitAnalyzerInit:
    """Test GaitAnalyzer initialization."""

    def test_init_default(self):
        """Test initialization with default parameters."""
        analyzer = GaitAnalyzer()
        assert analyzer.fps == 30.0
        assert len(analyzer.calculators) == 0

    def test_init_custom_fps(self):
        """Test initialization with custom FPS."""
        analyzer = GaitAnalyzer(fps=60.0)
        assert analyzer.fps == 60.0

    def test_add_calculator(self):
        """Test adding calculator to analyzer."""
        class DummyCalc(BaseMetricCalculator):
            def calculate(self, landmarks_sequence, events=None):
                return {}

        analyzer = GaitAnalyzer()
        calc = DummyCalc(fps=30.0)

        analyzer.add_calculator(calc)
        assert len(analyzer.calculators) == 1

    def test_add_multiple_calculators(self):
        """Test adding multiple calculators."""
        class DummyCalc(BaseMetricCalculator):
            def calculate(self, landmarks_sequence, events=None):
                return {}

        analyzer = GaitAnalyzer()

        for _ in range(3):
            analyzer.add_calculator(DummyCalc(fps=30.0))

        assert len(analyzer.calculators) == 3


class TestGaitAnalyzerAnalyze:
    """Test analysis functionality."""

    def test_analyze_empty_sequence(self):
        """Test analyzing empty landmark sequence."""
        analyzer = GaitAnalyzer(fps=30.0)
        metrics = analyzer.analyze([])

        assert isinstance(metrics, GaitMetrics)
        assert metrics.analysis_duration == 0.0

    def test_analyze_basic_sequence(self, sample_landmarks_dict_sequence):
        """Test analyzing basic landmark sequence."""
        analyzer = GaitAnalyzer(fps=30.0)
        metrics = analyzer.analyze(sample_landmarks_dict_sequence)

        assert isinstance(metrics, GaitMetrics)
        expected_duration = len(sample_landmarks_dict_sequence) / 30.0
        assert metrics.analysis_duration == pytest.approx(expected_duration, rel=0.01)

    def test_analyze_with_calculator(self, sample_landmarks_dict_sequence):
        """Test analysis with a calculator."""
        class TestCalculator(BaseMetricCalculator):
            def calculate(self, landmarks_sequence, events=None):
                return {
                    'cadence': 180.0,
                    'stride_time': 0.67
                }

        analyzer = GaitAnalyzer(fps=30.0)
        analyzer.add_calculator(TestCalculator(fps=30.0))

        metrics = analyzer.analyze(sample_landmarks_dict_sequence)

        assert metrics.cadence == 180.0
        assert metrics.stride_time == 0.67

    def test_analyze_with_multiple_calculators(self, sample_landmarks_dict_sequence):
        """Test analysis with multiple calculators."""
        class CadenceCalc(BaseMetricCalculator):
            def calculate(self, landmarks_sequence, events=None):
                return {'cadence': 175.0}

        class StrideCalc(BaseMetricCalculator):
            def calculate(self, landmarks_sequence, events=None):
                return {'stride_length': 1.5}

        analyzer = GaitAnalyzer(fps=30.0)
        analyzer.add_calculator(CadenceCalc(fps=30.0))
        analyzer.add_calculator(StrideCalc(fps=30.0))

        metrics = analyzer.analyze(sample_landmarks_dict_sequence)

        assert metrics.cadence == 175.0
        assert metrics.stride_length == 1.5

    def test_analyze_event_propagation(self, sample_landmarks_dict_sequence):
        """Test that events are propagated between calculators."""
        class EventDetector(BaseMetricCalculator):
            def calculate(self, landmarks_sequence, events=None):
                test_events = [
                    GaitEvent(
                        event_type=GaitEventType.HEEL_STRIKE,
                        timestamp=1.0,
                        frame_number=30,
                        foot=Foot.LEFT
                    )
                ]
                return {'events': test_events}

        class EventConsumer(BaseMetricCalculator):
            def calculate(self, landmarks_sequence, events=None):
                if events:
                    return {'event_count': len(events)}
                return {'event_count': 0}

        analyzer = GaitAnalyzer(fps=30.0)
        analyzer.add_calculator(EventDetector(fps=30.0))
        analyzer.add_calculator(EventConsumer(fps=30.0))

        metrics = analyzer.analyze(sample_landmarks_dict_sequence)

        # Events from first calculator should be available to second
        assert len(metrics.events) == 1


class TestGaitAnalyzerAggregation:
    """Test result aggregation."""

    def test_aggregate_all_metrics(self, sample_landmarks_dict_sequence):
        """Test aggregation of all metric types."""
        class CompleteCalculator(BaseMetricCalculator):
            def calculate(self, landmarks_sequence, events=None):
                return {
                    'cadence': 180.0,
                    'stride_length': 1.4,
                    'stride_time': 0.67,
                    'stance_phase_duration': 0.3,
                    'swing_phase_duration': 0.37,
                    'knee_flexion_max': 120.0,
                    'hip_extension_max': 160.0,
                    'symmetry_index': 0.95,
                    'total_strides': 15,
                    'events': [],
                    'left_metrics': {'stride_count': 8},
                    'right_metrics': {'stride_count': 7}
                }

        analyzer = GaitAnalyzer(fps=30.0)
        analyzer.add_calculator(CompleteCalculator(fps=30.0))

        metrics = analyzer.analyze(sample_landmarks_dict_sequence)

        assert metrics.cadence == 180.0
        assert metrics.stride_length == 1.4
        assert metrics.stride_time == 0.67
        assert metrics.stance_phase_duration == 0.3
        assert metrics.swing_phase_duration == 0.37
        assert metrics.knee_flexion_max == 120.0
        assert metrics.hip_extension_max == 160.0
        assert metrics.symmetry_index == 0.95
        assert metrics.total_strides == 15
        assert 'stride_count' in metrics.left_metrics
        assert 'stride_count' in metrics.right_metrics


@pytest.mark.parametrize("fps", [24.0, 30.0, 60.0, 120.0])
def test_different_fps_values(sample_landmarks_dict_sequence, fps):
    """Test analyzer with different FPS values."""
    analyzer = GaitAnalyzer(fps=fps)
    metrics = analyzer.analyze(sample_landmarks_dict_sequence)

    expected_duration = len(sample_landmarks_dict_sequence) / fps
    assert metrics.analysis_duration == pytest.approx(expected_duration, rel=0.01)


def test_analyze_consistency(sample_landmarks_dict_sequence):
    """Test that analyzing the same sequence twice gives same results."""
    class DeterministicCalc(BaseMetricCalculator):
        def calculate(self, landmarks_sequence, events=None):
            return {'test_value': len(landmarks_sequence)}

    analyzer = GaitAnalyzer(fps=30.0)
    analyzer.add_calculator(DeterministicCalc(fps=30.0))

    metrics1 = analyzer.analyze(sample_landmarks_dict_sequence)
    metrics2 = analyzer.analyze(sample_landmarks_dict_sequence)

    # Should get same results
    assert metrics1.to_dict() == metrics2.to_dict()
