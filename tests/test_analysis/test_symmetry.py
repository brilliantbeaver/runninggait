"""Tests for SymmetryAnalyzer."""

import pytest
import numpy as np
from asdrp.analysis.symmetry import SymmetryAnalyzer
from asdrp.analysis.metrics import GaitEvent, GaitEventType, Foot


class TestSymmetryAnalyzerInit:
    """Test SymmetryAnalyzer initialization."""

    def test_init(self):
        analyzer = SymmetryAnalyzer(fps=30.0)
        assert analyzer.fps == 30.0


class TestSymmetryIndex:
    """Test symmetry index calculation."""

    def test_compute_symmetry_perfect(self):
        analyzer = SymmetryAnalyzer(fps=30.0)
        symmetry = analyzer._compute_symmetry_index(1.0, 1.0)
        assert symmetry == 1.0

    def test_compute_symmetry_different_values(self):
        analyzer = SymmetryAnalyzer(fps=30.0)
        symmetry = analyzer._compute_symmetry_index(1.0, 0.8)
        assert 0.0 <= symmetry < 1.0

    def test_compute_symmetry_zero_values(self):
        analyzer = SymmetryAnalyzer(fps=30.0)
        symmetry = analyzer._compute_symmetry_index(0.0, 0.0)
        assert symmetry == 1.0

    def test_compute_symmetry_large_difference(self):
        analyzer = SymmetryAnalyzer(fps=30.0)
        symmetry = analyzer._compute_symmetry_index(1.0, 10.0)
        assert 0.0 <= symmetry <= 1.0


class TestTemporalSymmetry:
    """Test temporal symmetry calculations."""

    def test_temporal_symmetry_empty(self):
        analyzer = SymmetryAnalyzer(fps=30.0)
        result = analyzer._calculate_temporal_symmetry([])

        assert result['index'] >= 0

    def test_temporal_symmetry_with_events(self, sample_gait_events):
        analyzer = SymmetryAnalyzer(fps=30.0)
        result = analyzer._calculate_temporal_symmetry(sample_gait_events)

        assert 'index' in result
        assert 'stride_symmetry' in result
        assert 'stance_symmetry' in result


class TestSpatialSymmetry:
    """Test spatial symmetry calculations."""

    def test_spatial_symmetry(self, sample_landmarks_dict_sequence, sample_gait_events):
        analyzer = SymmetryAnalyzer(fps=30.0)
        result = analyzer._calculate_spatial_symmetry(
            sample_landmarks_dict_sequence,
            sample_gait_events
        )

        assert 'index' in result
        assert 'stride_length_symmetry' in result


class TestKinematicSymmetry:
    """Test kinematic symmetry calculations."""

    def test_kinematic_symmetry(self, sample_landmarks_dict_sequence, sample_gait_events):
        analyzer = SymmetryAnalyzer(fps=30.0)
        result = analyzer._calculate_kinematic_symmetry(
            sample_landmarks_dict_sequence,
            sample_gait_events
        )

        assert 'index' in result
        assert 'knee_rom_symmetry' in result
        assert 'hip_rom_symmetry' in result


class TestFullSymmetryCalculation:
    """Test complete symmetry analysis."""

    def test_calculate_insufficient_events(self, sample_landmarks_dict_sequence):
        analyzer = SymmetryAnalyzer(fps=30.0)
        # Only 2 events (need at least 4 for meaningful analysis)
        events = [
            GaitEvent(GaitEventType.HEEL_STRIKE, 0.0, 0, Foot.LEFT),
            GaitEvent(GaitEventType.TOE_OFF, 0.3, 9, Foot.LEFT),
        ]

        result = analyzer.calculate(sample_landmarks_dict_sequence, events)

        assert result['symmetry_index'] == 0.0

    def test_calculate_with_sufficient_events(self, sample_landmarks_dict_sequence):
        analyzer = SymmetryAnalyzer(fps=30.0)

        events = []
        for i in range(10):
            events.append(GaitEvent(
                event_type=GaitEventType.HEEL_STRIKE,
                timestamp=i * 0.6,
                frame_number=int(i * 18),
                foot=Foot.LEFT if i % 2 == 0 else Foot.RIGHT
            ))

        result = analyzer.calculate(sample_landmarks_dict_sequence, events)

        assert 'symmetry_index' in result
        assert 0.0 <= result['symmetry_index'] <= 1.0


class TestHelperMethods:
    """Test helper calculation methods."""

    def test_calculate_stride_times_for_foot(self):
        analyzer = SymmetryAnalyzer(fps=30.0)

        heel_strikes = [
            GaitEvent(GaitEventType.HEEL_STRIKE, 0.0, 0, Foot.LEFT),
            GaitEvent(GaitEventType.HEEL_STRIKE, 0.67, 20, Foot.LEFT),
            GaitEvent(GaitEventType.HEEL_STRIKE, 1.34, 40, Foot.LEFT),
        ]

        stride_times = analyzer._calculate_stride_times_for_foot(heel_strikes)
        assert len(stride_times) == 2
        assert all(0.3 <= t <= 2.0 for t in stride_times)

    def test_calculate_stance_times(self):
        analyzer = SymmetryAnalyzer(fps=30.0)

        heel_strikes = [GaitEvent(GaitEventType.HEEL_STRIKE, 0.0, 0, Foot.LEFT)]
        toe_offs = [GaitEvent(GaitEventType.TOE_OFF, 0.2, 6, Foot.LEFT)]

        stance_times = analyzer._calculate_stance_times(heel_strikes, toe_offs)
        assert len(stance_times) == 1
        assert stance_times[0] == pytest.approx(0.2, abs=0.01)

    def test_calculate_swing_times(self):
        analyzer = SymmetryAnalyzer(fps=30.0)

        toe_offs = [GaitEvent(GaitEventType.TOE_OFF, 0.2, 6, Foot.LEFT)]
        heel_strikes = [GaitEvent(GaitEventType.HEEL_STRIKE, 0.5, 15, Foot.LEFT)]

        swing_times = analyzer._calculate_swing_times(toe_offs, heel_strikes)
        assert len(swing_times) == 1
        assert swing_times[0] == pytest.approx(0.3, abs=0.01)


class TestCompareSides:
    """Test side comparison functionality."""

    def test_compare_sides_empty(self):
        analyzer = SymmetryAnalyzer(fps=30.0)
        result = analyzer.compare_sides({}, {})
        assert result == {}

    def test_compare_sides_matching_keys(self):
        analyzer = SymmetryAnalyzer(fps=30.0)

        left = {'stride_time': 0.67, 'stride_count': 10}
        right = {'stride_time': 0.65, 'stride_count': 11}

        result = analyzer.compare_sides(left, right)

        assert 'stride_time' in result
        assert 'stride_count' in result
        assert 'symmetry_index' in result['stride_time']
        assert 'difference' in result['stride_time']


@pytest.mark.parametrize("left_val,right_val,expected_min", [
    (1.0, 1.0, 0.95),  # Perfect symmetry
    (1.0, 0.9, 0.80),  # Small difference
    (1.0, 0.5, 0.30),  # Large difference
])
def test_symmetry_index_ranges(left_val, right_val, expected_min):
    """Test symmetry index calculation ranges."""
    analyzer = SymmetryAnalyzer(fps=30.0)
    symmetry = analyzer._compute_symmetry_index(left_val, right_val)
    assert symmetry >= expected_min
