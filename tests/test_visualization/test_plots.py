"""Tests for MetricsPlotter."""

import pytest
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing
import matplotlib.pyplot as plt
from pathlib import Path
from asdrp.visualization.plots import MetricsPlotter


class TestMetricsPlotterInit:
    """Test MetricsPlotter initialization."""

    def test_init_default(self):
        plotter = MetricsPlotter()
        assert plotter.figsize == (12, 8)
        assert plotter.dpi == 150

    def test_init_custom(self):
        plotter = MetricsPlotter(figsize=(10, 6), dpi=100)
        assert plotter.figsize == (10, 6)
        assert plotter.dpi == 100


class TestPlotAnglesOverTime:
    """Test plotting angles over time."""

    @pytest.fixture
    def sample_angle_data(self):
        time = np.linspace(0, 10, 300)
        df = pd.DataFrame({
            'time': time,
            'left_knee': 120 + 30 * np.sin(time * 2),
            'right_knee': 120 + 30 * np.sin(time * 2 + np.pi),
            'left_hip': 160 + 20 * np.cos(time * 2),
        })
        return df

    def test_plot_angles_basic(self, sample_angle_data):
        plotter = MetricsPlotter()
        fig = plotter.plot_angles_over_time(
            sample_angle_data,
            angles=['left_knee', 'right_knee']
        )

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_angles_with_save(self, sample_angle_data, tmp_path):
        plotter = MetricsPlotter()
        save_path = tmp_path / "angles.png"

        fig = plotter.plot_angles_over_time(
            sample_angle_data,
            angles=['left_knee'],
            save_path=save_path
        )

        assert save_path.exists()
        plt.close(fig)

    def test_plot_angles_missing_column(self, sample_angle_data):
        plotter = MetricsPlotter()
        # Should handle missing column gracefully
        fig = plotter.plot_angles_over_time(
            sample_angle_data,
            angles=['nonexistent_angle']
        )

        plt.close(fig)


class TestPlotGaitCycle:
    """Test gait cycle plotting."""

    @pytest.fixture
    def gait_cycle_data(self):
        cycle_percent = np.linspace(0, 100, 101)
        df = pd.DataFrame({
            'cycle_percent': cycle_percent,
            'left_knee': 120 + 40 * np.sin(cycle_percent * np.pi / 50),
            'cycle_id': np.repeat([0, 1, 2], [34, 34, 33])
        })
        return df

    def test_plot_gait_cycle_single_angle(self, gait_cycle_data):
        plotter = MetricsPlotter()
        fig = plotter.plot_gait_cycle(
            gait_cycle_data,
            angle_columns=['left_knee']
        )

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_gait_cycle_multiple_angles(self, gait_cycle_data):
        plotter = MetricsPlotter()
        gait_cycle_data['right_knee'] = gait_cycle_data['left_knee'] + 5

        fig = plotter.plot_gait_cycle(
            gait_cycle_data,
            angle_columns=['left_knee', 'right_knee']
        )

        plt.close(fig)


class TestPlotSymmetry:
    """Test symmetry plotting."""

    @pytest.fixture
    def symmetry_data(self):
        df = pd.DataFrame({
            'left_knee': 120 + np.random.randn(100) * 5,
            'right_knee': 120 + np.random.randn(100) * 5,
        })
        return df

    def test_plot_symmetry(self, symmetry_data):
        plotter = MetricsPlotter()
        fig = plotter.plot_symmetry(
            symmetry_data,
            left_column='left_knee',
            right_column='right_knee'
        )

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_symmetry_with_save(self, symmetry_data, tmp_path):
        plotter = MetricsPlotter()
        save_path = tmp_path / "symmetry.png"

        fig = plotter.plot_symmetry(
            symmetry_data,
            left_column='left_knee',
            right_column='right_knee',
            save_path=save_path
        )

        assert save_path.exists()
        plt.close(fig)


class TestPlotStrideMetrics:
    """Test stride metrics plotting."""

    def test_plot_stride_metrics_single(self):
        plotter = MetricsPlotter()
        metrics = {'stride_time': [0.65, 0.67, 0.66, 0.68, 0.66]}

        fig = plotter.plot_stride_metrics(metrics)

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_stride_metrics_multiple(self):
        plotter = MetricsPlotter()
        metrics = {
            'stride_time': [0.65, 0.67, 0.66],
            'stride_length': [1.4, 1.5, 1.45],
            'cadence': [180, 178, 181]
        }

        fig = plotter.plot_stride_metrics(metrics)
        plt.close(fig)


class TestPlotHeatmap:
    """Test correlation heatmap plotting."""

    @pytest.fixture
    def correlation_data(self):
        df = pd.DataFrame({
            'stride_time': np.random.randn(50),
            'stride_length': np.random.randn(50),
            'cadence': np.random.randn(50),
            'symmetry': np.random.randn(50)
        })
        return df

    def test_plot_heatmap(self, correlation_data):
        plotter = MetricsPlotter()
        fig = plotter.plot_heatmap(correlation_data)

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_heatmap_custom_colormap(self, correlation_data):
        plotter = MetricsPlotter()
        fig = plotter.plot_heatmap(correlation_data, cmap='viridis')

        plt.close(fig)


class TestPlotComparison:
    """Test metric comparison plotting."""

    @pytest.fixture
    def comparison_data(self):
        return {
            'Session1': pd.DataFrame({'cadence': [180, 178, 181, 179]}),
            'Session2': pd.DataFrame({'cadence': [185, 183, 186, 184]}),
            'Session3': pd.DataFrame({'cadence': [175, 177, 176, 178]})
        }

    def test_plot_comparison(self, comparison_data):
        plotter = MetricsPlotter()
        fig = plotter.plot_comparison(
            comparison_data,
            metric='cadence',
            ylabel='Steps/min'
        )

        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestUtilityMethods:
    """Test utility methods."""

    def test_close_all(self):
        plotter = MetricsPlotter()

        # Create some figures
        for _ in range(3):
            plt.figure()

        # Close all
        plotter.close_all()

        # Verify all closed
        assert len(plt.get_fignums()) == 0


@pytest.mark.parametrize("figsize", [(10, 6), (12, 8), (16, 10)])
def test_different_figure_sizes(figsize):
    """Test plotter with different figure sizes."""
    plotter = MetricsPlotter(figsize=figsize)
    assert plotter.figsize == figsize


@pytest.mark.parametrize("dpi", [72, 100, 150, 300])
def test_different_dpi_values(dpi):
    """Test plotter with different DPI values."""
    plotter = MetricsPlotter(dpi=dpi)
    assert plotter.dpi == dpi


def test_plot_generation_doesnt_crash():
    """Integration test - ensure all plot types can be generated."""
    plotter = MetricsPlotter()

    # Create simple test data
    df = pd.DataFrame({
        'time': np.linspace(0, 10, 100),
        'angle': 120 + np.random.randn(100) * 10
    })

    try:
        # Test each plot type
        fig1 = plotter.plot_angles_over_time(df, ['angle'], time_column='time')
        plt.close(fig1)

        fig2 = plotter.plot_stride_metrics({'test': [1, 2, 3]})
        plt.close(fig2)

        fig3 = plotter.plot_heatmap(df)
        plt.close(fig3)

        # If we get here without exception, test passes
        assert True

    finally:
        plotter.close_all()
