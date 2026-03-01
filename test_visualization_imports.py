"""Quick test to verify visualization module imports."""

try:
    from asdrp.visualization import (
        PoseOverlay,
        MetricsPlotter,
        ReportGenerator,
        LandmarkPoint,
        GaitEvent,
        POSE_LANDMARKS,
        POSE_CONNECTIONS,
    )

    print("✓ All imports successful")
    print(f"✓ Found {len(POSE_LANDMARKS)} pose landmarks")
    print(f"✓ Found {len(POSE_CONNECTIONS)} pose connections")
    print("✓ Visualization module ready")

    # Test instantiation
    overlay = PoseOverlay()
    plotter = MetricsPlotter()
    reporter = ReportGenerator()

    print("✓ All classes instantiated successfully")

except ImportError as e:
    print(f"✗ Import error: {e}")
except Exception as e:
    print(f"✗ Error: {e}")
