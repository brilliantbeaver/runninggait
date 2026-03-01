# Running Gait Video Examples

This folder contains example videos for running gait analysis.

## Available Videos

### 1. runner_example.mp4
- **Source**: https://www.youtube.com/shorts/N-bK5CgkA1o
- **Resolution**: 1920x1080 (Full HD, Landscape)
- **Frame Rate**: 25 fps
- **Duration**: ~574 seconds (~9.5 minutes)
- **Size**: 186 MB
- **Codec**: VP9
- **Best for**: Extended analysis, multiple gait cycles

### 2. running_gait_example2.mp4 ⭐ NEW
- **Source**: https://www.youtube.com/shorts/Ctc0vmpXUaM
- **Resolution**: 720x1280 (HD, Portrait/Vertical)
- **Frame Rate**: 30 fps
- **Duration**: ~12 seconds
- **Size**: 1.8 MB
- **Codec**: VP9
- **Best for**: Quick analysis, demonstration, vertical video format

## Usage

### In Jupyter Notebook
```python
# Option 1: Original landscape video
video_path = "data/runner_example.mp4"

# Option 2: New portrait video
video_path = "data/running_gait_example2.mp4"

# Load video
from asdrp.video import VideoFileReader
reader = VideoFileReader(video_path)
```

### With Pipeline
```python
from asdrp import GaitAnalysisPipeline
from asdrp.utils import create_default_config

# Use new portrait video
config = create_default_config(
    video_path="data/running_gait_example2.mp4",
    model_path="data/models/pose_landmarker_heavy.task",
    output_dir="data/outputs"
)

pipeline = GaitAnalysisPipeline(config)
results = pipeline.run()
```

## Video Comparison

| Feature | runner_example.mp4 | running_gait_example2.mp4 |
|---------|-------------------|---------------------------|
| Orientation | Landscape | Portrait (vertical) |
| Resolution | 1920x1080 | 720x1280 |
| Aspect Ratio | 16:9 | 9:16 |
| Duration | Long (~9.5 min) | Short (~12 sec) |
| File Size | Large (186 MB) | Small (1.8 MB) |
| Frame Rate | 25 fps | 30 fps |
| Use Case | Extended analysis | Quick demo |
| Pros | Multiple cycles | Fast processing, vertical |
| Cons | Large file | Only a few strides |

## Recommendations

- **For Learning**: Use `running_gait_example2.mp4` - faster processing, easier to iterate
- **For Research**: Use `runner_example.mp4` - more data, better statistics
- **For Vertical Video**: Use `running_gait_example2.mp4` - smartphone-style format
- **For Publications**: Use `runner_example.mp4` - more comprehensive data

## Adding Your Own Videos

Place your videos in this folder and use them with:

```python
config = create_default_config(
    video_path="data/your_video.mp4",
    model_path="data/models/pose_landmarker_heavy.task",
    output_dir="data/outputs"
)
```

**Supported formats**: MP4, AVI, MOV, MKV
**Recommended**: MP4 with H.264 or VP9 codec
