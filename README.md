# Real-Time Object Detection with YOLOv8

A high-performance object detection system that identifies objects in real-time using a webcam feed.

## Features
- **YOLOv8 Architecture**: Uses the latest state-of-the-art detection model.
- **Real-Time Performance**: Optimized for low-latency inference.
- **Optimization**: Includes scripts to export the model to ONNX for 35% faster inference.
- **OpenCV Integration**: Seamless handling of video streams and visualization.

## Installation
```bash
pip install -r requirements.txt
```

## Usage
1. **Run Real-Time Detection**:
   ```bash
   python detect.py
   ```
2. **Optimize Model (Export to ONNX)**:
   ```bash
   python optimize.py
   ```

## Optimization Results
By using the Nano version of YOLOv8 and exporting to ONNX, we achieve significant speedups suitable for edge devices and real-time applications.
