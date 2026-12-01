# GLAD – Global-Local MAV Detection

A deep learning-based **Micro Aerial Vehicle (MAV) detection pipeline** designed to detect small aerial objects in video frames using a Global-Local detection approach.

This project integrates YOLO-based object detection, TensorRT inference acceleration, and video-level parallel processing to support efficient MAV detection and evaluation across multiple videos.

## Overview

Detecting small aerial vehicles in video footage is challenging because of their:

- Small object size and limited visual features.
- Complex backgrounds and environmental conditions.
- Movement across different regions of the frame.
- Possibility of missed detections during video processing.

The GLAD pipeline uses global and local detection stages to process video frames and identify potential MAV objects.

## System Architecture

The pipeline follows this general workflow:

```text
            Input Videos
                 |
                 v
          Video Frame Extraction
                 |
                 v
          Global Detection
                 |
                 v
          Local Detection
                 |
                 v
       Detection & Processing
                 |
                 v
       Annotation / Evaluation
                 |
                 v
          Output Videos
```

The implementation uses separate modules for detection, image processing, and global-local operations.

## Key Features

- **Global-Local Detection:** Combines global and local detection operations for MAV detection.
- **YOLO Integration:** Uses YOLO-based detection components.
- **TensorRT Optimization:** Supports TensorRT engine-based inference.
- **FP16 Inference:** Uses FP16 TensorRT engines for accelerated inference.
- **Video Processing:** Processes video frames sequentially within each video.
- **Video-Level Parallelism:** Supports processing multiple videos concurrently.
- **Evaluation Workflow:** Supports evaluation using video and annotation datasets.
- **Annotated Outputs:** Generates processed videos with detection visualizations.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Object Detection | YOLOv5 |
| Computer Vision | OpenCV |
| Numerical Computing | NumPy |
| GPU Acceleration | CUDA |
| Inference Optimization | NVIDIA TensorRT |
| Model Format | PyTorch, TensorRT |
| Parallel Processing | Python Multiprocessing |

## Project Structure

```text
GLAD-MAV-Detection/
│
├── GLAD_EVL.py
├── detectors_trt.py
├── Functions.py
├── MOD2.py
├── .gitignore
│
└── yolov5/
    └── utils/
        ├── __init__.py
        ├── augmentations.py
        ├── downloads.py
        ├── general.py
        └── metrics.py
```

### Module Description

| File | Responsibility |
|---|---|
| `GLAD_EVL.py` | Main video evaluation and processing pipeline |
| `detectors_trt.py` | TensorRT-based detector implementation |
| `Functions.py` | Supporting image processing and model functions |
| `MOD2.py` | Global-local detection operations |
| `yolov5/utils/` | YOLO preprocessing, bounding-box and detection utilities |

## Inference Optimization

The project uses NVIDIA TensorRT to optimize model inference.

The inference workflow uses:

- TensorRT engine-based execution.
- FP16 precision for supported engines.
- GPU acceleration through CUDA.
- Sequential frame processing within individual videos.
- Video-level parallel processing to handle multiple videos.

TensorRT engines are hardware and software environment dependent. They are not included in this repository and must be generated or obtained separately for the target environment.

## Dataset

The evaluation workflow uses MAV video data and corresponding annotations.

The dataset is organized into two parts:

```text
MAV_Split/
│
├── Part_1/
│   ├── videos/
│   └── annotations/
│
└── Part_2/
    ├── videos/
    └── annotations/
```

**Note:** The dataset is not included in this repository. You must provide the video and annotation files separately.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/polakucharan-creator/GLAD-MAV-Detection.git
cd GLAD-MAV-Detection
```

### 2. Create a virtual environment

```bash
python -m venv glad_env
```

Activate it on Windows:

```bash
glad_env\Scripts\activate
```

On Linux:

```bash
source glad_env/bin/activate
```

### 3. Install dependencies

The project requires compatible installations of:

- Python
- PyTorch
- Torchvision
- OpenCV
- NumPy
- NVIDIA TensorRT
- CUDA-compatible NVIDIA drivers

Install PyTorch and Torchvision according to your CUDA environment, then install OpenCV and NumPy:

```bash
pip install opencv-python numpy
```

Install TensorRT using the NVIDIA-supported installation method for your operating system and CUDA environment.

**Important:** TensorRT, CUDA, PyTorch and Torchvision versions must be compatible with one another and with the generated engine files.

### 4. Configure YOLO utility imports

The project includes the required YOLO utility modules under `yolov5/utils/`.

Ensure the `yolov5` directory is available in Python's import path when executing the detector modules.

### 5. Configure model engines

Place the required TensorRT engines in the expected `engines/` directory.

The detector configuration
