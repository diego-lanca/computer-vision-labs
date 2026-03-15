# YOLO - Object Detection

This folder contains experiments using **YOLO (You Only Look Once)** for real-time object detection.

YOLO is a popular deep learning model that detects objects in images by predicting bounding boxes and class probabilities in a single forward pass.

---

## Objective

The goal of this experiment was to understand how modern object detection models work and how they differ from traditional classification approaches.

---

## How YOLO Works

Unlike traditional detection pipelines, YOLO performs detection in a single step:

1. The image is divided into grid cells
2. Each cell predicts bounding boxes
3. Each bounding box has:
   - coordinates
   - confidence score
   - class probabilities

This makes YOLO extremely fast and suitable for **real-time applications**.

---

## Technologies

- Python
- OpenCV
- Deep Learning Framework (PyTorch / TensorFlow)

---

## Example Workflow

```text
Input Image
↓
Neural Network
↓
Bounding Box Predictions
↓
Class Probabilities
↓
Detected Objects
```


---

## Applications of YOLO

- Autonomous vehicles
- Surveillance systems
- Robotics
- Smart cameras

---

## Learning Outcomes

Through this experiment I explored:

- Object detection pipelines
- Bounding box prediction
- Confidence scoring
- Real-time inference techniques