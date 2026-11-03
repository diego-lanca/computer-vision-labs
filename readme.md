# Deep Learning Studies

A collection of hands-on experiments in neural networks, computer vision, and generative models, developed during my Computer Engineering degree. The projects include implementations from scratch and experiments with established deep-learning architectures.

## Projects

| Project | Description | Results / resources |
| --- | --- | --- |
| [CNN - CIFAR-10](cnn/) | PyTorch convolutional neural network for 10-class image classification, with a training/validation split, final test evaluation, checkpoint saving, and single-image inference. | **75.57% test accuracy** · [Hugging Face model](https://huggingface.co/diego-lanca/cifar10-simple-cnn) |
| [XOR backpropagation in C](fundamentals/xor-backpropag-c/) | Small neural network implemented from scratch to learn XOR with backpropagation. | C |
| [YOLO tracking](yolo/) | Video object tracking experiment using YOLOv8 and ByteTrack. | Python, OpenCV |
| [VAE-GAN](vae-gan/) | Educational experiment with a hybrid variational autoencoder and GAN architecture. | PyTorch |

## CIFAR-10 CNN

The model uses three convolutional blocks and a fully connected classifier. It trains on 45,000 CIFAR-10 images, uses 5,000 images for validation, and evaluates the selected checkpoint once on the official 10,000-image test split. The published checkpoint reached **75.57% test accuracy**.

### Train

From the repository root:

```bash
cd cnn
pip install torch torchvision numpy matplotlib seaborn scikit-learn pillow
python main.py
```

Training downloads CIFAR-10 if needed and saves the checkpoint and evaluation plots under `cnn/artifacts/`.

### Inference

After training, pass an image path:

```bash
python inference.py path/to/image.png
```

The model was trained on CIFAR-10's small 32x32 images. Its predictions may be unreliable on unrelated images.

## Technologies

Python, PyTorch, torchvision, C, OpenCV, YOLOv8, ByteTrack, NumPy, Matplotlib, and scikit-learn.

## Purpose

These projects help me study neural-network architectures, model training and evaluation, and practical computer-vision workflows.

## Author

**Diego Lança de Oliveira**  
Computer Engineering student
