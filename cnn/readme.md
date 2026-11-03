# CNN - CIFAR-10 Image Classification

A compact convolutional neural network implemented with PyTorch to classify images from the 10 CIFAR-10 categories. The project covers training, validation, test evaluation, checkpoint saving, and single-image inference.

**Published checkpoint:** [diego-lanca/cifar10-simple-cnn on Hugging Face](https://huggingface.co/diego-lanca/cifar10-simple-cnn)  
**Test accuracy:** 75.57% on the official CIFAR-10 test split.

## Model

`SimpleCNN` has three convolutional blocks with ReLU activations and max pooling, followed by a fully connected classifier. It receives RGB images resized to 32 x 32 pixels and returns scores for the 10 CIFAR-10 classes.

## Dataset and evaluation

The official 50,000-image training split is divided into 45,000 training images and 5,000 validation images using a fixed random seed. Validation accuracy is tracked during training, and the checkpoint with the best validation accuracy is kept. The official 10,000-image test split is evaluated once after training. The resulting test accuracy, 75.57%, is saved in the checkpoint metadata.

## Setup and training

Python 3.10 or newer is recommended. Install dependencies from this folder:

```bash
pip install torch torchvision numpy matplotlib seaborn scikit-learn pillow
```

Run training:

```bash
python main.py
```

CIFAR-10 is downloaded automatically if it is not already present. The checkpoint is saved to `artifacts/cifar10_simple_cnn.pth`; training curves and a confusion matrix are also saved under `artifacts/`.

## Run inference

```bash
python inference.py path/to/image.png
```

The script resizes the image to 32 x 32 pixels and prints the predicted class and confidence. If needed, specify a checkpoint with `--checkpoint path/to/cifar10_simple_cnn.pth`.

## Checkpoint contents

The PyTorch checkpoint contains the model state dictionary, CIFAR-10 class names, image normalization values, model configuration, and measured test accuracy. The matching model definition is in `main.py`.

## Limitations

This is an educational project using a compact model and CIFAR-10's small images. Its metric describes performance on that dataset and does not imply reliable classification of arbitrary real-world images.
