# VAE-GAN - Generative Model

This folder contains experiments with **VAE-GAN**, a hybrid generative model that combines **Variational Autoencoders (VAE)** and **Generative Adversarial Networks (GAN)**.

This architecture leverages the strengths of both models:

- VAE for structured latent representation
- GAN for high-quality image generation

---

## Objective

The objective of this experiment was to explore how generative models work and how neural networks can learn to create new data samples.

---

## Architecture Overview

The VAE-GAN architecture consists of three main components:

1. **Encoder**  
   Compresses the input image into a latent representation.

2. **Decoder / Generator**  
   Reconstructs images from the latent vector.

3. **Discriminator**  
   Distinguishes between real and generated images.

---

## Training Process

The model is trained using two objectives:

- Reconstruction loss (from VAE)
- Adversarial loss (from GAN)

This helps produce images that are both **realistic and well-structured in latent space**.

---

## Technologies

- Python
- PyTorch / TensorFlow
- NumPy
- Matplotlib

---

## Applications of Generative Models

Generative models like VAE-GAN can be used in:

- Image synthesis
- Data augmentation
- Image reconstruction
- Representation learning

---

## Learning Outcomes

This experiment helped me understand:

- Latent space representation
- Variational inference
- Adversarial training
- Image generation techniques