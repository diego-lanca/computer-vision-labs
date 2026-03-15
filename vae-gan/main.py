import torch
from torch import nn, optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os

# Configurações
latent_dim = 20
batch_size = 128
epochs = 200
device = 'cuda' if torch.cuda.is_available() else 'cpu'
save_dir = "vae_gan_results"
os.makedirs(save_dir, exist_ok=True)

# Dataset MNIST
transform = transforms.ToTensor()
train_loader = DataLoader(
    datasets.MNIST('.', download=True, train=True, transform=transform),
    batch_size=batch_size, shuffle=True
)

# Encoder (parte do VAE)
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 400),
            nn.ReLU()
        )
        self.mu = nn.Linear(400, latent_dim)
        self.log_var = nn.Linear(400, latent_dim)

    def forward(self, x):
        h = self.fc(x)
        mu, log_var = self.mu(h), self.log_var(h)
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z, mu, log_var

# Decoder (gera imagens)
class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 400),
            nn.ReLU(),
            nn.Linear(400, 784),
            nn.Sigmoid()
        )

    def forward(self, z):
        return self.fc(z)

# Discriminador (parte da GAN)
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(784, 400),
            nn.LeakyReLU(0.2),
            nn.Linear(400, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.fc(x)

# Modelos e otimizadores
E, G, D = Encoder().to(device), Decoder().to(device), Discriminator().to(device)
opt_EG = optim.Adam(list(E.parameters()) + list(G.parameters()), lr=1e-3)
opt_D = optim.Adam(D.parameters(), lr=1e-3)
bce = nn.BCELoss()

# Gera imagem final
def generate_final_image(G, n=8):
    G.eval()
    with torch.no_grad():
        z = torch.randn(n * n, latent_dim).to(device)
        gen_imgs = G(z).cpu().view(-1, 1, 28, 28)
    grid = np.zeros((28 * n, 28 * n))
    for i in range(n):
        for j in range(n):
            grid[i*28:(i+1)*28, j*28:(j+1)*28] = gen_imgs[i*n + j, 0]
    plt.imshow(grid, cmap="gray")
    plt.axis("off")
    plt.savefig(f"{save_dir}/final_result.png")
    plt.show()

# Treino
for epoch in range(1, epochs + 1):
    E.train(); G.train(); D.train()
    total_loss = 0

    for x, _ in train_loader:
        x = x.to(device)
        batch_size = x.size(0)
        real = torch.ones(batch_size, 1).to(device)
        fake = torch.zeros(batch_size, 1).to(device)

        # Discriminador
        with torch.no_grad():
            z, _, _ = E(x)
            recon = G(z)
        D_real = D(x.view(-1, 784))
        D_fake = D(recon.detach())
        D_loss = (bce(D_real, real) + bce(D_fake, fake)) / 2
        opt_D.zero_grad()
        D_loss.backward()
        opt_D.step()

        # Encoder + Decoder
        z, mu, log_var = E(x)
        recon = G(z)
        D_fake = D(recon)
        recon_loss = nn.functional.binary_cross_entropy(recon, x.view(-1, 784), reduction='sum') / batch_size
        kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / batch_size
        adv_loss = bce(D_fake, real)
        total = recon_loss + kl_loss + 0.1 * adv_loss

        opt_EG.zero_grad()
        total.backward()
        opt_EG.step()

        total_loss += total.item()

    print(f"[Epoch {epoch}/{epochs}] D_loss: {D_loss:.4f} | Total loss: {total_loss/len(train_loader):.4f}")

generate_final_image(G)
