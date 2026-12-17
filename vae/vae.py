# Implementation of the Variational Autoencoder (VAE) model in PyTorch
# Adapted from the PyTorch VAE example:
# https://github.com/pytorch/examples/blob/main/vae/main.py
# Upstream license: BSD-3-Clause.
# See LICENSE.txt in this directory.

import torch
from torch import nn
from torch.nn import functional as F



class VAE(nn.Module):
    def __init__(self, input_dim=784, hidden_dims=(400,), latent_dim=20):
        super().__init__()
        self.input_dim = input_dim

        # Encode
        dims = [input_dim, *hidden_dims]
        self.encoder = nn.ModuleList([
            nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])
        ])
        self.fc21 = nn.Linear(dims[-1], latent_dim)  # mu
        self.fc22 = nn.Linear(dims[-1], latent_dim)  # log variance

        # Decode (mirror the encoder)
        dims = [latent_dim, *reversed(hidden_dims)]
        self.decoder = nn.ModuleList([
            nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])
        ])
        self.fc4 = nn.Linear(dims[-1], input_dim)

    def encode(self, x):
        for layer in self.encoder:
            x = F.relu(layer(x))
        return self.fc21(x), self.fc22(x)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        for layer in self.decoder:
            z = F.relu(layer(z))
        return torch.sigmoid(self.fc4(z))

    def forward(self, x):
        mu, logvar = self.encode(x.reshape(-1, self.input_dim))
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

# Reconstruction + KL divergence losses summed over all elements and batch
def loss_function(recon_x, x, mu, logvar, recon_loss='mse', beta=1.0):
    """Return summed reconstruction loss plus beta-weighted KL divergence.

    Inputs must contain pixel values in [0, 1].
    """
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    if recon_loss == "bce":
        BCE = F.binary_cross_entropy(recon_x, x.reshape_as(recon_x), reduction='sum')
        return BCE + beta * KLD
    elif recon_loss == "mse":
        MSE = F.mse_loss(recon_x, x.reshape_as(recon_x), reduction='sum')
        return MSE + beta * KLD
    else:
        raise ValueError('recon_loss must be bce or mse')