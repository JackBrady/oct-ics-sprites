import torch
import torch.distributions as dists
from torch import nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, latent_dim):
        """
        Initializes the convolutional encoder.

        Args:
            latent_dim: dimension of the encoder output
        """
        super().__init__()

        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 32, 4, 2, 1)
        self.conv2 = nn.Conv2d(32, 32, 4, 2, 1)
        self.conv3 = nn.Conv2d(32, 32, 4, 2, 1)
        self.conv4 = nn.Conv2d(32, 32, 4, 2, 1)

        self.flatten = nn.Flatten(start_dim=1)

        # Fully connected layers
        self.linear1 = nn.Linear(32 * 4 * 4, 256)
        self.linear2 = nn.Linear(256, 256)
        self.linear3 = nn.Linear(256, latent_dim)

    def forward(self, x):
        """
        Encodes observations into latent representations.

        Args:
            x: batch of observations (B, 3, 64, 64)

        Returns:
            encoder output (B, latent_dim)
        """

        # Convolutional feature extraction
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = F.gelu(self.conv3(x))
        x = F.gelu(self.conv4(x))

        # Project features into latent space
        x = self.flatten(x)

        x = F.gelu(self.linear1(x))
        x = F.gelu(self.linear2(x))
        x = self.linear3(x)

        return x


class Decoder(nn.Module):
    def __init__(self, latent_dim):
        """
        Initializes the convolutional decoder.

        Args:
            latent_dim: dimension of the latent representation
        """
        super().__init__()

        # Fully connected layers
        self.linear1 = nn.Linear(latent_dim, 256)
        self.linear2 = nn.Linear(256, 256)
        self.linear3 = nn.Linear(256, 32 * 4 * 4)

        self.unflatten = nn.Unflatten(-1, (32, 4, 4))

        # Transposed convolutional layers
        self.conv1 = nn.ConvTranspose2d(32, 32, 4, 2, 1)
        self.conv2 = nn.ConvTranspose2d(32, 32, 4, 2, 1)
        self.conv3 = nn.ConvTranspose2d(32, 32, 4, 2, 1)
        self.conv4 = nn.ConvTranspose2d(32, 3, 4, 2, 1)

    def forward(self, x):
        """
        Decodes latent representations into observations.

        Args:
            x: latent vector or batch of latent vectors

        Returns:
            reconstructed observations of shape (3, 64, 64)
            or (B, 3, 64, 64)
        """

        # Project latents into spatial features
        x = F.gelu(self.linear1(x))
        x = F.gelu(self.linear2(x))
        x = F.gelu(self.linear3(x))

        x = self.unflatten(x)

        # Reconstruct observations
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = F.gelu(self.conv3(x))
        x = self.conv4(x)

        return x


class AutoEncoder(nn.Module):
    def __init__(self, latent_dim, beta):
        """
        Initializes a deterministic or variational autoencoder.

        Args:
            latent_dim: dimension of the latent representation
            beta: coefficient of the KL divergence
        """
        super().__init__()

        self.latent = latent_dim
        self.beta = beta

        # Initialize encoder and decoder
        self.encoder = Encoder(2 * latent_dim if beta > 0 else latent_dim)
        self.decoder = Decoder(latent_dim)

        self.register_buffer("dkl", torch.tensor(0.0))

    def sample_zh(self, enc_out):
        """
        Samples latent representations and computes the KL divergence.

        Args:
            enc_out: encoder output (B, 2 * latent_dim)

        Returns:
            zh: sampled latent representations (B, latent_dim)
            dkl: KL divergence averaged over the batch
        """

        # Posterior parameters
        mu = enc_out[:, :self.latent]
        sigma = .5 * enc_out[:, self.latent:].exp()

        # Prior and posterior distributions
        prior_dist = dists.Normal(0.0, 1.0)
        latent_normal = dists.Normal(mu, sigma)

        # KL divergence
        dkl = dists.kl_divergence(
            latent_normal, prior_dist
        ).sum(dim=1).mean()

        # Reparameterization
        zh = latent_normal.rsample()

        return zh, dkl

    def forward(self, x):
        """
        Encodes and reconstructs observations.

        Args:
            x: batch of observations (B, 3, 64, 64)

        Returns:
            zh: latent representations (B, latent_dim)
            xh: reconstructed observations (B, 3, 64, 64)
        """

        # Encode
        zh = self.encoder(x)

        # Sample latents for the variational autoencoder
        if self.beta > 0:
            zh, self.dkl = self.sample_zh(zh)

        # Decode
        xh = self.decoder(zh)

        return zh, xh
