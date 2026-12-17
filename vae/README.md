# Variational Autoencoder

A fully connected PyTorch VAE with configurable hidden dimensions,
a mirrored decoder, and BCE or MSE reconstruction loss.

## Installation

```bash
python -m pip install torch
```

## Usage

Run from the repository root:

```python
import torch
from vae.vae import VAE, loss_function

model = VAE(input_dim=784, hidden_dims=[400, 200], latent_dim=10)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

x = torch.rand(32, 1, 28, 28)  # Replace with an image batch.

optimizer.zero_grad()
reconstruction, mu, logvar = model(x)
loss = loss_function(
    reconstruction, x, mu, logvar, recon_loss="mse", beta=0.5
)
loss.backward()
optimizer.step()

model.eval()
with torch.no_grad():
    samples = model.decode(torch.randn(64, 10))
    samples = samples.reshape(-1, 1, 28, 28)
```

## Model and loss

- `hidden_dims` defines the encoder's hidden layers; the decoder mirrors them.
- `latent_dim` sets the size of the sampled latent vector.
- An empty `hidden_dims` skips hidden layers.
- Inputs should contain pixel values in [0, 1]. Decoder outputs are flattened
  images in the same range.
- The loss sums reconstruction errors and KL divergence across the batch.
  `beta` weights KL for both reconstruction losses. Divide the loss by the
  actual batch size when reporting loss per image.
- Evaluation mode still samples latent noise during reconstruction.

The model does not select a device internally. Move the model, inputs, and
random latent vectors to the desired device when using an accelerator.

## Attribution

Adapted from the [PyTorch VAE example](https://github.com/pytorch/examples/tree/main/vae).
The upstream BSD-3-Clause license, including the original copyright notice,
is retained in [LICENSE.txt](LICENSE.txt).
