# oct-ics-sprites

This repository contains code for training the deterministic autoencoder (AE), variational autoencoder (VAE), and AE-IMA on Sprites data, as described in Sections 7.3 and 7.5 of *Representation Learning with Orthogonal Coordinate Transformations of Independent Components*.

## Setup

The code uses Weights & Biases (W&B) for logging. Before training, specify your W&B API key in `YOUR_KEY` at the top of `utilities.py`. Do not commit the key to version control.

The dataset is included in the repository as `1_obj_sprites.npz`.

## Training

Run the following commands from the repository root.

### Deterministic AE

```bash
python train_model.py --recon_weight 1.
```

### Variational AE

```bash
python train_model.py --recon_weight 10. --beta 1.
```

### AE-IMA

The AE-IMA regularizes the logarithm of the decoder Jacobian column norms and the squared norm of the latent representations.

```bash
python train_model.py --recon_weight 10. --z_norm_weight 1. --log_jac_weight 1.
```

For descriptions of all available training arguments, run:

```bash
python train_model.py --help
```

## Evaluation

Use `--eval_iter` to specify the number of training iterations between evaluations (default: 5,000).

Evaluation logs the mean correlation coefficient (MCC) and IMA contrast on the validation set, along with the training metrics: L2 reconstruction loss, squared latent activation norm, sum of log Jacobian column norms, and KL divergence when training a VAE.
