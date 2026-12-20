import torch
import argparse
import wandb
from eval_model import eval_model
from dataloader import get_dataloader
from autoencoder import AutoEncoder
from utilities import set_seed, setup_wandb, LrScheduler


def train_model(args):
    """
    Trains and periodically evaluates the autoencoder.

    Args:
        args: model and training configuration
    """

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Fix random seed
    seed = set_seed()

    # Setup weights and biases
    setup_wandb(args, seed)

    # Load data
    train_loader, val_loader = get_dataloader(args.batch_size)

    # Create model
    model = AutoEncoder(args.latent_dim, args.beta).to(device)

    # Learning rate scheduler
    lr_scheduler = LrScheduler(
        args.lr,
        args.warmup_lr_steps,
        args.decay_rate,
        args.decay_steps
    )

    glob_it = 0

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr_scheduler.get_current_lr(1)
    )

    model.train()

    while glob_it < args.num_iters:

        for x, _ in train_loader:

            if glob_it >= args.num_iters:
                break

            glob_it += 1
            print(glob_it)

            optimizer.zero_grad()
            x = x.to(device)

            # Get latent representations and reconstructions
            zh, xh = model(x)

            # Reconstruction loss
            recon_loss = (x - xh).square().sum() / x.shape[0]
            loss = args.recon_weight * recon_loss

            # KL divergence
            if args.beta > 0:

                if glob_it < args.warmup_beta_steps:
                    beta = args.beta * (
                        glob_it / args.warmup_beta_steps
                    )
                else:
                    beta = args.beta

                loss = loss + beta * model.dkl

            # Latent activation norm
            if args.z_norm_weight > 0:

                if glob_it < args.warmup_ima_reg_steps:
                    z_norm_weight = args.z_norm_weight * (
                        glob_it / args.warmup_ima_reg_steps
                    )
                else:
                    z_norm_weight = args.z_norm_weight

                z_norm_loss = torch.norm(
                    zh, dim=1
                ).square().mean()

                loss = loss + z_norm_weight * z_norm_loss

            # Logarithm of Jacobian column norms
            if args.log_jac_weight > 0:

                jacobian = torch.vmap(
                    torch.func.jacfwd(model.decoder)
                )(zh)

                jacobian = jacobian.flatten(1, 3)

                log_sum_jac = torch.norm(
                    jacobian, dim=1
                ).log().sum(dim=1).mean()

                if glob_it < args.warmup_ima_reg_steps:
                    log_jac_weight = args.log_jac_weight * (
                        glob_it / args.warmup_ima_reg_steps
                    )
                else:
                    log_jac_weight = args.log_jac_weight

                loss = loss + log_jac_weight * log_sum_jac

            # Optimization
            loss.backward()
            optimizer.step()

            # Update learning rate
            new_lr = lr_scheduler.get_current_lr(glob_it + 1)

            for param_group in optimizer.param_groups:
                param_group["lr"] = new_lr

            # Evaluate model
            if glob_it % args.eval_iter == 0 or glob_it == args.num_iters:

                model.eval()

                eval_model(model, val_loader)

                model.train()

    wandb.finish()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    # Model configuration
    parser.add_argument("--latent_dim", type=int, default=4,
                        help="Dimension of the latent representation.")

    # Training configuration
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Number of observations per batch.")

    parser.add_argument("--lr", type=float, default=5e-4,
                        help="Peak learning rate.")

    parser.add_argument("--warmup_lr_steps", type=int, default=10000,
                        help="Number of learning rate warmup iterations.")

    parser.add_argument("--warmup_beta_steps", type=int, default=10000,
                        help="Number of KL divergence warmup iterations.")

    parser.add_argument("--warmup_ima_reg_steps", type=int, default=10000,
                        help="Number of warmup iterations for the latent norm and log Jacobian penalties.")

    parser.add_argument("--decay_rate", type=float, default=.16,
                        help="Multiplicative learning rate decay factor.")

    parser.add_argument("--decay_steps", type=int, default=400000,
                        help="Number of iterations per learning rate decay factor.")

    parser.add_argument("--num_iters", type=int, default=2000000,
                        help="Total number of training iterations.")

    parser.add_argument("--eval_iter", type=int, default=5000,
                        help="Number of iterations between evaluations.")

    # Loss coefficients
    parser.add_argument("--recon_weight", type=float, default=1.,
                        help="Weight of the reconstruction loss.")

    parser.add_argument("--beta", type=float, default=0.,
                        help="Weight of the KL divergence. Zero trains a deterministic autoencoder.")

    parser.add_argument("--log_jac_weight", type=float, default=0.,
                        help="Weight of the log Jacobian column norm penalty.")

    parser.add_argument("--z_norm_weight", type=float, default=0.,
                        help="Weight of the squared latent activation norm penalty.")

    args = parser.parse_args()

    train_model(args)