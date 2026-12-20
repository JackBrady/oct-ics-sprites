import torch
import wandb
from torch.func import jacfwd
from eval_metrics import get_mcc, ima_contrast
from utilities import vis_reconstructions


@torch.no_grad()
def eval_model(model, val_loader):
    """
    Evaluates the autoencoder on the validation dataset.

    Args:
        model: autoencoder model
        val_loader: validation dataloader
    """

    device = next(model.parameters()).device
    model.eval()

    eval_dict = {}
    Z = []
    Zh = []

    num_samples = len(val_loader.dataset)

    for b_it, (x, z) in enumerate(val_loader):

        # Encode and reconstruct observations
        x = x.to(device)
        zh, xh = model(x)

        # Collect latent representations
        Z.append(z.cpu())
        Zh.append(zh.cpu())

        weight = x.shape[0] / num_samples

        # Reconstruction loss
        recon_loss = (x - xh).square().sum() / x.shape[0]

        eval_dict["L2_recon"] = (
            eval_dict.get("L2_recon", 0) + weight * recon_loss
        )

        # KL divergence
        if model.beta > 0:
            eval_dict["dkl"] = (
                eval_dict.get("dkl", 0) + weight * model.dkl
            )

        # Latent activation norm
        z_norm = torch.norm(zh, dim=1).square().mean()

        eval_dict["z_norm"] = (
            eval_dict.get("z_norm", 0) + weight * z_norm
        )

        # Visualize first five reconstructions
        if b_it == 0:
            eval_dict["recon_images"] = vis_reconstructions(
                x[:5], xh[:5]
            )

        # Decoder Jacobian
        jacobian = torch.vmap(jacfwd(model.decoder))(zh)
        jacobian = jacobian.flatten(1, 3)

        # IMA contrast
        cima = ima_contrast(jacobian)

        eval_dict["cima"] = (
            eval_dict.get("cima", 0) + weight * cima
        )

        # Logarithm of Jacobian column norms
        cljac = torch.norm(jacobian, dim=1).log().sum(dim=1).mean()

        eval_dict["cljac"] = (
            eval_dict.get("cljac", 0) + weight * cljac
        )

    # MCC over the entire validation dataset
    Z = torch.cat(Z, dim=0)
    Zh = torch.cat(Zh, dim=0)

    eval_dict["MCC"] = get_mcc(Z, Zh)

    # Convert scalar tensors to Python scalars
    for key in eval_dict:
        if torch.is_tensor(eval_dict[key]):
            eval_dict[key] = eval_dict[key].item()

    # Log evaluation metrics
    wandb.log(eval_dict)
