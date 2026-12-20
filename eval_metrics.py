import torch
import numpy as np
from scipy.optimize import linear_sum_assignment


def ima_contrast(jacobian):
    """
    Computes the independent mechanism analysis contrast.

    Args:
        jacobian: batch of Jacobian matrices (B, output_dim, latent_dim)

    Returns:
        IMA contrast averaged over the batch
    """

    # Compute Gram matrices
    jacobian_t = jacobian.transpose(1, 2)
    jacobian_t_jacobian = torch.bmm(jacobian_t, jacobian)

    # Extract diagonal matrices
    diag_jacobian_t_jacobian = torch.diagonal(
        jacobian_t_jacobian,
        dim1=1,
        dim2=2
    )

    diag_mats = torch.diag_embed(diag_jacobian_t_jacobian)

    # Compute IMA contrast
    return (
        0.5 * (
            torch.linalg.slogdet(diag_mats)[1]
            - torch.linalg.slogdet(jacobian_t_jacobian)[1]
        )
    ).mean()


def hungarian_algorithm(cost_matrix):
    """
    Computes optimal assignments using the Hungarian algorithm.

    Args:
        cost_matrix: batch of cost matrices (B, N, M)

    Returns:
        smallest_cost_matrix: costs of the optimal assignments
        indices: row and column indices of the optimal assignments
    """

    # Compute optimal assignments
    raw_indices = [
        linear_sum_assignment(cost)
        for cost in cost_matrix.detach().cpu().numpy()
    ]

    indices = torch.tensor(
        np.array(raw_indices),
        device=cost_matrix.device,
        dtype=torch.long
    )

    # Extract assignment costs
    smallest_cost_matrix = torch.stack([
        cost_matrix[i][indices[i, 0], indices[i, 1]]
        for i in range(cost_matrix.shape[0])
    ])

    return smallest_cost_matrix, indices


def get_mcc(Z, Zh):
    """
    Computes the mean correlation coefficient.

    Args:
        Z: ground-truth latent representations
        Zh: inferred latent representations of equal dimensionality

    Returns:
        mean absolute Pearson correlation after optimal permutation
    """

    # Prepare latent representations
    Z = Z.flatten(1).permute(1, 0).detach().cpu().numpy()
    hZ = Zh.flatten(1).permute(1, 0).detach().cpu().numpy()

    # Compute absolute correlations
    corr = np.corrcoef(Z, hZ)

    corr_mat = torch.from_numpy(
        corr[0:Z.shape[0], Z.shape[0]:]
    ).abs()

    # Resolve permutation
    latent_dim = Z.shape[0]

    _, inds = hungarian_algorithm(
        corr_mat.view(1, latent_dim, latent_dim) * -1
    )

    perm_corr_mat = corr_mat[:, inds[0][1]]

    # Mean correlation on diagonal
    mcc = perm_corr_mat.diag().mean()

    return mcc
