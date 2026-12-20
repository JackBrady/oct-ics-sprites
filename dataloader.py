from torch.utils.data import Dataset
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms


class SpritesDataset(Dataset):
    """
    Creates dataloader for sprites data.

    Args:
        X: numpy array of observations
        Z: numpy array of ground-truth latents
        transform: torchvision transformation for data

    Returns:
        inferred batch of observations and ground-truth latents
    """
    def __init__(self, X, Z, transform=None):
        self.obs = X
        self.factors = Z
        self.transform = transform

    def __len__(self):
        return len(self.obs)

    def __getitem__(self, idx):
        x = self.obs[idx]

        if self.transform is not None:
            x = self.transform(x)

        factors = self.factors[idx]

        return x, factors


def get_dataloader(batch_size):
    """
    Loads pre-generated sprites dataset and creates training and validation dataloaders

    Args:
        batch size: Training batch size

    Returns:
        train and validation PyTorch Dataloaders
    """

    data_path = "1_obj_sprites.npz"
    X, Z = np.load(data_path)['arr_0'], np.load(data_path)['arr_1']
    X_train, X_val, _ = X[0:90000], X[90000:95000], X[95000:100000]
    Z_train, Z_val, _ = Z[0:90000], Z[90000:95000], Z[95000:100000]

    transform = transforms.ToTensor()

    # create dataloaders
    train_loader = DataLoader(SpritesDataset(X_train, Z_train, transform=transform),
                              batch_size=batch_size,
                              persistent_workers=True,
                              num_workers=1,
                              pin_memory=True,
                              shuffle=True)

    val_loader = DataLoader(SpritesDataset(X_val, Z_val, transform=transform),
                            batch_size=batch_size,
                            persistent_workers=True,
                            num_workers=1,
                            pin_memory=True,
                            shuffle=True)

    return train_loader, val_loader
