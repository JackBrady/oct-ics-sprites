import torch
import numpy as np
import random
import wandb
import os

os.environ["WANDB__SERVICE_WAIT"] = "300"


YOUR_KEY = ""

def setup_wandb(args, seed):

    if not YOUR_KEY.strip():
        raise ValueError("Please set YOUR_KEY to your W&B API key.")

    wandb.login(key=YOUR_KEY)

    wandb.init(
        project="sprites_OCT-ICs",
        name="seed_" + str(seed),
        config=vars(args)
    )

def set_seed():
    """
    Fixes random seed
    """

    seed = random.randint(0, 10000)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return seed


class LrScheduler():
    """ Implements a learning rate schedule with warum up and decay. """
    def __init__(self, peak_lr, warmup_steps, decay_rate, decay_it):
        self.peak_lr = peak_lr
        self.warmup_steps = warmup_steps
        self.decay_rate = decay_rate
        self.decay_it = decay_it

    def get_current_lr(self, it):

        # lr warmup
        if it < self.warmup_steps:  # Warmup period
            return self.peak_lr * (it / self.warmup_steps)
        it_since_peak = it - self.warmup_steps

        # lr decay
        return self.peak_lr * (self.decay_rate ** (it_since_peak / self.decay_it))


def vis_reconstructions(x, xh):
    # vis reconstructed images
    samp_ims = []
    for i in range(len(x)):
        xh = xh.clamp(0, 1)
        samp_ims.append(wandb.Image(x[i].unsqueeze(0).permute(0, 2, 3, 1).cpu().numpy(), caption="Original_" + str(i)))
        samp_ims.append(
            wandb.Image(xh[i].unsqueeze(0).permute(0, 2, 3, 1).cpu().numpy(), caption="Reconstruction_" + str(i)))

    return samp_ims
