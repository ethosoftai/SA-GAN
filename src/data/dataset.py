import torch
from torch.utils.data import Dataset
import numpy as np
import random
import os

class LunarDataset(Dataset):
    """
    LunarDataset for SA-GAN.
    Expects shared_inputs and shared_targets which are lists of np.ndarray (in shared memory).
    This setup works efficiently with multiprocessing and DDP on PyTorch.
    """
    def __init__(self, shared_inputs, shared_targets, n_samples, patch_size=512):
        self.inputs = shared_inputs
        self.targets = shared_targets
        self.n_pairs = len(shared_inputs)
        self.n_samples = n_samples
        self.patch_size = patch_size

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        # Round-robin + random crop
        i = idx % self.n_pairs
        inp, tar = self.inputs[i], self.targets[i]

        h, w = inp.shape
        ps = self.patch_size
        y = random.randint(0, h - ps)
        x = random.randint(0, w - ps)

        # Contiguous copy for faster tensor conversion
        inp_crop = np.ascontiguousarray(inp[y:y+ps, x:x+ps])
        tar_crop = np.ascontiguousarray(tar[y:y+ps, x:x+ps])

        # Random horizontal/vertical flip (in-place, CPU efficient)
        if random.random() > 0.5:
            inp_crop = np.flip(inp_crop, axis=1).copy()
            tar_crop = np.flip(tar_crop, axis=1).copy()
        if random.random() > 0.5:
            inp_crop = np.flip(inp_crop, axis=0).copy()
            tar_crop = np.flip(tar_crop, axis=0).copy()

        return (torch.from_numpy(inp_crop).unsqueeze(0),
                torch.from_numpy(tar_crop).unsqueeze(0))
