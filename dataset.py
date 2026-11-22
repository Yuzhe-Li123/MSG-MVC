import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from load_data import load_data
import numpy as np
from pathlib import Path
from scipy.io import loadmat

class MultiViewDataset(Dataset):
    def __init__(self, dataset, input_scaling="none", input_power=1.0, raw_views=False):
        self.raw_views = raw_views
        if raw_views:
            mat = loadmat(Path("data") / f"{dataset}.mat")
            views = sorted((k for k in mat if k.startswith("X") and k[1:].isdigit()),
                           key=lambda k: int(k[1:]))
            self.y = mat["Y"].reshape(-1)
            self.x = [mat[k] for k in views]
            if not views or any(x.ndim != 2 or len(x) != len(self.y) for x in self.x):
                raise ValueError("Expected row-aligned X1, X2, ... and Y in the MAT file")
        else:
            self.x, self.y = load_data(dataset)
        scalings = [input_scaling] * len(self.x) if isinstance(input_scaling, str) else input_scaling
        supported = {"none", "center", "standard", "l2", "center_l2", "standard_l2", "minmax"}
        if len(scalings) != len(self.x) or any(mode not in supported for mode in scalings):
            raise ValueError(f"Expected one supported scaling per view, got {input_scaling}")
        if not 0 < input_power <= 1:
            raise ValueError("input_power must lie in (0, 1]")
        self.input_scaling = input_scaling
        self.input_power = input_power
        self.x = [self.prepare_view(torch.as_tensor(xv, dtype=torch.float32), mode)
                  for xv, mode in zip(self.x, scalings)]
        # 转成无符号整数
        self.y = torch.as_tensor(self.y, dtype=torch.uint8)

    def prepare_view(self, x, mode):
        if self.input_power != 1:
            x = x.sign() * x.abs().pow(self.input_power)
        if mode == "minmax":
            x = x - x.amin(dim=0)
            span = x.amax(dim=0)
            return x / torch.where(span > 0, span, torch.ones_like(span))
        if mode.startswith(("center", "standard")):
            x = x - x.mean(dim=0)
        if mode.startswith("standard"):
            std = x.std(dim=0, unbiased=False)
            x = x / torch.where(std > 1e-6, std, torch.ones_like(std))
        if mode.endswith("l2"):
            x = torch.nn.functional.normalize(x, dim=1)
        return x
        
    def __len__(self):
        return len(self.x[0])

    def __getitem__(self, idx):
        return[self.x[i][idx] for i in range(len(self.x))] , self.y[idx], idx
    
    def get_num_clusters(self):
        return len(np.unique(self.y))

    def get_views(self):
        return [self.x[i].shape[1] for i in range(len(self.x))]


if __name__ == "__main__":
    data = MultiViewDataset(dataset='BDGP')
    print(data.get_views())
