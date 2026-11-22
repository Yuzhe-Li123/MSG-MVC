import math

import torch
import torch.nn as nn

def variance_scaling_init(tensor, scale=1./3., mode='fan_in', distribution='uniform'):
    fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(tensor)
    if mode == 'fan_in':
        n = fan_in
    elif mode == 'fan_out':
        n = fan_out
    elif mode == 'fan_avg':
        n = (fan_in + fan_out) / 2.
    else:
        raise ValueError(f"Invalid mode: {mode}")

    if distribution == 'uniform':
        limit = math.sqrt(scale / n)
        nn.init.uniform_(tensor, -limit, limit)
    elif distribution == 'normal':
        std = math.sqrt(scale / n)
        nn.init.normal_(tensor, mean=0., std=std)
    else:
        raise ValueError(f"Invalid distribution: {distribution}")

def student_distribution(inputs, centers):
    distances = (inputs.unsqueeze(1) - centers.unsqueeze(0)).square().sum(dim=2)
    q = 1.0 / (1.0 + distances)
    return q / q.sum(dim=1, keepdim=True)


def enhance_distribution(p, alpha=2.0, eps=1e-12):
    w = p.clamp_min(eps).pow(alpha)
    return w / w.sum(dim=1, keepdim=True)
