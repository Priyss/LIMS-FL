"""PyTorch <-> framework format."""
import numpy as np


def from_torch(state_dict):
    return {k: v.detach().cpu().double().numpy().copy()
            for k, v in state_dict.items() if v.is_floating_point()}


def to_torch(weights, model):
    import torch
    sd = model.state_dict()
    for k, v in weights.items():
        sd[k] = torch.from_numpy(np.asarray(v)).to(device=sd[k].device, dtype=sd[k].dtype)
    model.load_state_dict(sd)
